import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import TRAIN_FILE, TEST_FILE, CLASS_WEIGHT_MAX
from src.data_loader import (
    FEATURES,
    COLUMNS_42,
    load_nsl_kdd,
    binary_labels,
    attack_category_labels,
    multiclass_labels,
    MULTICLASS_CLASSES,
)
from src.preprocessing import (
    build_preprocessor,
    fit_transform_train,
    transform_frame,
    get_processed_feature_names,
    validate_feature_frame,
)
from src.feature_selection import (
    train_random_forest,
    rank_and_select_features,
    build_feature_importance_table,
    select_columns,
    evaluate_topk_configurations,
)
from src.lstm_model import make_windows, calculate_class_weights
from src.detection import predict_frame
from src.monitoring import compare_numeric_distributions, monitor_traffic_batch
from src.pipeline import train_initial, load_saved_model
from src.adaptive_update import adaptive_retrain


def _stratified_subset(df, n_total=300, random_state=42):
    """Build a small balanced subset keeping rare multiclass labels represented when present."""
    rng = np.random.default_rng(random_state)
    cats = attack_category_labels(df["label"], allow_unknown=True)
    parts = []
    for cat in cats.unique():
        cat_df = df[cats == cat]
        take = min(len(cat_df), max(20, n_total // max(1, cats.nunique())))
        idx = rng.choice(len(cat_df), size=take, replace=False)
        parts.append(cat_df.iloc[idx])
    out = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return out


class TestNIDSPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full_train = load_nsl_kdd(TRAIN_FILE)
        cls.full_test = load_nsl_kdd(TEST_FILE)
        cls.train_sample = cls.full_train.head(600)
        cls.test_sample = cls.full_test.head(300)

    def test_01_data_loader_formats_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            p43 = tmp_path / "sample_43.csv"
            self.test_sample.head(25).to_csv(p43, index=False, header=True)
            df43 = load_nsl_kdd(p43, require_label=True)
            self.assertEqual(df43.shape, (25, 43))

            p42 = tmp_path / "sample_42.csv"
            self.test_sample[COLUMNS_42].head(25).to_csv(p42, index=False, header=False)
            df42 = load_nsl_kdd(p42, require_label=True)
            self.assertEqual(df42.shape, (25, 42))
            self.assertNotIn("difficulty", df42.columns)

            p41 = tmp_path / "sample_41.txt"
            self.test_sample[FEATURES].head(15).to_csv(p41, index=False, header=False)
            with self.assertRaises(ValueError):
                load_nsl_kdd(p41, require_label=True)
            df41 = load_nsl_kdd(p41, require_label=False)
            self.assertEqual(df41.shape, (15, 41))

            p_bad = tmp_path / "bad.csv"
            self.test_sample.iloc[:5, :10].to_csv(p_bad, index=False, header=False)
            with self.assertRaises(ValueError):
                load_nsl_kdd(p_bad, require_label=False)

    def test_02_label_mapping_binary_and_multiclass_full_datasets(self):
        tr_cats = attack_category_labels(self.full_train["label"], allow_unknown=False)
        te_cats = attack_category_labels(self.full_test["label"], allow_unknown=False)
        self.assertTrue(set(tr_cats.unique()).issubset(set(MULTICLASS_CLASSES)))
        self.assertTrue(set(te_cats.unique()).issubset(set(MULTICLASS_CLASSES)))

        tr_mc = multiclass_labels(self.full_train["label"])
        self.assertTrue(np.isin(tr_mc, [0, 1, 2, 3, 4]).all())

        b = binary_labels(pd.Series(["normal", "neptune.", "NORMAL", "satan"]))
        self.assertEqual(b.tolist(), [0, 1, 0, 1])

    def test_03_no_target_or_preprocessing_leakage(self):
        train_df = self.train_sample.iloc[:200].copy()
        test_df = self.test_sample.iloc[:40].copy()

        test_df_features_only = test_df[FEATURES].copy()
        test_df_scrambled = test_df.copy()
        test_df_scrambled["label"] = "rootkit"
        test_df_scrambled["difficulty"] = 999

        v1 = validate_feature_frame(test_df_features_only)
        v2 = validate_feature_frame(test_df_scrambled)
        self.assertEqual(list(v1.columns), FEATURES)
        self.assertEqual(list(v2.columns), FEATURES)

        pp = build_preprocessor()
        with self.assertRaises(ValueError):
            get_processed_feature_names(pp)

        X_tr = fit_transform_train(pp, train_df)
        X_te_a = transform_frame(pp, test_df_features_only)
        X_te_b = transform_frame(pp, test_df_scrambled)
        np.testing.assert_allclose(X_te_a, X_te_b)

        test_df_extreme = test_df_features_only.head(5).copy()
        test_df_extreme.loc[0, "service"] = "brand_new_unseen_service"
        train_max_dur = float(train_df["duration"].max())
        test_df_extreme.loc[0, "duration"] = train_max_dur + 5000.0
        X_ext = transform_frame(pp, test_df_extreme)
        self.assertEqual(X_ext.shape[1], X_tr.shape[1])
        self.assertTrue(np.isfinite(X_ext).all())
        self.assertGreater(float(X_ext[0, 0]), 1.0)

    def test_04_feature_selection_ordering_and_topk_ablation(self):
        pp = build_preprocessor()
        X_tr = fit_transform_train(pp, self.train_sample.iloc[:400])
        X_va = transform_frame(pp, self.train_sample.iloc[400:550])
        y_tr = binary_labels(self.train_sample.iloc[:400]["label"]).to_numpy()
        y_va = binary_labels(self.train_sample.iloc[400:550]["label"]).to_numpy()
        names = get_processed_feature_names(pp)

        rf = train_random_forest(X_tr, y_tr, n_estimators=30, random_state=42)
        imp_series, selected = rank_and_select_features(rf, names, top_k=12)
        self.assertEqual(len(selected), 12)
        self.assertTrue(imp_series.is_monotonic_decreasing)

        table = build_feature_importance_table(rf, names, top_k=12)
        self.assertEqual(int(table["selected"].sum()), 12)
        self.assertEqual(int((~table["selected"]).sum()), len(names) - 12)

        Xs = select_columns(X_va, names, selected)
        self.assertEqual(Xs.shape, (len(X_va), 12))

        ablation = evaluate_topk_configurations(
            X_tr, y_tr, X_va, y_va, names, rf_full_model=rf, candidate_ks=[8, 12, 20]
        )
        self.assertEqual(len(ablation), 3)
        self.assertIn("val_macro_f1", ablation.columns)

    def test_05_lstm_window_shapes_and_class_weights(self):
        rng = np.random.default_rng(7)
        X = rng.random((50, 10), dtype=np.float32)
        y = rng.integers(0, 2, size=50, dtype=np.int32)

        Xw_pad, yw_pad = make_windows(X, y, sequence_length=5, pad_initial=True)
        self.assertEqual(Xw_pad.shape, (50, 5, 10))
        self.assertEqual(yw_pad.shape, (50,))
        np.testing.assert_array_equal(yw_pad, y)
        np.testing.assert_allclose(Xw_pad[4], X[0:5])
        np.testing.assert_allclose(Xw_pad[10], X[6:11])

        Xw_unpad, yw_unpad = make_windows(X, y, sequence_length=5, pad_initial=False)
        self.assertEqual(Xw_unpad.shape, (46, 5, 10))
        self.assertEqual(yw_unpad.shape, (46,))

        Xw_small, _ = make_windows(X[:3], None, sequence_length=5, pad_initial=True)
        self.assertEqual(Xw_small.shape, (3, 5, 10))

        # Verify smoothed class weights stay bounded on severe imbalance
        imbalanced_y = np.array([0] * 10000 + [1] * 5000 + [4] * 5, dtype=np.int32)
        cw = calculate_class_weights(imbalanced_y, num_classes=5)
        self.assertLessEqual(max(cw.values()), CLASS_WEIGHT_MAX)
        self.assertGreater(cw[4], cw[0])

    def test_06_end_to_end_subset_binary_and_multiclass(self):
        subset_train = _stratified_subset(self.full_train, n_total=450, random_state=42)
        subset_test = _stratified_subset(self.full_test, n_total=200, random_state=99)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tr_path = tmp_dir / "train_sub.txt"
            te_path = tmp_dir / "test_sub.txt"
            subset_train.to_csv(tr_path, index=False, header=False)
            subset_test.to_csv(te_path, index=False, header=False)

            for mode in ("binary", "multiclass"):
                res = train_initial(
                    tr_path,
                    te_path,
                    model_dir=tmp_dir / "models",
                    top_k=15,
                    sequence_length=4,
                    epochs=2,
                    batch_size=32,
                    mode=mode,
                    run_ablation=True,
                    evaluation_dir=tmp_dir / "eval",
                    plots_dir=tmp_dir / "plots",
                    processed_dir=tmp_dir / "proc",
                )
                expected_n_classes = 2 if mode == "binary" else 5
                self.assertEqual(res["metrics"]["total_records"], len(subset_test))
                self.assertEqual(len(res["metrics"]["confusion_matrix"]), expected_n_classes)

                bundle = load_saved_model(tmp_dir / "models", mode=mode)
                preds = predict_frame(
                    subset_test[FEATURES],
                    bundle["preprocessor"],
                    bundle["feature_names"],
                    bundle["selected_features"],
                    bundle["lstm_model"],
                    sequence_length=bundle["info"]["sequence_length"],
                    mode=mode,
                    class_names=bundle["info"]["class_names"],
                )
                self.assertEqual(len(preds), len(subset_test))
                self.assertIn("predicted_class", preds.columns)
                self.assertIn("attack_probability", preds.columns)
                self.assertIn("confidence", preds.columns)

                tiny_preds = predict_frame(
                    subset_test[FEATURES].head(2),
                    bundle["preprocessor"],
                    bundle["feature_names"],
                    bundle["selected_features"],
                    bundle["lstm_model"],
                    sequence_length=bundle["info"]["sequence_length"],
                    mode=mode,
                    class_names=bundle["info"]["class_names"],
                )
                self.assertEqual(len(tiny_preds), 2)

    def test_07_drift_monitoring_calculations(self):
        ref = self.train_sample.iloc[:250].copy()
        same = self.train_sample.iloc[:250].copy()
        shifted = self.train_sample.iloc[250:500].copy()
        shifted["src_bytes"] = shifted["src_bytes"] + 50000
        shifted["count"] = shifted["count"] + 200

        rep_same, drift_same = compare_numeric_distributions(ref, same, p_threshold=0.05)
        self.assertFalse(drift_same)
        self.assertEqual(int(rep_same["potential_drift"].sum()), 0)

        rep_shift, drift_shift = compare_numeric_distributions(ref, shifted, p_threshold=0.05)
        self.assertTrue(drift_shift)
        self.assertTrue(
            bool(rep_shift.loc[rep_shift["feature"] == "src_bytes", "potential_drift"].iloc[0])
        )

        with tempfile.TemporaryDirectory() as tmp:
            mon = monitor_traffic_batch(
                ref,
                shifted[FEATURES],
                bundle=None,
                save_history=True,
                monitoring_dir=Path(tmp),
                batch_name="test_unlabelled",
            )
            self.assertTrue(mon["summary"]["any_feature_drift"])
            self.assertIsNone(mon["summary"]["performance_degradation_detected"])

    def test_08_adaptive_update_validation_and_behavior(self):
        subset_train = self.train_sample.iloc[:350].copy()
        new_labelled = self.test_sample.iloc[:150].copy()
        val_batch = self.test_sample.iloc[150:250].copy()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tr_path = tmp_dir / "tr.txt"
            te_path = tmp_dir / "te.txt"
            subset_train.to_csv(tr_path, index=False, header=False)
            val_batch.to_csv(te_path, index=False, header=False)

            train_initial(
                tr_path,
                te_path,
                model_dir=tmp_dir / "models",
                top_k=15,
                sequence_length=4,
                epochs=2,
                batch_size=32,
                mode="binary",
                evaluation_dir=tmp_dir / "eval",
                plots_dir=tmp_dir / "plots",
                processed_dir=tmp_dir / "proc",
            )

            unlabelled = new_labelled[FEATURES].copy()
            with self.assertRaises(ValueError):
                adaptive_retrain(
                    unlabelled,
                    subset_train,
                    val_batch,
                    model_dir=tmp_dir / "models",
                    adaptive_dir=tmp_dir / "adaptive",
                    plots_dir=tmp_dir / "plots",
                    evaluation_dir=tmp_dir / "eval",
                    epochs=2,
                )

            out = adaptive_retrain(
                new_labelled,
                subset_train,
                val_batch,
                model_dir=tmp_dir / "models",
                adaptive_dir=tmp_dir / "adaptive",
                plots_dir=tmp_dir / "plots",
                evaluation_dir=tmp_dir / "eval",
                epochs=2,
                batch_size=32,
            )
            self.assertIn("accepted", out)
            self.assertIn("comparison_table", out)
            self.assertGreater(out["update_seconds"], 0.0)
            self.assertTrue((tmp_dir / "adaptive" / "adaptive_retrain_summary_binary.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)