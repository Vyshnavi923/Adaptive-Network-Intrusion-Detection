"""
Reproducible CLI runner for full NSL-KDD training, evaluation, prediction,
drift monitoring, and controlled adaptive retraining experiments.
"""

import json
import sys

from config import (
    TRAIN_FILE,
    TEST_FILE,
    MODEL_DIR,
    PREDICTION_DIR,
    EVALUATION_DIR,
    TOP_K_FEATURES,
    SEQUENCE_LENGTH,
    EPOCHS,
    BATCH_SIZE,
)
from src.data_loader import load_nsl_kdd
from src.pipeline import train_initial, load_saved_model, set_active_mode
from src.detection import predict_frame, summarize_predictions
from src.monitoring import monitor_traffic_batch
from src.adaptive_update import adaptive_retrain


def main():
    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        print(
            f"Missing NSL-KDD files.\nExpected:\n  {TRAIN_FILE}\n  {TEST_FILE}",
            file=sys.stderr,
        )
        sys.exit(1)

    print("=== 1. Training & Evaluating Binary Hybrid RF-LSTM (with Top-K Ablation) ===")
    bin_res = train_initial(
        TRAIN_FILE,
        TEST_FILE,
        model_dir=MODEL_DIR,
        top_k=TOP_K_FEATURES,
        sequence_length=SEQUENCE_LENGTH,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        mode="binary",
        run_ablation=True,
    )
    print(
        f"[Binary] RF All Acc={bin_res['rf_metrics']['accuracy']:.4f} | "
        f"RF-LSTM Acc={bin_res['metrics']['accuracy']:.4f}, "
        f"Macro F1={bin_res['metrics']['macro_f1']:.4f}, "
        f"FAR={bin_res['metrics']['false_alarm_rate']:.4f}, "
        f"Time={bin_res['training_seconds']:.2f}s"
    )

    print("\n=== 2. Training & Evaluating Multiclass Hybrid RF-LSTM (5 Categories) ===")
    mc_res = train_initial(
        TRAIN_FILE,
        TEST_FILE,
        model_dir=MODEL_DIR,
        top_k=TOP_K_FEATURES,
        sequence_length=SEQUENCE_LENGTH,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        mode="multiclass",
        run_ablation=True,
    )
    print(
        f"[Multiclass] RF All Acc={mc_res['rf_metrics']['accuracy']:.4f} | "
        f"RF-LSTM Acc={mc_res['metrics']['accuracy']:.4f}, "
        f"Macro F1={mc_res['metrics']['macro_f1']:.4f}, "
        f"Weighted F1={mc_res['metrics']['weighted_f1']:.4f}, "
        f"FAR={mc_res['metrics']['false_alarm_rate']:.4f}, "
        f"Time={mc_res['training_seconds']:.2f}s"
    )

    set_active_mode(MODEL_DIR, "binary")
    bin_bundle = load_saved_model(MODEL_DIR, mode="binary")

    print("\n=== 3. Running 1-to-1 Aligned Intrusion Detection on KDDTest+ (22,544 records) ===")
    train_df = load_nsl_kdd(TRAIN_FILE)
    test_df = load_nsl_kdd(TEST_FILE)

    preds = predict_frame(
        test_df,
        bin_bundle["preprocessor"],
        bin_bundle["feature_names"],
        bin_bundle["selected_features"],
        bin_bundle["lstm_model"],
        sequence_length=bin_bundle["info"]["sequence_length"],
        mode="binary",
        class_names=bin_bundle["info"]["class_names"],
    )
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_csv(PREDICTION_DIR / "predictions.csv", index=False)
    pred_summary = summarize_predictions(preds)
    print(f"Predictions saved: {len(preds)} rows (input {len(test_df)} rows) | Summary: {pred_summary}")

    mc_bundle = load_saved_model(MODEL_DIR, mode="multiclass")
    mc_preds = predict_frame(
        test_df,
        mc_bundle["preprocessor"],
        mc_bundle["feature_names"],
        mc_bundle["selected_features"],
        mc_bundle["lstm_model"],
        sequence_length=mc_bundle["info"]["sequence_length"],
        mode="multiclass",
        class_names=mc_bundle["info"]["class_names"],
    )
    mc_preds.to_csv(PREDICTION_DIR / "predictions_multiclass.csv", index=False)

    print("\n=== 4. Running Controlled Traffic & Drift Monitoring Windows ===")
    ref_sample = train_df.sample(n=min(20000, len(train_df)), random_state=42).reset_index(drop=True)
    w1 = test_df.iloc[:5000].reset_index(drop=True)
    w2 = test_df.iloc[5000:10000].reset_index(drop=True)

    m1 = monitor_traffic_batch(
        ref_sample,
        w1,
        bundle=bin_bundle,
        baseline_metrics=bin_res["metrics"],
        batch_name="KDDTest+_window_1",
    )
    m2 = monitor_traffic_batch(
        ref_sample,
        w2,
        bundle=bin_bundle,
        baseline_metrics=bin_res["metrics"],
        batch_name="KDDTest+_window_2",
    )
    print(
        f"Window 1 Status: {m1['summary']['overall_status']} | "
        f"Drifting: {m1['summary']['drifting_features_count']}/{m1['summary']['monitored_features_count']} "
        f"({m1['summary']['drift_percentage']:.1f}%)"
    )
    print(
        f"Window 2 Status: {m2['summary']['overall_status']} | "
        f"Drifting: {m2['summary']['drifting_features_count']}/{m2['summary']['monitored_features_count']} "
        f"({m2['summary']['drift_percentage']:.1f}%)"
    )

    print("\n=== 5. Running Controlled Adaptive Model Update Experiment (Binary) ===")
    mid = len(test_df) // 2
    new_verified_batch = test_df.iloc[:mid].reset_index(drop=True)
    held_out_new_val = test_df.iloc[mid:].reset_index(drop=True)

    adap_res = adaptive_retrain(
        new_labelled_df=new_verified_batch,
        reference_train_df=train_df,
        validation_df=held_out_new_val,
        model_dir=MODEL_DIR,
        mode="binary",
        top_k=TOP_K_FEATURES,
        sequence_length=SEQUENCE_LENGTH,
        epochs=25,
        batch_size=BATCH_SIZE,
    )
    print(
        f"[Adaptive Binary] Status={adap_res['status']} | "
        f"Update Time={adap_res['update_seconds']:.2f}s | "
        f"New Val Acc: {adap_res['before_metrics']['accuracy']:.4f} -> {adap_res['metrics']['accuracy']:.4f} | "
        f"New Val Macro F1: {adap_res['before_metrics']['macro_f1']:.4f} -> {adap_res['metrics']['macro_f1']:.4f} | "
        f"Hist Val Macro F1: {adap_res['before_hist_metrics']['macro_f1']:.4f} -> {adap_res['after_hist_metrics']['macro_f1']:.4f}"
    )

    summary_path = EVALUATION_DIR / "full_experiment_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "binary_initial": bin_res["metrics"],
            "binary_rf_all": bin_res["rf_metrics"],
            "binary_rf_topk": bin_res["rf_topk_metrics"],
            "multiclass_initial": mc_res["metrics"],
            "multiclass_rf_all": mc_res["rf_metrics"],
            "multiclass_rf_topk": mc_res["rf_topk_metrics"],
            "prediction_summary_binary": pred_summary,
            "monitoring_window_1": m1["summary"],
            "monitoring_window_2": m2["summary"],
            "adaptive_update_binary": adap_res["summary"],
        }, f, indent=2)
    print(f"\nAll experiment results saved under {EVALUATION_DIR.parent}")


if __name__ == "__main__":
    main()