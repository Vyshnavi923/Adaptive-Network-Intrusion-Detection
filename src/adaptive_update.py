import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from config import (
    MODEL_DIR,
    BACKUP_MODEL_DIR,
    ADAPTIVE_DIR,
    EVALUATION_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    TOP_K_FEATURES,
    SEQUENCE_LENGTH,
    BATCH_SIZE,
    LSTM_UNITS,
    LSTM_DENSE_UNITS,
    DROPOUT,
    LEARNING_RATE,
    MIN_ADAPTIVE_SAMPLES,
    ADAPTIVE_VALIDATION_SIZE,
    ADAPTIVE_REPLAY_MAX_SAMPLES,
    MAX_PERFORMANCE_DROP,
    KS_P_VALUE_THRESHOLD,
    DRIFT_FEATURE_RATIO_THRESHOLD,
)
from .data_loader import encode_targets, get_class_names
from .preprocessing import (
    build_preprocessor,
    fit_transform_train,
    transform_frame,
    get_processed_feature_names,
)
from .feature_selection import (
    train_random_forest,
    rank_and_select_features,
    build_feature_importance_table,
    select_columns,
)
from .lstm_model import train_lstm, predict_lstm
from .evaluation import calculate_metrics, plot_model_comparison
from .monitoring import compare_numeric_distributions
from .pipeline import load_saved_model, _save_bundle_to_disk


def _stratified_sample(df, labels, max_samples, random_state=RANDOM_STATE):
    """Draw a representative stratified sample from historical training data to mitigate catastrophic forgetting."""
    labels_arr = np.asarray(labels, dtype=np.int32)
    if max_samples is None or len(df) <= int(max_samples):
        return df.reset_index(drop=True), labels_arr

    indices = np.arange(len(df))
    try:
        sampled_idx, _ = train_test_split(
            indices,
            train_size=int(max_samples),
            random_state=int(random_state),
            stratify=labels_arr,
        )
    except ValueError:
        rng = np.random.default_rng(int(random_state))
        sampled_idx = rng.choice(len(df), size=int(max_samples), replace=False)

    sampled_idx = np.sort(sampled_idx)
    return df.iloc[sampled_idx].reset_index(drop=True), labels_arr[sampled_idx]


def _safe_stratified_split(df, y, test_size, random_state):
    y_arr = np.asarray(y, dtype=np.int32)
    indices = np.arange(len(df))
    try:
        fit_idx, val_idx = train_test_split(
            indices, test_size=test_size, random_state=int(random_state), stratify=y_arr
        )
    except ValueError:
        fit_idx, val_idx = train_test_split(
            indices, test_size=test_size, random_state=int(random_state), shuffle=True
        )
    fit_idx = np.sort(fit_idx)
    val_idx = np.sort(val_idx)
    return (
        df.iloc[fit_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
        y_arr[fit_idx],
        y_arr[val_idx],
    )


def _evaluate_bundle_on_df(bundle, df, mode, class_names):
    y_true = encode_targets(df["label"], mode=mode).to_numpy()
    X = transform_frame(bundle["preprocessor"], df)
    Xs = select_columns(X, bundle["feature_names"], bundle["selected_features"])
    seq_len = int(bundle["info"].get("sequence_length", SEQUENCE_LENGTH))
    t0 = time.perf_counter()
    y_pred, y_prob = predict_lstm(
        bundle["lstm_model"], Xs, sequence_length=seq_len, pad_initial=True
    )
    pred_time = time.perf_counter() - t0
    return calculate_metrics(
        y_true, y_pred, y_prob=y_prob, class_names=class_names, prediction_seconds=pred_time
    )


def _backup_active_model(model_dir, backup_dir, mode):
    model_dir = Path(model_dir)
    backup_mode_dir = Path(backup_dir) / mode
    backup_mode_dir.mkdir(parents=True, exist_ok=True)
    files_to_backup = [
        model_dir / "preprocessing" / f"preprocessor_{mode}.joblib",
        model_dir / "preprocessing" / f"processed_feature_names_{mode}.joblib",
        model_dir / "random_forest" / f"random_forest_{mode}.joblib",
        model_dir / "random_forest" / f"selected_features_{mode}.joblib",
        model_dir / "random_forest" / f"feature_importance_{mode}.csv",
        model_dir / "lstm" / f"lstm_model_{mode}.keras",
        model_dir / f"metrics_{mode}.json",
        model_dir / f"training_info_{mode}.json",
        model_dir / f"rf_baseline_metrics_{mode}.json",
        model_dir / f"training_history_{mode}.json",
    ]
    for src in files_to_backup:
        if src.exists():
            shutil.copy2(src, backup_mode_dir / src.name)


def adaptive_retrain(
    new_labelled_df,
    reference_train_df,
    validation_df=None,
    model_dir=MODEL_DIR,
    adaptive_dir=ADAPTIVE_DIR,
    plots_dir=PLOTS_DIR,
    evaluation_dir=EVALUATION_DIR,
    mode=None,
    top_k=None,
    sequence_length=None,
    epochs=25,
    batch_size=BATCH_SIZE,
    replay_max_samples=ADAPTIVE_REPLAY_MAX_SAMPLES,
    max_performance_drop=MAX_PERFORMANCE_DROP,
    p_threshold=KS_P_VALUE_THRESHOLD,
    random_state=RANDOM_STATE,
    test_eval_df=None,
):
    """
    Controlled closed-loop adaptive model update workflow with strict ground-truth
    verification, historical replay, RF re-selection, LSTM retraining, and regression gate.
    """
    if "label" not in new_labelled_df.columns:
        raise ValueError("Adaptive update requires verified ground-truth 'label' column in new data.")
    if "label" not in reference_train_df.columns:
        raise ValueError("Reference training data must contain 'label' column.")
    if validation_df is not None and "label" not in validation_df.columns:
        raise ValueError("Validation batch must contain verified 'label' column.")
    if len(new_labelled_df) < MIN_ADAPTIVE_SAMPLES:
        raise ValueError(
            f"At least {MIN_ADAPTIVE_SAMPLES} newly labelled records are required for adaptive updating."
        )
    if len(reference_train_df) < MIN_ADAPTIVE_SAMPLES:
        raise ValueError(
            f"At least {MIN_ADAPTIVE_SAMPLES} reference records are required for adaptive updating."
        )

    model_dir = Path(model_dir)
    adaptive_dir = Path(adaptive_dir)
    plots_dir = Path(plots_dir)
    evaluation_dir = Path(evaluation_dir)
    for d in [adaptive_dir, plots_dir, evaluation_dir]:
        d.mkdir(parents=True, exist_ok=True)

    current_bundle = load_saved_model(model_dir, mode=mode)
    current_info = current_bundle["info"]
    active_mode = mode or current_info.get("mode", "binary")
    class_names = get_class_names(active_mode)
    num_classes = len(class_names)

    effective_top_k = int(top_k if top_k is not None else current_info.get("top_k", TOP_K_FEATURES))
    effective_seq = int(sequence_length if sequence_length is not None else current_info.get("sequence_length", SEQUENCE_LENGTH))

    update_start = time.perf_counter()

    drift_report, any_drift = compare_numeric_distributions(
        reference_train_df, new_labelled_df, p_threshold=p_threshold
    )
    drifting_count = int(drift_report["potential_drift"].sum()) if not drift_report.empty else 0
    monitored_count = int(len(drift_report))
    drift_pct = (drifting_count / monitored_count * 100.0) if monitored_count > 0 else 0.0

    y_ref_all = encode_targets(reference_train_df["label"], mode=active_mode).to_numpy()
    hist_fit_df, hist_val_df, y_hist_fit, y_hist_val = _safe_stratified_split(
        reference_train_df, y_ref_all, test_size=0.15, random_state=random_state
    )

    if validation_df is not None:
        new_fit_df = new_labelled_df.reset_index(drop=True)
        new_val_df = validation_df.reset_index(drop=True)
        y_new_fit = encode_targets(new_fit_df["label"], mode=active_mode).to_numpy()
        y_new_val = encode_targets(new_val_df["label"], mode=active_mode).to_numpy()
    else:
        y_new_all = encode_targets(new_labelled_df["label"], mode=active_mode).to_numpy()
        new_fit_df, new_val_df, y_new_fit, y_new_val = _safe_stratified_split(
            new_labelled_df, y_new_all, test_size=ADAPTIVE_VALIDATION_SIZE, random_state=random_state
        )

    combined_val_df = pd.concat([hist_val_df, new_val_df], ignore_index=True)

    before_hist_metrics = _evaluate_bundle_on_df(current_bundle, hist_val_df, active_mode, class_names)
    before_new_metrics = _evaluate_bundle_on_df(current_bundle, new_val_df, active_mode, class_names)
    before_combined_metrics = _evaluate_bundle_on_df(current_bundle, combined_val_df, active_mode, class_names)
    before_test_metrics = (
        _evaluate_bundle_on_df(current_bundle, test_eval_df, active_mode, class_names)
        if test_eval_df is not None
        else None
    )

    replay_df, y_replay = _stratified_sample(
        hist_fit_df, y_hist_fit, max_samples=replay_max_samples, random_state=random_state
    )
    combined_fit_df = pd.concat([replay_df, new_fit_df], ignore_index=True)
    y_combined_fit = np.concatenate([y_replay, y_new_fit]).astype(np.int32)
    y_combined_val = np.concatenate([y_hist_val, y_new_val]).astype(np.int32)

    preprocessor = build_preprocessor()
    X_fit = fit_transform_train(preprocessor, combined_fit_df)
    X_combined_val = transform_frame(preprocessor, combined_val_df)
    feature_names = get_processed_feature_names(preprocessor)

    rf_updated = train_random_forest(X_fit, y_combined_fit, random_state=random_state)
    importance_series, selected_updated = rank_and_select_features(
        rf_updated, feature_names, top_k=effective_top_k
    )
    importance_table = build_feature_importance_table(
        rf_updated, feature_names, top_k=effective_top_k
    )

    X_fit_sel = select_columns(X_fit, feature_names, selected_updated)
    X_combined_val_sel = select_columns(X_combined_val, feature_names, selected_updated)

    ckpt_path = model_dir / "lstm" / f"lstm_adaptive_candidate_{active_mode}.keras"
    try:
        lstm_updated, history = train_lstm(
            X_fit_sel,
            y_combined_fit,
            X_validation=X_combined_val_sel,
            y_validation=y_combined_val,
            sequence_length=effective_seq,
            num_classes=num_classes,
            lstm_units=int(current_info.get("lstm_units", LSTM_UNITS)),
            dense_units=int(current_info.get("dense_units", LSTM_DENSE_UNITS)),
            dropout=float(current_info.get("dropout", DROPOUT)),
            epochs=int(epochs),
            batch_size=int(batch_size),
            learning_rate=float(current_info.get("learning_rate", LEARNING_RATE)),
            checkpoint_path=ckpt_path,
            pad_initial=True,
            random_state=random_state,
        )
    finally:
        if ckpt_path.exists():
            ckpt_path.unlink(missing_ok=True)

    update_seconds = time.perf_counter() - update_start

    candidate_bundle = {
        "preprocessor": preprocessor,
        "rf_model": rf_updated,
        "feature_names": feature_names,
        "selected_features": selected_updated,
        "lstm_model": lstm_updated,
        "info": {**current_info, "sequence_length": effective_seq, "top_k": len(selected_updated)},
    }

    after_hist_metrics = _evaluate_bundle_on_df(candidate_bundle, hist_val_df, active_mode, class_names)
    after_new_metrics = _evaluate_bundle_on_df(candidate_bundle, new_val_df, active_mode, class_names)
    after_combined_metrics = _evaluate_bundle_on_df(candidate_bundle, combined_val_df, active_mode, class_names)
    after_test_metrics = (
        _evaluate_bundle_on_df(candidate_bundle, test_eval_df, active_mode, class_names)
        if test_eval_df is not None
        else None
    )

    hist_f1_delta = after_hist_metrics["macro_f1"] - before_hist_metrics["macro_f1"]
    hist_acc_delta = after_hist_metrics["accuracy"] - before_hist_metrics["accuracy"]
    new_f1_delta = after_new_metrics["macro_f1"] - before_new_metrics["macro_f1"]
    combined_f1_delta = after_combined_metrics["macro_f1"] - before_combined_metrics["macro_f1"]

    no_historical_regression = (
        hist_f1_delta >= -float(max_performance_drop)
        and hist_acc_delta >= -float(max_performance_drop)
    )
    new_or_combined_maintained_or_improved = (
        new_f1_delta >= -0.005
        and (new_f1_delta > 0.0 or combined_f1_delta >= -0.002)
    )
    accepted = bool(no_historical_regression and new_or_combined_maintained_or_improved)

    rejection_reasons = []
    if not no_historical_regression:
        rejection_reasons.append(
            f"Historical regression exceeded tolerance ({max_performance_drop:.3f}): "
            f"macro_f1_delta={hist_f1_delta:+.4f}, acc_delta={hist_acc_delta:+.4f}."
        )
    if not new_or_combined_maintained_or_improved:
        rejection_reasons.append(
            f"Candidate did not maintain or improve adaptation/combined macro F1: "
            f"new_macro_f1_delta={new_f1_delta:+.4f}, combined_macro_f1_delta={combined_f1_delta:+.4f}."
        )

    prev_selected = list(current_bundle["selected_features"])
    retained_features = [f for f in selected_updated if f in prev_selected]
    added_features = [f for f in selected_updated if f not in prev_selected]
    removed_features = [f for f in prev_selected if f not in selected_updated]

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    history_dict = {key: [float(v) for v in vals] for key, vals in history.history.items()}

    if accepted:
        _backup_active_model(model_dir, BACKUP_MODEL_DIR, active_mode)
        updated_info = {
            **current_info,
            "mode": active_mode,
            "class_names": class_names,
            "num_classes": num_classes,
            "sequence_length": effective_seq,
            "top_k": len(selected_updated),
            "total_processed_features": len(feature_names),
            "update_seconds": float(update_seconds),
            "timestamp": timestamp,
            "model_version": "adaptive_updated",
            "retrained_on_replay_samples": int(len(replay_df)),
            "retrained_on_new_samples": int(len(new_fit_df)),
        }
        deployed_metrics = after_test_metrics if after_test_metrics is not None else after_combined_metrics
        deployed_metrics = {
            **deployed_metrics,
            "update_seconds": float(update_seconds),
            "evaluated_on": "test_eval" if after_test_metrics is not None else "combined_validation",
        }
        if current_bundle.get("metrics") and "training_seconds" in current_bundle["metrics"]:
            deployed_metrics["training_seconds"] = current_bundle["metrics"]["training_seconds"]

        _save_bundle_to_disk(
            model_dir=model_dir,
            mode=active_mode,
            preprocessor=preprocessor,
            rf_model=rf_updated,
            feature_names=feature_names,
            selected_features=selected_updated,
            importance_table=importance_table,
            lstm_model=lstm_updated,
            metrics=deployed_metrics,
            training_info=updated_info,
            history_dict=history_dict,
        )

    comp_rows = [
        {"stage": "Initial Model (Historical Val)", "model": "Initial RF-LSTM (Hist Val)", **before_hist_metrics},
        {"stage": "Updated Candidate (Historical Val)", "model": "Updated RF-LSTM (Hist Val)", **after_hist_metrics},
        {"stage": "Initial Model (New Traffic Val)", "model": "Initial RF-LSTM (New Val)", **before_new_metrics},
        {"stage": "Updated Candidate (New Traffic Val)", "model": "Updated RF-LSTM (New Val)", **after_new_metrics},
        {"stage": "Initial Model (Combined Val)", "model": "Initial RF-LSTM (Combined)", **before_combined_metrics},
        {"stage": "Updated Candidate (Combined Val)", "model": "Updated RF-LSTM (Combined)", **after_combined_metrics},
    ]
    if before_test_metrics is not None and after_test_metrics is not None:
        comp_rows.extend([
            {"stage": "Initial Model (KDDTest+)", "model": "Initial RF-LSTM (KDDTest+)", **before_test_metrics},
            {"stage": "Updated Candidate (KDDTest+)", "model": "Updated RF-LSTM (KDDTest+)", **after_test_metrics},
        ])

    comparison_df = pd.DataFrame([
        {
            "stage": r["stage"],
            "model": r["model"],
            "accuracy": r["accuracy"],
            "precision": r["precision"],
            "recall": r["recall"],
            "f1_score": r["f1_score"],
            "macro_f1": r["macro_f1"],
            "weighted_f1": r["weighted_f1"],
            "false_alarm_rate": r["false_alarm_rate"],
            "roc_auc": r.get("roc_auc"),
        }
        for r in comp_rows
    ])
    comparison_df.to_csv(adaptive_dir / f"initial_vs_updated_comparison_{active_mode}.csv", index=False)
    comparison_df.to_csv(evaluation_dir / f"initial_vs_updated_comparison_{active_mode}.csv", index=False)

    plot_subset = comparison_df[comparison_df["stage"].isin([
        "Initial Model (New Traffic Val)",
        "Updated Candidate (New Traffic Val)",
        "Initial Model (Combined Val)",
        "Updated Candidate (Combined Val)",
    ])]
    fig_comp = plot_model_comparison(
        plot_subset,
        save_path=plots_dir / f"initial_vs_updated_comparison_{active_mode}.png",
        title=f"Initial vs Updated RF-LSTM Comparison ({active_mode.title()})",
    )
    plt.close(fig_comp)

    adaptive_summary = {
        "timestamp": timestamp,
        "mode": active_mode,
        "accepted": accepted,
        "status": "ACCEPTED_AND_DEPLOYED" if accepted else "REJECTED_PREVIOUS_PRESERVED",
        "rejection_reasons": rejection_reasons,
        "update_seconds": float(update_seconds),
        "drift_check": {
            "any_drift": bool(any_drift),
            "drifting_features": drifting_count,
            "monitored_features": monitored_count,
            "drift_percentage": float(drift_pct),
            "significant_drift": bool((drifting_count / monitored_count) >= DRIFT_FEATURE_RATIO_THRESHOLD) if monitored_count > 0 else False,
        },
        "data_counts": {
            "replay_train_samples": int(len(replay_df)),
            "new_train_samples": int(len(new_fit_df)),
            "historical_val_samples": int(len(hist_val_df)),
            "new_val_samples": int(len(new_val_df)),
        },
        "feature_selection_diff": {
            "previous_selected": prev_selected,
            "updated_selected": selected_updated,
            "retained_count": len(retained_features),
            "added_features": added_features,
            "removed_features": removed_features,
        },
        "deltas": {
            "historical_val_macro_f1_delta": float(hist_f1_delta),
            "historical_val_accuracy_delta": float(hist_acc_delta),
            "new_val_macro_f1_delta": float(new_f1_delta),
            "combined_val_macro_f1_delta": float(combined_f1_delta),
        },
        "before": {
            "historical_val": before_hist_metrics,
            "new_val": before_new_metrics,
            "combined_val": before_combined_metrics,
            "test_eval": before_test_metrics,
        },
        "after": {
            "historical_val": after_hist_metrics,
            "new_val": after_new_metrics,
            "combined_val": after_combined_metrics,
            "test_eval": after_test_metrics,
        },
    }

    with open(adaptive_dir / f"adaptive_retrain_summary_{active_mode}.json", "w") as f:
        json.dump(adaptive_summary, f, indent=2)

    history_log_path = adaptive_dir / "adaptive_update_history.json"
    prev_logs = []
    if history_log_path.exists():
        try:
            prev_logs = json.loads(history_log_path.read_text())
        except Exception:
            prev_logs = []
    prev_logs.append({
        "timestamp": timestamp,
        "mode": active_mode,
        "accepted": accepted,
        "status": adaptive_summary["status"],
        "update_seconds": float(update_seconds),
        "new_val_acc_before": before_new_metrics["accuracy"],
        "new_val_acc_after": after_new_metrics["accuracy"],
        "new_val_macro_f1_before": before_new_metrics["macro_f1"],
        "new_val_macro_f1_after": after_new_metrics["macro_f1"],
        "hist_val_macro_f1_before": before_hist_metrics["macro_f1"],
        "hist_val_macro_f1_after": after_hist_metrics["macro_f1"],
    })
    with open(history_log_path, "w") as f:
        json.dump(prev_logs, f, indent=2)

    return {
        "accepted": accepted,
        "status": adaptive_summary["status"],
        "rejection_reasons": rejection_reasons,
        "update_seconds": float(update_seconds),
        "summary": adaptive_summary,
        "comparison_table": comparison_df,
        "metrics": after_new_metrics,
        "before_metrics": before_new_metrics,
        "before_hist_metrics": before_hist_metrics,
        "after_hist_metrics": after_hist_metrics,
        "before_combined_metrics": before_combined_metrics,
        "after_combined_metrics": after_combined_metrics,
        "before_test_metrics": before_test_metrics,
        "after_test_metrics": after_test_metrics,
        "preprocessor": preprocessor,
        "rf_model": rf_updated,
        "feature_names": feature_names,
        "selected_features": selected_updated,
        "previous_selected_features": prev_selected,
        "added_features": added_features,
        "removed_features": removed_features,
        "lstm_model": lstm_updated,
        "importance": importance_series,
        "importance_table": importance_table,
        "history": history_dict,
    }