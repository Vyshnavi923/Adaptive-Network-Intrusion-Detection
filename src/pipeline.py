import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from config import (
    MODEL_DIR,
    PROCESSED_DATA_DIR,
    EVALUATION_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    VALIDATION_SIZE,
    TOP_K_FEATURES,
    SEQUENCE_LENGTH,
    LSTM_UNITS,
    LSTM_DENSE_UNITS,
    DROPOUT,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
)
from .data_loader import (
    load_nsl_kdd,
    encode_targets,
    get_class_names,
    dataset_quality_report,
)
from .preprocessing import (
    build_preprocessor,
    fit_transform_train,
    transform_frame,
    get_processed_feature_names,
    preprocessing_summary,
)
from .feature_selection import (
    train_random_forest,
    rank_and_select_features,
    build_feature_importance_table,
    select_columns,
    evaluate_topk_configurations,
    plot_feature_importance,
)
from .lstm_model import train_lstm, predict_lstm
from .evaluation import (
    calculate_metrics,
    plot_confusion_matrix,
    plot_training_history,
    plot_model_comparison,
    plot_per_class_metrics,
    plot_roc_curves,
)


def _safe_stratified_split_indices(y, val_size, random_state):
    """Split row indices with stratification when valid, then sort to preserve row order."""
    indices = np.arange(len(y))
    try:
        fit_idx, val_idx = train_test_split(
            indices,
            test_size=val_size,
            random_state=int(random_state),
            stratify=y,
        )
    except ValueError:
        fit_idx, val_idx = train_test_split(
            indices,
            test_size=val_size,
            random_state=int(random_state),
            shuffle=True,
        )
    return np.sort(fit_idx), np.sort(val_idx)


def _save_bundle_to_disk(
    model_dir,
    mode,
    preprocessor,
    rf_model,
    feature_names,
    selected_features,
    importance_table,
    lstm_model,
    metrics,
    training_info,
    rf_baseline_metrics=None,
    history_dict=None,
):
    """Save artifacts to organized subdirectories and active root model files."""
    model_dir = Path(model_dir)
    prep_dir = model_dir / "preprocessing"
    rf_dir = model_dir / "random_forest"
    lstm_dir = model_dir / "lstm"
    for d in [model_dir, prep_dir, rf_dir, lstm_dir]:
        d.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, prep_dir / f"preprocessor_{mode}.joblib")
    joblib.dump(feature_names, prep_dir / f"processed_feature_names_{mode}.joblib")
    joblib.dump(rf_model, rf_dir / f"random_forest_{mode}.joblib")
    joblib.dump(selected_features, rf_dir / f"selected_features_{mode}.joblib")
    importance_table.to_csv(rf_dir / f"feature_importance_{mode}.csv", index=False)
    lstm_model.save(lstm_dir / f"lstm_model_{mode}.keras")

    with open(model_dir / f"metrics_{mode}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(model_dir / f"training_info_{mode}.json", "w") as f:
        json.dump(training_info, f, indent=2)
    if rf_baseline_metrics is not None:
        with open(model_dir / f"rf_baseline_metrics_{mode}.json", "w") as f:
            json.dump(rf_baseline_metrics, f, indent=2)
    if history_dict is not None:
        with open(model_dir / f"training_history_{mode}.json", "w") as f:
            json.dump(history_dict, f, indent=2)

    joblib.dump(preprocessor, model_dir / "preprocessor.joblib")
    joblib.dump(feature_names, model_dir / "processed_feature_names.joblib")
    joblib.dump(rf_model, model_dir / "random_forest.joblib")
    joblib.dump(selected_features, model_dir / "selected_features.joblib")
    importance_table.to_csv(model_dir / "feature_importance.csv", index=False)
    lstm_model.save(model_dir / "lstm_model.keras")
    with open(model_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(model_dir / "training_info.json", "w") as f:
        json.dump(training_info, f, indent=2)
    with open(model_dir / "active_model.json", "w") as f:
        json.dump({
            "active_mode": mode,
            "class_names": training_info.get("class_names"),
            "timestamp": training_info.get("timestamp"),
            "model_version": training_info.get("model_version", "initial"),
            "top_k": training_info.get("top_k"),
            "sequence_length": training_info.get("sequence_length"),
        }, f, indent=2)


def generate_evaluation_outputs(
    mode,
    rf_metrics,
    rf_topk_metrics,
    lstm_metrics,
    importance_table,
    history_dict,
    y_test,
    y_prob_lstm,
    dataset_stats,
    evaluation_dir=EVALUATION_DIR,
    plots_dir=PLOTS_DIR,
    processed_dir=PROCESSED_DATA_DIR,
):
    """Save CSV reports, JSON evaluations, and PNG plots under outputs/ and dataset/processed/."""
    evaluation_dir = Path(evaluation_dir)
    plots_dir = Path(plots_dir)
    processed_dir = Path(processed_dir)
    for d in [evaluation_dir, plots_dir, processed_dir]:
        d.mkdir(parents=True, exist_ok=True)

    class_names = lstm_metrics["class_names"]

    with open(processed_dir / "dataset_statistics.json", "w") as f:
        json.dump(dataset_stats, f, indent=2)

    importance_table.to_csv(evaluation_dir / f"feature_importance_{mode}.csv", index=False)
    importance_table[importance_table["selected"]].to_csv(
        evaluation_dir / f"selected_features_{mode}.csv", index=False
    )
    importance_table[~importance_table["selected"]].to_csv(
        evaluation_dir / f"rejected_features_{mode}.csv", index=False
    )

    hist_df = pd.DataFrame(history_dict)
    hist_df.insert(0, "epoch", np.arange(1, len(hist_df) + 1))
    hist_df.to_csv(evaluation_dir / f"training_history_{mode}.csv", index=False)

    eval_payload = {
        "mode": mode,
        "rf_baseline_all_features": rf_metrics,
        "rf_baseline_top_k": rf_topk_metrics,
        "hybrid_rf_lstm": lstm_metrics,
    }
    with open(evaluation_dir / f"initial_evaluation_{mode}.json", "w") as f:
        json.dump(eval_payload, f, indent=2)

    report_df = pd.DataFrame(lstm_metrics["classification_report"]).transpose()
    report_df.to_csv(evaluation_dir / f"classification_report_{mode}.csv")

    cm_df = pd.DataFrame(
        lstm_metrics["confusion_matrix"],
        index=[f"Actual_{c}" for c in class_names],
        columns=[f"Pred_{c}" for c in class_names],
    )
    cm_df.to_csv(evaluation_dir / f"confusion_matrix_{mode}.csv")

    comp_rows = []
    for name, m in [
        ("Random Forest (All Features)", rf_metrics),
        ("Random Forest (Top-K)", rf_topk_metrics),
        ("Hybrid RF-LSTM (Top-K)", lstm_metrics),
    ]:
        comp_rows.append({
            "model": name,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "false_alarm_rate": m["false_alarm_rate"],
            "roc_auc": m.get("roc_auc"),
            "training_seconds": m.get("training_seconds", 0.0),
            "prediction_seconds": m.get("prediction_seconds", 0.0),
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(evaluation_dir / f"rf_vs_lstm_comparison_{mode}.csv", index=False)

    fig_fi = plot_feature_importance(
        importance_table,
        top_n=25,
        save_path=plots_dir / f"feature_importance_{mode}.png",
        title=f"RF Feature Importance Top-25 ({mode.title()} Mode)",
    )
    plt.close(fig_fi)

    fig_hist = plot_training_history(
        history_dict,
        save_path=plots_dir / f"training_history_{mode}.png",
        title=f"Hybrid RF-LSTM Training History ({mode.title()} Mode)",
    )
    plt.close(fig_hist)

    fig_cm_lstm = plot_confusion_matrix(
        lstm_metrics["confusion_matrix"],
        class_names,
        save_path=plots_dir / f"confusion_matrix_rf_lstm_{mode}.png",
        title=f"Hybrid RF-LSTM Confusion Matrix ({mode.title()})",
    )
    plt.close(fig_cm_lstm)

    fig_cm_rf = plot_confusion_matrix(
        rf_metrics["confusion_matrix"],
        class_names,
        save_path=plots_dir / f"confusion_matrix_rf_baseline_{mode}.png",
        title=f"Random Forest Baseline Confusion Matrix ({mode.title()})",
    )
    plt.close(fig_cm_rf)

    fig_comp = plot_model_comparison(
        comp_df,
        save_path=plots_dir / f"rf_vs_lstm_comparison_{mode}.png",
        title=f"RF Baseline vs Hybrid RF-LSTM ({mode.title()})",
    )
    plt.close(fig_comp)

    fig_pc = plot_per_class_metrics(
        lstm_metrics,
        save_path=plots_dir / f"per_class_performance_{mode}.png",
        title=f"Per-Class Performance ({mode.title()})",
    )
    plt.close(fig_pc)

    fig_roc = plot_roc_curves(
        y_test,
        y_prob_lstm,
        class_names,
        save_path=plots_dir / f"roc_curves_{mode}.png",
        title=f"Hybrid RF-LSTM ROC Curves ({mode.title()})",
    )
    plt.close(fig_roc)


def train_initial(
    train_path,
    test_path,
    model_dir=MODEL_DIR,
    top_k=TOP_K_FEATURES,
    sequence_length=SEQUENCE_LENGTH,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lstm_units=LSTM_UNITS,
    dense_units=LSTM_DENSE_UNITS,
    dropout=DROPOUT,
    learning_rate=LEARNING_RATE,
    mode="binary",
    random_state=RANDOM_STATE,
    run_ablation=False,
    evaluation_dir=EVALUATION_DIR,
    plots_dir=PLOTS_DIR,
    processed_dir=PROCESSED_DATA_DIR,
):
    """
    Train the full Hybrid RF + LSTM intrusion detection pipeline on KDDTrain+ and
    evaluate strictly against untouched KDDTest+.
    """
    if mode not in ("binary", "multiclass"):
        raise ValueError(f"Unsupported mode: {mode}. Expected 'binary' or 'multiclass'.")

    class_names = get_class_names(mode)
    num_classes = len(class_names)

    train_df = load_nsl_kdd(train_path, require_label=True)
    test_df = load_nsl_kdd(test_path, require_label=True)

    y_all = encode_targets(train_df["label"], mode=mode).to_numpy()
    y_test = encode_targets(test_df["label"], mode=mode).to_numpy()

    fit_idx, val_idx = _safe_stratified_split_indices(y_all, VALIDATION_SIZE, random_state)
    fit_df = train_df.iloc[fit_idx].reset_index(drop=True)
    val_df = train_df.iloc[val_idx].reset_index(drop=True)
    y_fit = y_all[fit_idx]
    y_val = y_all[val_idx]

    preprocessor = build_preprocessor()
    X_fit = fit_transform_train(preprocessor, fit_df)
    X_val = transform_frame(preprocessor, val_df)
    X_test = transform_frame(preprocessor, test_df)
    feature_names = get_processed_feature_names(preprocessor)

    t_rf0 = time.perf_counter()
    rf_all = train_random_forest(X_fit, y_fit, random_state=random_state)
    rf_train_time = time.perf_counter() - t_rf0

    t_rf_pred0 = time.perf_counter()
    rf_test_pred = rf_all.predict(X_test)
    rf_test_prob = rf_all.predict_proba(X_test)
    rf_pred_time = time.perf_counter() - t_rf_pred0

    rf_metrics = calculate_metrics(
        y_test,
        rf_test_pred,
        y_prob=rf_test_prob,
        class_names=class_names,
        training_seconds=rf_train_time,
        prediction_seconds=rf_pred_time,
    )

    importance_series, selected_features = rank_and_select_features(
        rf_all, feature_names, top_k=top_k
    )
    importance_table = build_feature_importance_table(rf_all, feature_names, top_k=top_k)

    X_fit_sel = select_columns(X_fit, feature_names, selected_features)
    X_val_sel = select_columns(X_val, feature_names, selected_features)
    X_test_sel = select_columns(X_test, feature_names, selected_features)

    t_rfk0 = time.perf_counter()
    rf_topk = train_random_forest(X_fit_sel, y_fit, random_state=random_state)
    rfk_train_time = time.perf_counter() - t_rfk0

    t_rfk_pred0 = time.perf_counter()
    rfk_test_pred = rf_topk.predict(X_test_sel)
    rfk_test_prob = rf_topk.predict_proba(X_test_sel)
    rfk_pred_time = time.perf_counter() - t_rfk_pred0

    rf_topk_metrics = calculate_metrics(
        y_test,
        rfk_test_pred,
        y_prob=rfk_test_prob,
        class_names=class_names,
        training_seconds=rfk_train_time,
        prediction_seconds=rfk_pred_time,
    )

    ablation_df = None
    if run_ablation:
        ablation_df = evaluate_topk_configurations(
            X_fit, y_fit, X_val, y_val, feature_names, rf_full_model=rf_all, random_state=random_state
        )
        Path(evaluation_dir).mkdir(parents=True, exist_ok=True)
        ablation_df.to_csv(Path(evaluation_dir) / f"topk_ablation_{mode}.csv", index=False)

    model_dir = Path(model_dir)
    ckpt_path = model_dir / "lstm" / f"lstm_best_checkpoint_{mode}.keras"

    t_lstm0 = time.perf_counter()
    lstm_model, history = train_lstm(
        X_fit_sel,
        y_fit,
        X_validation=X_val_sel,
        y_validation=y_val,
        sequence_length=sequence_length,
        num_classes=num_classes,
        lstm_units=lstm_units,
        dense_units=dense_units,
        dropout=dropout,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        checkpoint_path=ckpt_path,
        pad_initial=True,
        random_state=random_state,
    )
    lstm_train_time = time.perf_counter() - t_lstm0
    total_train_time = rf_train_time + lstm_train_time

    t_pred0 = time.perf_counter()
    y_pred_lstm, y_prob_lstm = predict_lstm(
        lstm_model,
        X_test_sel,
        sequence_length=sequence_length,
        batch_size=batch_size,
        pad_initial=True,
    )
    lstm_pred_time = time.perf_counter() - t_pred0

    lstm_metrics = calculate_metrics(
        y_test,
        y_pred_lstm,
        y_prob=y_prob_lstm,
        class_names=class_names,
        training_seconds=total_train_time,
        prediction_seconds=lstm_pred_time,
    )
    lstm_metrics["rf_training_seconds"] = float(rf_train_time)
    lstm_metrics["lstm_training_seconds"] = float(lstm_train_time)
    lstm_metrics["evaluated_on"] = "KDDTest+"

    history_dict = {
        key: [float(v) for v in vals]
        for key, vals in history.history.items()
    }

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    training_info = {
        "mode": mode,
        "class_names": class_names,
        "num_classes": num_classes,
        "sequence_length": int(sequence_length),
        "top_k": int(len(selected_features)),
        "total_processed_features": int(len(feature_names)),
        "epochs_requested": int(epochs),
        "epochs_trained": int(len(history_dict.get("loss", []))),
        "batch_size": int(batch_size),
        "lstm_units": int(lstm_units),
        "dense_units": int(dense_units),
        "dropout": float(dropout),
        "learning_rate": float(learning_rate),
        "training_seconds": float(total_train_time),
        "rf_training_seconds": float(rf_train_time),
        "lstm_training_seconds": float(lstm_train_time),
        "prediction_seconds": float(lstm_pred_time),
        "timestamp": timestamp,
        "model_version": "initial",
        "window_alignment_note": (
            "Causal left-edge padding is applied to the first (sequence_length - 1) rows "
            "so every record receives a 1-to-1 aligned prediction. Windows follow file row "
            "order as an experimental approximation, not proven chronological timestamps."
        ),
    }
    if mode == "binary":
        training_info["binary_classes"] = {"0": "Normal", "1": "Attack"}
    else:
        training_info["multiclass_classes"] = {str(i): c for i, c in enumerate(class_names)}

    dataset_stats = {
        "timestamp": timestamp,
        "mode": mode,
        "raw_train": dataset_quality_report(train_df),
        "raw_test": dataset_quality_report(test_df),
        "split_shapes": {
            "train_fit_raw": list(fit_df.shape),
            "validation_raw": list(val_df.shape),
            "test_raw": list(test_df.shape),
            "train_fit_preprocessed": list(X_fit.shape),
            "validation_preprocessed": list(X_val.shape),
            "test_preprocessed": list(X_test.shape),
            "train_fit_selected": list(X_fit_sel.shape),
            "validation_selected": list(X_val_sel.shape),
            "test_selected": list(X_test_sel.shape),
        },
        "preprocessing_summary": preprocessing_summary(preprocessor),
    }

    _save_bundle_to_disk(
        model_dir=model_dir,
        mode=mode,
        preprocessor=preprocessor,
        rf_model=rf_all,
        feature_names=feature_names,
        selected_features=selected_features,
        importance_table=importance_table,
        lstm_model=lstm_model,
        metrics=lstm_metrics,
        training_info=training_info,
        rf_baseline_metrics=rf_metrics,
        history_dict=history_dict,
    )

    generate_evaluation_outputs(
        mode=mode,
        rf_metrics=rf_metrics,
        rf_topk_metrics=rf_topk_metrics,
        lstm_metrics=lstm_metrics,
        importance_table=importance_table,
        history_dict=history_dict,
        y_test=y_test,
        y_prob_lstm=y_prob_lstm,
        dataset_stats=dataset_stats,
        evaluation_dir=evaluation_dir,
        plots_dir=plots_dir,
        processed_dir=processed_dir,
    )

    return {
        "mode": mode,
        "metrics": lstm_metrics,
        "rf_metrics": rf_metrics,
        "rf_topk_metrics": rf_topk_metrics,
        "importance": importance_series,
        "importance_table": importance_table,
        "selected_features": selected_features,
        "feature_names": feature_names,
        "training_seconds": total_train_time,
        "prediction_seconds": lstm_pred_time,
        "history": history_dict,
        "info": training_info,
        "dataset_stats": dataset_stats,
        "ablation": ablation_df,
        "train_df": train_df,
        "test_df": test_df,
    }


def load_saved_model(model_dir=MODEL_DIR, mode=None):
    """
    Load saved preprocessing, Random Forest, and LSTM artifacts.
    """
    import tensorflow as tf

    model_dir = Path(model_dir)
    if mode is not None:
        prep_path = model_dir / "preprocessing" / f"preprocessor_{mode}.joblib"
        names_path = model_dir / "preprocessing" / f"processed_feature_names_{mode}.joblib"
        rf_path = model_dir / "random_forest" / f"random_forest_{mode}.joblib"
        sel_path = model_dir / "random_forest" / f"selected_features_{mode}.joblib"
        imp_path = model_dir / "random_forest" / f"feature_importance_{mode}.csv"
        lstm_path = model_dir / "lstm" / f"lstm_model_{mode}.keras"
        info_path = model_dir / f"training_info_{mode}.json"
        metrics_path = model_dir / f"metrics_{mode}.json"
    else:
        prep_path = model_dir / "preprocessor.joblib"
        names_path = model_dir / "processed_feature_names.joblib"
        rf_path = model_dir / "random_forest.joblib"
        sel_path = model_dir / "selected_features.joblib"
        imp_path = model_dir / "feature_importance.csv"
        lstm_path = model_dir / "lstm_model.keras"
        info_path = model_dir / "training_info.json"
        metrics_path = model_dir / "metrics.json"

    if not lstm_path.exists():
        raise FileNotFoundError(f"Saved LSTM model not found at {lstm_path}")

    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if "mode" not in info:
        info["mode"] = mode or "binary"
    if "class_names" not in info:
        info["class_names"] = get_class_names(info["mode"])

    importance_df = pd.read_csv(imp_path) if imp_path.exists() else None
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None

    return {
        "preprocessor": joblib.load(prep_path),
        "rf_model": joblib.load(rf_path),
        "feature_names": joblib.load(names_path),
        "selected_features": joblib.load(sel_path),
        "lstm_model": tf.keras.models.load_model(lstm_path),
        "info": info,
        "metrics": metrics,
        "importance_table": importance_df,
    }


def list_available_modes(model_dir=MODEL_DIR):
    model_dir = Path(model_dir)
    modes = []
    for m in ("binary", "multiclass"):
        if (model_dir / "lstm" / f"lstm_model_{m}.keras").exists():
            modes.append(m)
    return modes


def set_active_mode(model_dir=MODEL_DIR, mode="binary"):
    """Switch active root model pointers between saved binary and multiclass models."""
    model_dir = Path(model_dir)
    src_map = {
        model_dir / "preprocessing" / f"preprocessor_{mode}.joblib": model_dir / "preprocessor.joblib",
        model_dir / "preprocessing" / f"processed_feature_names_{mode}.joblib": model_dir / "processed_feature_names.joblib",
        model_dir / "random_forest" / f"random_forest_{mode}.joblib": model_dir / "random_forest.joblib",
        model_dir / "random_forest" / f"selected_features_{mode}.joblib": model_dir / "selected_features.joblib",
        model_dir / "random_forest" / f"feature_importance_{mode}.csv": model_dir / "feature_importance.csv",
        model_dir / "lstm" / f"lstm_model_{mode}.keras": model_dir / "lstm_model.keras",
        model_dir / f"metrics_{mode}.json": model_dir / "metrics.json",
        model_dir / f"training_info_{mode}.json": model_dir / "training_info.json",
    }
    for src, dst in src_map.items():
        if not src.exists():
            raise FileNotFoundError(f"Cannot activate mode '{mode}': missing {src}")
        shutil.copy2(src, dst)

    info = json.loads((model_dir / "training_info.json").read_text())
    with open(model_dir / "active_model.json", "w") as f:
        json.dump({
            "active_mode": mode,
            "class_names": info.get("class_names"),
            "timestamp": info.get("timestamp"),
            "model_version": info.get("model_version", "initial"),
            "top_k": info.get("top_k"),
            "sequence_length": info.get("sequence_length"),
        }, f, indent=2)
    return info