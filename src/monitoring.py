import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from config import (
    KS_P_VALUE_THRESHOLD,
    DRIFT_FEATURE_RATIO_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD,
    MONITORING_DIR,
)
from .data_loader import CATEGORICAL_FEATURES, encode_targets, attack_category_labels
from .preprocessing import NUMERIC
from .detection import predict_frame, summarize_predictions
from .evaluation import calculate_metrics


def compare_numeric_distributions(reference_df, new_df, p_threshold=KS_P_VALUE_THRESHOLD):
    """
    Run two-sample Kolmogorov-Smirnov (KS) tests on numeric NSL-KDD input features.
    """
    rows = []
    for feature in NUMERIC:
        if feature not in reference_df.columns or feature not in new_df.columns:
            continue
        ref = pd.to_numeric(reference_df[feature], errors="coerce").dropna()
        new = pd.to_numeric(new_df[feature], errors="coerce").dropna()
        if len(ref) == 0 or len(new) == 0:
            continue

        stat, p_value = ks_2samp(ref, new, alternative="two-sided", method="auto")
        ref_mean = float(ref.mean())
        new_mean = float(new.mean())
        ref_std = float(ref.std(ddof=0))
        new_std = float(new.std(ddof=0))
        drifted = bool(p_value < float(p_threshold))

        rows.append({
            "feature": feature,
            "ks_statistic": float(stat),
            "p_value": float(p_value),
            "drift_status": "DRIFT" if drifted else "STABLE",
            "potential_drift": drifted,
            "ref_mean": ref_mean,
            "new_mean": new_mean,
            "mean_shift": float(new_mean - ref_mean),
            "ref_std": ref_std,
            "new_std": new_std,
        })

    report = pd.DataFrame(rows)
    if not report.empty:
        report = report.sort_values(
            ["potential_drift", "ks_statistic", "p_value"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

    any_drift = bool(report["potential_drift"].any()) if not report.empty else False
    return report, any_drift


def compare_categorical_distributions(reference_df, new_df):
    """Compare categorical feature distributions using Total Variation Distance (TVD)."""
    rows = []
    for col in CATEGORICAL_FEATURES:
        if col not in reference_df.columns or col not in new_df.columns:
            continue
        ref_dist = reference_df[col].astype(str).str.lower().value_counts(normalize=True)
        new_dist = new_df[col].astype(str).str.lower().value_counts(normalize=True)
        all_cats = sorted(set(ref_dist.index).union(set(new_dist.index)))
        tvd = 0.5 * sum(abs(float(ref_dist.get(c, 0.0)) - float(new_dist.get(c, 0.0))) for c in all_cats)
        unseen = sorted(set(new_dist.index) - set(ref_dist.index))
        rows.append({
            "feature": col,
            "total_variation_distance": float(tvd),
            "ref_unique": int(len(ref_dist)),
            "new_unique": int(len(new_dist)),
            "unseen_categories": ", ".join(unseen) if unseen else "None",
        })
    return pd.DataFrame(rows)


def monitor_traffic_batch(
    reference_df,
    new_df,
    bundle=None,
    baseline_metrics=None,
    p_threshold=KS_P_VALUE_THRESHOLD,
    drift_ratio_threshold=DRIFT_FEATURE_RATIO_THRESHOLD,
    low_confidence_threshold=LOW_CONFIDENCE_THRESHOLD,
    save_history=True,
    monitoring_dir=MONITORING_DIR,
    batch_name="observation_window",
):
    """
    Comprehensive traffic and performance monitoring over a controlled observation window.
    """
    if reference_df.empty or new_df.empty:
        raise ValueError("Reference and observation batches must both be non-empty.")

    ks_report, any_feature_drift = compare_numeric_distributions(
        reference_df, new_df, p_threshold=p_threshold
    )
    cat_report = compare_categorical_distributions(reference_df, new_df)

    monitored_count = int(len(ks_report))
    drifting_count = int(ks_report["potential_drift"].sum()) if not ks_report.empty else 0
    drift_percentage = (drifting_count / monitored_count * 100.0) if monitored_count > 0 else 0.0
    drift_ratio = (drifting_count / monitored_count) if monitored_count > 0 else 0.0

    if drift_ratio >= float(drift_ratio_threshold):
        overall_status = "Significant Feature Drift"
    elif drifting_count > 0:
        overall_status = "Moderate Feature Shift"
    else:
        overall_status = "Stable"

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "batch_name": str(batch_name),
        "reference_volume": int(len(reference_df)),
        "observation_volume": int(len(new_df)),
        "p_value_threshold": float(p_threshold),
        "drift_ratio_threshold": float(drift_ratio_threshold),
        "monitored_features_count": monitored_count,
        "drifting_features_count": drifting_count,
        "drift_percentage": float(drift_percentage),
        "any_feature_drift": bool(any_feature_drift),
        "significant_feature_drift": bool(drift_ratio >= float(drift_ratio_threshold)),
        "overall_status": overall_status,
        "top_drifting_features": (
            ks_report.loc[ks_report["potential_drift"], "feature"].head(10).tolist()
            if not ks_report.empty else []
        ),
    }

    predictions_df = None
    if bundle is not None:
        info = bundle["info"]
        mode = info.get("mode", "binary")
        class_names = info.get("class_names", ["Normal", "Attack"])
        predictions_df = predict_frame(
            new_df,
            bundle["preprocessor"],
            bundle["feature_names"],
            bundle["selected_features"],
            bundle["lstm_model"],
            sequence_length=info["sequence_length"],
            mode=mode,
            class_names=class_names,
        )
        pred_summary = summarize_predictions(predictions_df)
        confidences = predictions_df["confidence"].to_numpy()
        low_conf_rate = float((confidences < float(low_confidence_threshold)).mean() * 100.0)
        summary["prediction_summary"] = {
            **pred_summary,
            "low_confidence_threshold": float(low_confidence_threshold),
            "low_confidence_percentage": low_conf_rate,
            "min_confidence": float(confidences.min()),
            "median_confidence": float(np.median(confidences)),
        }

    performance_eval = None
    if "label" in new_df.columns:
        cats = attack_category_labels(new_df["label"], allow_unknown=True)
        summary["actual_class_distribution"] = {
            str(k): int(v) for k, v in cats.value_counts().to_dict().items()
        }
        if predictions_df is not None:
            mode = bundle["info"].get("mode", "binary")
            class_names = bundle["info"].get("class_names", ["Normal", "Attack"])
            try:
                y_true = encode_targets(new_df["label"], mode=mode).to_numpy()
                if mode == "binary":
                    y_pred = (predictions_df["predicted_binary"] == "Attack").astype(np.int32).to_numpy()
                    y_prob = predictions_df["attack_probability"].to_numpy()
                else:
                    name_to_id = {c: i for i, c in enumerate(class_names)}
                    y_pred = predictions_df["predicted_class"].map(name_to_id).astype(np.int32).to_numpy()
                    y_prob = np.column_stack([predictions_df[f"prob_{c}"].to_numpy() for c in class_names])

                performance_eval = calculate_metrics(
                    y_true, y_pred, y_prob=y_prob, class_names=class_names
                )
                summary["observed_accuracy"] = performance_eval["accuracy"]
                summary["observed_f1_score"] = performance_eval["f1_score"]
                summary["observed_macro_f1"] = performance_eval["macro_f1"]
                summary["observed_far"] = performance_eval["false_alarm_rate"]

                if baseline_metrics is not None and "f1_score" in baseline_metrics:
                    baseline_mode = baseline_metrics.get("mode", mode)
                    if baseline_mode == mode:
                        f1_delta = performance_eval["f1_score"] - float(baseline_metrics["f1_score"])
                        acc_delta = performance_eval["accuracy"] - float(baseline_metrics["accuracy"])
                        summary["f1_delta_vs_baseline"] = float(f1_delta)
                        summary["accuracy_delta_vs_baseline"] = float(acc_delta)
                        if "macro_f1" in baseline_metrics:
                            summary["macro_f1_delta_vs_baseline"] = float(
                                performance_eval["macro_f1"] - float(baseline_metrics["macro_f1"])
                            )
                        summary["performance_degradation_detected"] = bool(
                            f1_delta < -0.02 or acc_delta < -0.02
                        )
                    else:
                        summary["performance_degradation_detected"] = None
                        summary["baseline_comparison_note"] = (
                            f"Skipped baseline delta: baseline mode '{baseline_mode}' != evaluated mode '{mode}'."
                        )
                else:
                    summary["performance_degradation_detected"] = False
            except ValueError as exc:
                summary["performance_degradation_detected"] = None
                summary["performance_evaluation_note"] = str(exc)
    else:
        summary["performance_degradation_detected"] = None

    summary["scientific_interpretation"] = (
        "Feature distribution drift (covariate shift measured by KS tests) indicates input traffic "
        "statistics changed compared to the reference batch. It does not by itself prove concept drift "
        "or model accuracy loss unless verified labelled evaluation confirms performance degradation."
    )

    if save_history:
        monitoring_dir = Path(monitoring_dir)
        monitoring_dir.mkdir(parents=True, exist_ok=True)
        ks_report.to_csv(monitoring_dir / "latest_drift_report.csv", index=False)
        cat_report.to_csv(monitoring_dir / "latest_categorical_drift.csv", index=False)
        with open(monitoring_dir / "latest_monitoring_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        hist_path = monitoring_dir / "monitoring_history.json"
        history = load_monitoring_history(hist_path)
        history.append(summary)
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=2)

    return {
        "summary": summary,
        "numeric_report": ks_report,
        "categorical_report": cat_report,
        "predictions": predictions_df,
        "performance": performance_eval,
    }


def load_monitoring_history(history_path=None):
    path = Path(history_path) if history_path is not None else (MONITORING_DIR / "monitoring_history.json")
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, list) else []
    except Exception:
        return []