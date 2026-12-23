import time
import numpy as np
import pandas as pd

from .data_loader import BINARY_CLASSES, MULTICLASS_CLASSES
from .lstm_model import predict_lstm
from .preprocessing import transform_frame
from .feature_selection import select_columns


def predict_frame(
    frame,
    preprocessor,
    all_feature_names,
    selected_features,
    lstm_model,
    sequence_length=5,
    mode="binary",
    class_names=None,
    threshold=None,
):
    """
    Predict normal/attack (and attack category in multiclass mode) for an NSL-KDD batch.
    """
    if frame.empty:
        raise ValueError("Cannot classify an empty dataset.")

    if mode not in ("binary", "multiclass"):
        raise ValueError(f"Unsupported classification mode: {mode}. Expected 'binary' or 'multiclass'.")

    sequence_length = int(sequence_length)
    if sequence_length < 1:
        raise ValueError("Sequence length must be at least 1.")

    if threshold is not None:
        threshold_val = float(threshold)
        if not np.isfinite(threshold_val) or not (0.0 <= threshold_val <= 1.0):
            raise ValueError("Threshold must be a finite value between 0.0 and 1.0.")
    else:
        threshold_val = None

    if class_names is None:
        class_names = list(BINARY_CLASSES) if mode == "binary" else list(MULTICLASS_CLASSES)
    else:
        class_names = list(class_names)

    t0 = time.perf_counter()

    X = transform_frame(preprocessor, frame)
    Xs = select_columns(X, all_feature_names, selected_features)

    predicted_ids, probabilities = predict_lstm(
        lstm_model,
        Xs,
        sequence_length=sequence_length,
        pad_initial=True,
    )

    elapsed = time.perf_counter() - t0

    expected_count = len(frame)
    if len(predicted_ids) != expected_count:
        raise ValueError(
            f"Prediction count mismatch: expected {expected_count}, got {len(predicted_ids)}."
        )

    if probabilities.shape != (expected_count, len(class_names)):
        raise ValueError(
            f"Unexpected LSTM probability output shape: expected {(expected_count, len(class_names))}, "
            f"got {probabilities.shape}."
        )

    if mode == "binary" and threshold_val is not None:
        predicted_ids = (probabilities[:, 1] >= threshold_val).astype(np.int32)

    result = frame.copy().reset_index(drop=True)
    result.insert(0, "record_index", np.arange(1, expected_count + 1))

    result["predicted_class"] = [class_names[int(idx)] for idx in predicted_ids]

    if mode == "binary":
        result["predicted_binary"] = result["predicted_class"]
        result["attack_probability"] = probabilities[:, 1].astype(np.float32)
    else:
        result["predicted_binary"] = [
            "Normal" if int(idx) == 0 else "Attack" for idx in predicted_ids
        ]
        result["attack_probability"] = np.clip(1.0 - probabilities[:, 0], 0.0, 1.0).astype(np.float32)
        for col_idx, cname in enumerate(class_names):
            result[f"prob_{cname}"] = probabilities[:, col_idx].astype(np.float32)

    result["confidence"] = np.max(probabilities, axis=1).astype(np.float32)
    result["sequence_window_mode"] = [
        "left_padded_boundary" if i < (sequence_length - 1) else "full_row_window"
        for i in range(expected_count)
    ]
    result.attrs["prediction_seconds"] = float(elapsed)

    return result


def summarize_predictions(results):
    """Compute detection summary metrics from a prediction DataFrame."""
    total = int(len(results))
    if total == 0:
        return {
            "total_records": 0,
            "normal_records": 0,
            "attack_records": 0,
            "attack_percentage": 0.0,
            "mean_confidence": 0.0,
            "category_distribution": {},
            "prediction_seconds": 0.0,
        }

    binary_col = "predicted_binary" if "predicted_binary" in results.columns else "predicted_class"
    normal_count = int((results[binary_col] == "Normal").sum())
    attack_count = int((results[binary_col] != "Normal").sum())

    return {
        "total_records": total,
        "normal_records": normal_count,
        "attack_records": attack_count,
        "attack_percentage": float((attack_count / total) * 100.0),
        "mean_confidence": float(results["confidence"].mean()) if "confidence" in results.columns else 0.0,
        "category_distribution": (
            {str(k): int(v) for k, v in results["predicted_class"].value_counts().to_dict().items()}
            if "predicted_class" in results.columns
            else {}
        ),
        "prediction_seconds": float(results.attrs.get("prediction_seconds", 0.0)),
    }