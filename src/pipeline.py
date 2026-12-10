import json, time
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from .data_loader import load_nsl_kdd, binary_labels
from .preprocessing import build_preprocessor, fit_transform_train, transform_frame, get_processed_feature_names
from .feature_selection import train_random_forest, rank_and_select_features, select_columns
from .lstm_model import train_lstm, make_windows
from .evaluation import calculate_metrics
from .detection import predict_frame

def train_initial(train_path, test_path, model_dir, top_k=20,
                  sequence_length=5, epochs=10, random_state=42):
    start = time.perf_counter()
    train_df = load_nsl_kdd(train_path)
    test_df = load_nsl_kdd(test_path)
    y = binary_labels(train_df["label"]).to_numpy()
    y_test = binary_labels(test_df["label"]).to_numpy()

    # Hold out a validation portion from the training file; the official test
    # file remains separate and is never used to fit preprocessing or models.
    fit_df, val_df, y_fit, y_val = train_test_split(
        train_df, y, test_size=0.15, random_state=random_state, stratify=y
    )
    preprocessor = build_preprocessor()
    X_fit = fit_transform_train(preprocessor, fit_df)
    X_val = transform_frame(preprocessor, val_df)
    X_test = transform_frame(preprocessor, test_df)
    names = get_processed_feature_names(preprocessor)

    rf = train_random_forest(X_fit, y_fit, random_state=random_state)
    importance, selected = rank_and_select_features(rf, names, top_k)
    X_fit_sel = select_columns(X_fit, names, selected)
    X_val_sel = select_columns(X_val, names, selected)
    X_test_sel = select_columns(X_test, names, selected)

    lstm, history = train_lstm(
        X_fit_sel, y_fit, sequence_length=sequence_length, epochs=epochs
    )
    X_test_w, y_test_w = make_windows(X_test_sel, y_test, sequence_length)
    y_pred = lstm.predict(X_test_w, verbose=0).argmax(axis=1)
    metrics = calculate_metrics(y_test_w, y_pred)
    elapsed = time.perf_counter() - start

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, model_dir / "preprocessor.joblib")
    joblib.dump(rf, model_dir / "random_forest.joblib")
    joblib.dump(names, model_dir / "processed_feature_names.joblib")
    joblib.dump(selected, model_dir / "selected_features.joblib")
    lstm.save(model_dir / "lstm_model.keras")
    importance.to_csv(model_dir / "feature_importance.csv", header=["importance"])
    with open(model_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(model_dir / "training_info.json", "w") as f:
        json.dump({
            "sequence_length": sequence_length, "top_k": top_k,
            "training_seconds": elapsed, "binary_classes": {"0": "Normal", "1": "Attack"}
        }, f, indent=2)

    return {
        "metrics": metrics, "importance": importance,
        "selected_features": selected, "training_seconds": elapsed,
        "history": history, "train_df": train_df, "test_df": test_df
    }

def load_saved_model(model_dir):
    import tensorflow as tf
    model_dir = Path(model_dir)
    return {
        "preprocessor": joblib.load(model_dir / "preprocessor.joblib"),
        "rf_model": joblib.load(model_dir / "random_forest.joblib"),
        "feature_names": joblib.load(model_dir / "processed_feature_names.joblib"),
        "selected_features": joblib.load(model_dir / "selected_features.joblib"),
        "lstm_model": tf.keras.models.load_model(model_dir / "lstm_model.keras"),
        "info": json.loads((model_dir / "training_info.json").read_text())
    }
