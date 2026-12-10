import numpy as np
from .data_loader import binary_labels
from .preprocessing import build_preprocessor, fit_transform_train, transform_frame, get_processed_feature_names
from .feature_selection import train_random_forest, rank_and_select_features, select_columns
from .lstm_model import train_lstm, make_windows
from .evaluation import calculate_metrics

def adaptive_retrain(new_labelled_df, reference_train_df, validation_df,
                     top_k=20, sequence_length=5, epochs=10,
                     random_state=42):
    """
    Offline controlled update. The new batch must have verified labels.
    validation_df must be separate from the data used to fit the updated model.
    """
    if "label" not in new_labelled_df.columns:
        raise ValueError("Adaptive update requires verified labels.")
    if "label" not in validation_df.columns:
        raise ValueError("Validation batch must have labels for evaluation.")

    combined = __import__("pandas").concat(
        [reference_train_df, new_labelled_df], ignore_index=True
    )
    y_train = binary_labels(combined["label"]).to_numpy()
    y_val = binary_labels(validation_df["label"]).to_numpy()

    preprocessor = build_preprocessor()
    X_train = fit_transform_train(preprocessor, combined)
    X_val = transform_frame(preprocessor, validation_df)
    names = get_processed_feature_names(preprocessor)

    rf = train_random_forest(X_train, y_train, random_state=random_state)
    importance, selected = rank_and_select_features(rf, names, top_k)
    X_train_sel = select_columns(X_train, names, selected)
    X_val_sel = select_columns(X_val, names, selected)

    lstm, history = train_lstm(
        X_train_sel, y_train, sequence_length=sequence_length, epochs=epochs
    )
    X_val_w, y_val_w = make_windows(X_val_sel, y_val, sequence_length)
    y_pred = lstm.predict(X_val_w, verbose=0).argmax(axis=1)
    metrics = calculate_metrics(y_val_w, y_pred)
    return {
        "preprocessor": preprocessor, "rf_model": rf,
        "feature_names": names, "selected_features": selected,
        "lstm_model": lstm, "importance": importance,
        "metrics": metrics, "history": history
    }
