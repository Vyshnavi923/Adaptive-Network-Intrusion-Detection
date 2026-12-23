from pathlib import Path
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from config import (
    RANDOM_STATE,
    SEQUENCE_LENGTH,
    LSTM_UNITS,
    LSTM_DENSE_UNITS,
    DROPOUT,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    EARLY_STOPPING_PATIENCE,
    REDUCE_LR_PATIENCE,
    CLASS_WEIGHT_SMOOTH_POWER,
    CLASS_WEIGHT_MAX,
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_random_seeds(seed=RANDOM_STATE):
    np.random.seed(int(seed))
    tf.keras.utils.set_random_seed(int(seed))


# ============================================================
# CREATE ROW-ORDER WINDOWS
# ============================================================

def make_windows(
    X,
    y=None,
    sequence_length=SEQUENCE_LENGTH,
    pad_initial=True,
):
    """
    Create consecutive row-order windows of shape (num_windows, sequence_length, n_features).

    When pad_initial=True (default):
        Produces exactly len(X) windows, one per input row, using causal left-edge
        replication of X[0] for boundary rows 0 .. sequence_length - 2.
    When pad_initial=False:
        Produces len(X) - sequence_length + 1 unpadded windows aligned to y[sequence_length - 1:].
    """
    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 2:
        raise ValueError("X must be a 2D matrix.")

    sequence_length = int(sequence_length)
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")

    if len(X) == 0:
        raise ValueError("Cannot build sequence windows from an empty array.")

    if not np.isfinite(X).all():
        raise ValueError("Non-finite values found in sequence features.")

    if pad_initial:
        if sequence_length == 1:
            X_windows = X[:, np.newaxis, :].copy()
        else:
            pad_block = np.repeat(X[0:1], sequence_length - 1, axis=0)
            X_padded = np.vstack([pad_block, X])
            windows = np.lib.stride_tricks.sliding_window_view(
                X_padded,
                window_shape=sequence_length,
                axis=0,
            )
            X_windows = np.transpose(windows, (0, 2, 1)).copy()
        expected_len = len(X)
    else:
        if len(X) < sequence_length:
            raise ValueError(
                f"At least {sequence_length} records are required for unpadded windows; "
                f"received {len(X)}."
            )
        windows = np.lib.stride_tricks.sliding_window_view(
            X,
            window_shape=sequence_length,
            axis=0,
        )
        X_windows = np.transpose(windows, (0, 2, 1)).copy()
        expected_len = len(X) - sequence_length + 1

    if y is None:
        return X_windows, None

    y = np.asarray(y, dtype=np.int32)
    if y.ndim != 1:
        raise ValueError("y must be a one-dimensional array.")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of records.")

    y_windows = y.copy() if pad_initial else y[sequence_length - 1:].copy()

    if len(X_windows) != expected_len or len(X_windows) != len(y_windows):
        raise RuntimeError("Window and target counts do not match.")

    return X_windows, y_windows


# ============================================================
# BUILD LSTM MODEL
# ============================================================

def build_lstm(
    input_shape,
    num_classes=2,
    lstm_units=LSTM_UNITS,
    dense_units=LSTM_DENSE_UNITS,
    dropout=DROPOUT,
    learning_rate=LEARNING_RATE,
):
    if len(input_shape) != 2:
        raise ValueError("input_shape must be (sequence_length, feature_count).")

    if input_shape[0] < 1 or input_shape[1] < 1:
        raise ValueError("Invalid LSTM input shape.")

    num_classes = int(num_classes)
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.LSTM(int(lstm_units), return_sequences=False),
        tf.keras.layers.Dropout(float(dropout)),
        tf.keras.layers.Dense(int(dense_units), activation="relu"),
        tf.keras.layers.Dropout(float(dropout)),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(learning_rate), clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ============================================================
# SMOOTHED & BOUNDED CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    y,
    num_classes=None,
    smooth_power=CLASS_WEIGHT_SMOOTH_POWER,
    max_weight=CLASS_WEIGHT_MAX,
):
    """
    Compute smoothed balanced class weights to boost minority classes (R2L/U2R)
    without destabilizing LSTM gradients or inflating False Alarm Rate.
    """
    y = np.asarray(y, dtype=np.int32)
    present_classes = np.unique(y)

    if len(present_classes) < 2:
        raise ValueError("At least two distinct classes must be present in LSTM training labels.")

    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=y,
    )

    weights = np.power(raw_weights, float(smooth_power))
    if max_weight is not None:
        weights = np.clip(weights, 0.25, float(max_weight))

    weight_map = {
        int(class_id): float(weight)
        for class_id, weight in zip(present_classes, weights)
    }

    if num_classes is not None:
        for class_id in range(int(num_classes)):
            weight_map.setdefault(class_id, 1.0)

    return weight_map


# ============================================================
# TRAIN LSTM
# ============================================================

def train_lstm(
    X_train,
    y_train,
    X_validation=None,
    y_validation=None,
    sequence_length=SEQUENCE_LENGTH,
    num_classes=None,
    lstm_units=LSTM_UNITS,
    dense_units=LSTM_DENSE_UNITS,
    dropout=DROPOUT,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    checkpoint_path=None,
    pad_initial=True,
    random_state=RANDOM_STATE,
    validation_fraction=0.15,
):
    """
    Train LSTM classifier using independently prepared training and validation sequences.
    """
    set_random_seeds(random_state)

    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int32)

    if X_validation is None or y_validation is None:
        if len(X_train) < 4:
            raise ValueError("At least 4 training records are required to split validation data.")
        indices = np.arange(len(X_train))
        try:
            tr_idx, va_idx = train_test_split(
                indices,
                test_size=validation_fraction,
                random_state=int(random_state),
                stratify=y_train,
            )
        except ValueError:
            tr_idx, va_idx = train_test_split(
                indices,
                test_size=validation_fraction,
                random_state=int(random_state),
                shuffle=True,
            )
        tr_idx = np.sort(tr_idx)
        va_idx = np.sort(va_idx)
        X_validation, y_validation = X_train[va_idx], y_train[va_idx]
        X_train, y_train = X_train[tr_idx], y_train[tr_idx]
    else:
        X_validation = np.asarray(X_validation, dtype=np.float32)
        y_validation = np.asarray(y_validation, dtype=np.int32)

    inferred_classes = int(max(np.max(y_train), np.max(y_validation)) + 1)
    num_classes = int(num_classes) if num_classes is not None else max(2, inferred_classes)

    X_train_windows, y_train_windows = make_windows(
        X_train,
        y_train,
        sequence_length=sequence_length,
        pad_initial=pad_initial,
    )

    X_val_windows, y_val_windows = make_windows(
        X_validation,
        y_validation,
        sequence_length=sequence_length,
        pad_initial=pad_initial,
    )

    if len(np.unique(y_train_windows)) < 2:
        raise ValueError("Training windows must contain at least two classes.")
    if len(np.unique(y_val_windows)) < 2:
        raise ValueError("Validation windows must contain at least two classes.")

    class_weights = calculate_class_weights(y_train_windows, num_classes=num_classes)

    model = build_lstm(
        input_shape=(X_train_windows.shape[1], X_train_windows.shape[2]),
        num_classes=num_classes,
        lstm_units=lstm_units,
        dense_units=dense_units,
        dropout=dropout,
        learning_rate=learning_rate,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    if checkpoint_path is not None:
        ckpt = Path(checkpoint_path)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(ckpt),
                monitor="val_loss",
                save_best_only=True,
                verbose=0,
            )
        )

    history = model.fit(
        X_train_windows,
        y_train_windows,
        validation_data=(X_val_windows, y_val_windows),
        epochs=int(epochs),
        batch_size=int(batch_size),
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )

    return model, history


# ============================================================
# PREDICT CLASS PROBABILITIES
# ============================================================

def predict_lstm(
    model,
    X,
    sequence_length=SEQUENCE_LENGTH,
    batch_size=BATCH_SIZE,
    pad_initial=True,
):
    """
    Predict class IDs and probability distributions for X.
    """
    X_windows, _ = make_windows(
        X,
        y=None,
        sequence_length=sequence_length,
        pad_initial=pad_initial,
    )

    effective_batch = max(1, min(int(batch_size), len(X_windows)))
    probabilities = model.predict(
        X_windows,
        batch_size=effective_batch,
        verbose=0,
    )

    probabilities = np.asarray(probabilities, dtype=np.float32)

    out_shape = getattr(model, "output_shape", None)
    expected_classes = out_shape[-1] if isinstance(out_shape, tuple) and len(out_shape) >= 2 else None

    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("LSTM must return a 2D probability matrix with at least 2 classes.")

    if expected_classes is not None and probabilities.shape[1] != expected_classes:
        raise ValueError(
            f"LSTM output shape mismatch: expected {expected_classes} classes, "
            f"got {probabilities.shape[1]}."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities returned by LSTM.")

    predicted_classes = np.argmax(probabilities, axis=1).astype(np.int32)
    return predicted_classes, probabilities