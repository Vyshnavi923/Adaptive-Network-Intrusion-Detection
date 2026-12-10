import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from sklearn.utils.class_weight import compute_class_weight

def make_windows(X, y, sequence_length=5):
    """
    Fixed-length consecutive row windows; label is the final row's label.
    NSL-KDD does not prove chronological ordering, so these are experimental
    row windows, not genuine time-ordered network sessions.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)
    if len(X) < sequence_length:
        raise ValueError(f"Need at least {sequence_length} rows; got {len(X)}.")
    xs, ys = [], []
    for end in range(sequence_length - 1, len(X)):
        xs.append(X[end-sequence_length+1:end+1])
        ys.append(y[end])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)

def build_lstm(sequence_length, n_features, units=64, dropout=0.3):
    model = Sequential([
        Input(shape=(sequence_length, n_features)),
        LSTM(units),
        Dropout(dropout),
        Dense(32, activation="relu"),
        Dense(2, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def train_lstm(X, y, sequence_length=5, units=64, dropout=0.3,
               epochs=10, batch_size=128, validation_split=0.15):
    Xw, yw = make_windows(X, y, sequence_length)
    model = build_lstm(sequence_length, Xw.shape[2], units, dropout)
    classes = np.unique(yw)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=yw)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    history = model.fit(
        Xw, yw,
        validation_split=validation_split,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        class_weight=class_weight,
        verbose=1
    )
    return model, history

def predict_lstm(model, X, sequence_length=5):
    # Dummy labels are not used to predict; make_windows supplies only the windows.
    X = np.asarray(X, dtype=np.float32)
    if len(X) < sequence_length:
        raise ValueError(f"Need at least {sequence_length} rows for LSTM prediction.")
    windows = np.stack([
        X[i-sequence_length+1:i+1]
        for i in range(sequence_length-1, len(X))
    ])
    probabilities = model.predict(windows, verbose=0)
    return probabilities.argmax(axis=1), probabilities
