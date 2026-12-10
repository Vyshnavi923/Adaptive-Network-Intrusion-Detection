import pandas as pd
from .lstm_model import predict_lstm

def predict_frame(frame, preprocessor, all_feature_names, selected_features,
                  lstm_model, sequence_length=5):
    from .preprocessing import transform_frame
    from .feature_selection import select_columns

    X = transform_frame(preprocessor, frame)
    Xs = select_columns(X, all_feature_names, selected_features)
    predicted, probabilities = predict_lstm(lstm_model, Xs, sequence_length)
    result = frame.copy().reset_index(drop=True)
    result["predicted_class"] = ["Attack" if x == 1 else "Normal" for x in predicted]
    result["attack_probability"] = probabilities[:, 1]
    return result
