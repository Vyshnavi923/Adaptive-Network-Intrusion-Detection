import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from .data_loader import FEATURES

CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

def build_preprocessor():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ], remainder="drop", verbose_feature_names_out=False)

def fit_transform_train(preprocessor, frame):
    return preprocessor.fit_transform(frame[FEATURES]).astype(np.float32)

def transform_frame(preprocessor, frame):
    return preprocessor.transform(frame[FEATURES]).astype(np.float32)

def get_processed_feature_names(preprocessor):
    return list(preprocessor.get_feature_names_out())
