import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from .data_loader import (
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

NUMERIC = NUMERIC_FEATURES
CATEGORICAL = CATEGORICAL_FEATURES


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_feature_frame(frame):
    """Validate and extract only the 41 NSL-KDD input features (excludes label/difficulty)."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if frame.empty:
        raise ValueError("Cannot preprocess an empty dataset.")

    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    X = frame.loc[:, FEATURES].copy()

    for column in NUMERIC:
        X[column] = pd.to_numeric(X[column], errors="coerce")
        values = X[column].to_numpy(dtype=np.float64)
        if np.isinf(values).any():
            raise ValueError(f"Infinite values found in {column}.")

    for column in CATEGORICAL:
        series = X[column]
        is_missing = series.isna()
        cleaned = (
            series.fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )
        is_missing = is_missing | cleaned.isin(["", "nan", "none", "<na>"])
        cleaned = cleaned.astype(object)
        cleaned[is_missing] = np.nan
        X[column] = cleaned

    return X


# ============================================================
# BUILD PREPROCESSOR
# ============================================================

def build_preprocessor():
    """Create ColumnTransformer with median imputation + MinMaxScaler and OHE."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32,
            ),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC),
            ("categorical", categorical_pipeline, CATEGORICAL),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ============================================================
# FIT AND TRANSFORM TRAINING DATA
# ============================================================

def fit_transform_train(preprocessor, frame):
    X = validate_feature_frame(frame)
    transformed = np.asarray(preprocessor.fit_transform(X), dtype=np.float32)

    if not np.isfinite(transformed).all():
        raise ValueError("Non-finite values generated during preprocessing.")

    return transformed


# ============================================================
# TRANSFORM VALIDATION / TEST / NEW DATA
# ============================================================

def transform_frame(preprocessor, frame):
    check_is_fitted(preprocessor)
    X = validate_feature_frame(frame)
    transformed = np.asarray(preprocessor.transform(X), dtype=np.float32)

    if not np.isfinite(transformed).all():
        raise ValueError("Non-finite values generated during transformation.")

    return transformed


# ============================================================
# GET PROCESSED FEATURE NAMES
# ============================================================

def get_processed_feature_names(preprocessor):
    if not hasattr(preprocessor, "transformers_"):
        raise ValueError("Preprocessor has not been fitted.")
    check_is_fitted(preprocessor)
    return list(preprocessor.get_feature_names_out())


# ============================================================
# PREPROCESSING SUMMARY
# ============================================================

def preprocessing_summary(preprocessor):
    names = get_processed_feature_names(preprocessor)
    return {
        "original_features": len(FEATURES),
        "numeric_features": len(NUMERIC),
        "categorical_features": len(CATEGORICAL),
        "processed_features": len(names),
    }