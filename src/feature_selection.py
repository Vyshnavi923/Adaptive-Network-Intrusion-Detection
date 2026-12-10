import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

def train_random_forest(X_train, y_train, random_state=42, n_estimators=200):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced_subsample"
    )
    model.fit(X_train, y_train)
    return model

def rank_and_select_features(model, feature_names, top_k=20):
    importance = pd.Series(model.feature_importances_, index=feature_names)
    importance = importance.sort_values(ascending=False)
    selected = importance.head(min(top_k, len(importance))).index.tolist()
    return importance, selected

def select_columns(X, all_feature_names, selected_names):
    positions = [all_feature_names.index(name) for name in selected_names]
    return np.asarray(X)[:, positions]
