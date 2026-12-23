import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from config import (
    RANDOM_STATE,
    RF_N_ESTIMATORS,
    RF_MAX_DEPTH,
    RF_MIN_SAMPLES_SPLIT,
    RF_MIN_SAMPLES_LEAF,
    RF_CLASS_WEIGHT,
    TOP_K_FEATURES,
    TOP_K_CANDIDATES,
)


def train_random_forest(
    X_train,
    y_train,
    random_state=RANDOM_STATE,
    n_estimators=RF_N_ESTIMATORS,
    max_depth=RF_MAX_DEPTH,
    min_samples_split=RF_MIN_SAMPLES_SPLIT,
    min_samples_leaf=RF_MIN_SAMPLES_LEAF,
    class_weight=RF_CLASS_WEIGHT,
):
    """Train Random Forest on preprocessed training features only."""
    model = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        min_samples_split=int(min_samples_split),
        min_samples_leaf=int(min_samples_leaf),
        class_weight=class_weight,
        random_state=int(random_state),
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def build_feature_importance_table(model, feature_names, top_k=TOP_K_FEATURES):
    """Build ranked feature importance table with Selected/Rejected markers."""
    if len(model.feature_importances_) != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: model has {len(model.feature_importances_)}, "
            f"feature_names has {len(feature_names)}."
        )

    effective_k = max(1, min(int(top_k), len(feature_names)))
    df = pd.DataFrame({
        "feature": list(feature_names),
        "importance": np.asarray(model.feature_importances_, dtype=np.float64),
    }).sort_values(["importance", "feature"], ascending=[False, True]).reset_index(drop=True)

    df["rank"] = np.arange(1, len(df) + 1)
    df["cumulative_importance"] = df["importance"].cumsum()
    df["selected"] = df["rank"] <= effective_k
    df["status"] = np.where(df["selected"], "Selected", "Rejected")
    return df[["rank", "feature", "importance", "cumulative_importance", "selected", "status"]]


def rank_and_select_features(model, feature_names, top_k=TOP_K_FEATURES):
    """
    Rank features by Random Forest MDI importance and select Top-K features.

    Returns:
        importance_series (pd.Series indexed by feature name, sorted descending),
        selected_names (list[str] in exact importance order)
    """
    table = build_feature_importance_table(model, feature_names, top_k=top_k)
    importance = pd.Series(
        table["importance"].to_numpy(),
        index=table["feature"].tolist(),
        name="importance",
    )
    selected = table.loc[table["selected"], "feature"].tolist()
    return importance, selected


def train_feature_selector(
    X,
    y,
    feature_names,
    top_k=TOP_K_FEATURES,
    random_state=RANDOM_STATE,
    n_estimators=RF_N_ESTIMATORS,
):
    """Convenience wrapper returning (rf_model, selected_features, importance_table)."""
    rf = train_random_forest(
        X,
        y,
        random_state=random_state,
        n_estimators=n_estimators,
    )
    table = build_feature_importance_table(rf, feature_names, top_k=top_k)
    selected = table.loc[table["selected"], "feature"].tolist()
    return rf, selected, table


def select_columns(X, all_feature_names, selected_names):
    """Extract selected feature columns in deterministic training order."""
    if not selected_names:
        raise ValueError("selected_names cannot be empty.")

    name_to_idx = {name: idx for idx, name in enumerate(all_feature_names)}
    missing = [name for name in selected_names if name not in name_to_idx]
    if missing:
        raise ValueError(f"Selected features missing from preprocessed matrix: {missing}")

    positions = [name_to_idx[name] for name in selected_names]
    return np.asarray(X, dtype=np.float32)[:, positions]


def evaluate_topk_configurations(
    X_train,
    y_train,
    X_val,
    y_val,
    feature_names,
    rf_full_model=None,
    candidate_ks=None,
    random_state=RANDOM_STATE,
):
    """
    Evaluate Top-K feature subsets using validation data only (zero test leakage).
    """
    if rf_full_model is None:
        rf_full_model = train_random_forest(X_train, y_train, random_state=random_state)

    importance_series, _ = rank_and_select_features(
        rf_full_model, feature_names, top_k=len(feature_names)
    )
    ranked_features = importance_series.index.tolist()
    total_features = len(ranked_features)

    if candidate_ks is None:
        candidate_ks = sorted({min(int(k), total_features) for k in TOP_K_CANDIDATES if int(k) >= 1})
        if total_features not in candidate_ks:
            candidate_ks.append(total_features)
    else:
        candidate_ks = sorted({max(1, min(int(k), total_features)) for k in candidate_ks})

    rows = []
    for k in candidate_ks:
        subset = ranked_features[:k]
        X_tr_sub = select_columns(X_train, feature_names, subset)
        X_va_sub = select_columns(X_val, feature_names, subset)

        clf = train_random_forest(
            X_tr_sub,
            y_train,
            random_state=random_state,
            n_estimators=100,
        )
        y_pred = clf.predict(X_va_sub)

        rows.append({
            "top_k": int(k),
            "feature_reduction_pct": float((1.0 - (k / total_features)) * 100.0),
            "cumulative_importance": float(importance_series.iloc[:k].sum()),
            "val_accuracy": float(accuracy_score(y_val, y_pred)),
            "val_macro_f1": float(f1_score(y_val, y_pred, average="macro", zero_division=0)),
            "val_weighted_f1": float(f1_score(y_val, y_pred, average="weighted", zero_division=0)),
        })

    return pd.DataFrame(rows)


def plot_feature_importance(
    importance_table,
    top_n=25,
    save_path=None,
    title="Random Forest Feature Importance (Top-K Selection)",
):
    """Create a horizontal bar chart distinguishing Selected vs Rejected features."""
    if isinstance(importance_table, pd.Series):
        df = pd.DataFrame({
            "feature": importance_table.index.tolist(),
            "importance": importance_table.values,
            "selected": [i < TOP_K_FEATURES for i in range(len(importance_table))],
        })
    else:
        df = importance_table.copy()
        if "selected" not in df.columns:
            df["selected"] = [i < TOP_K_FEATURES for i in range(len(df))]

    if df.empty:
        raise ValueError("Feature importance table is empty.")

    top_n = max(1, min(int(top_n), len(df)))
    df = df.sort_values(["importance", "feature"], ascending=[False, True]).head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, max(5, 0.32 * len(df))), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")

    colors = ["#22d3ee" if bool(sel) else "#475569" for sel in df["selected"]]
    ax.barh(df["feature"], df["importance"], color=colors, edgecolor="#1e293b")

    ax.set_title(title, color="#f8fafc", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Gini Importance (Mean Decrease in Impurity)", color="#cbd5e1", fontsize=10)
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#64748b")

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#22d3ee", label="Selected (Top-K)"),
        Patch(facecolor="#475569", label="Rejected"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())

    return fig