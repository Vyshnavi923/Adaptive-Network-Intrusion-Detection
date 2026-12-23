import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

from .data_loader import BINARY_CLASSES, MULTICLASS_CLASSES


# ============================================================
# EVALUATION METRICS (BINARY & MULTICLASS)
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_prob=None,
    class_names=None,
    training_seconds=None,
    prediction_seconds=None,
    update_seconds=None,
):
    """
    Compute comprehensive intrusion-detection metrics for binary or multiclass tasks.
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Labels and predictions must be one-dimensional.")
    if len(y_true) == 0:
        raise ValueError("Evaluation data is empty.")
    if len(y_true) != len(y_pred):
        raise ValueError("Actual labels and predictions have different lengths.")

    if class_names is None:
        max_label = int(max(np.max(y_true), np.max(y_pred)))
        if max_label <= 1:
            class_names = list(BINARY_CLASSES)
        elif max_label < len(MULTICLASS_CLASSES):
            class_names = list(MULTICLASS_CLASSES)
        else:
            class_names = [f"Class_{i}" for i in range(max_label + 1)]
    else:
        class_names = list(class_names)

    n_classes = len(class_names)
    labels = list(range(n_classes))

    if not np.isin(y_true, labels).all():
        raise ValueError(f"Actual labels contain values outside {labels}.")
    if not np.isin(y_pred, labels).all():
        raise ValueError(f"Predictions contain values outside {labels}.")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)

    macro_precision = precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)

    weighted_precision = precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    weighted_recall = recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    y_true_bin = (y_true != 0).astype(np.int32)
    y_pred_bin = (y_pred != 0).astype(np.int32)
    cm_bin = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
    tn, fp, fn, tp = cm_bin.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    if n_classes == 2:
        precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    else:
        precision = weighted_precision
        recall = weighted_recall
        f1 = weighted_f1

    per_class = {}
    total_samples = int(cm.sum())
    for idx, cname in enumerate(class_names):
        c_tp = int(cm[idx, idx])
        c_fn = int(cm[idx, :].sum() - c_tp)
        c_fp = int(cm[:, idx].sum() - c_tp)
        c_tn = int(total_samples - c_tp - c_fn - c_fp)
        c_fpr = float(c_fp / (c_fp + c_tn)) if (c_fp + c_tn) > 0 else 0.0
        c_rep = report.get(cname, {})
        per_class[cname] = {
            "precision": float(c_rep.get("precision", 0.0)),
            "recall": float(c_rep.get("recall", 0.0)),
            "f1_score": float(c_rep.get("f1-score", 0.0)),
            "support": int(c_rep.get("support", 0)),
            "false_positive_rate": c_fpr,
        }

    result = {
        "mode": "binary" if n_classes == 2 else "multiclass",
        "class_names": class_names,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "specificity": float(specificity),
        "false_positive_rate": float(false_alarm_rate),
        "false_alarm_rate": float(false_alarm_rate),
        "false_negative_rate": float(false_negative_rate),
        "balanced_accuracy": float(balanced_accuracy),
        "confusion_matrix": cm.tolist(),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "per_class": per_class,
        "classification_report": report,
        "total_records": int(len(y_true)),
    }

    if training_seconds is not None:
        result["training_seconds"] = float(training_seconds)
    if prediction_seconds is not None:
        result["prediction_seconds"] = float(prediction_seconds)
    if update_seconds is not None:
        result["update_seconds"] = float(update_seconds)

    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=np.float64)

        if y_prob.ndim == 1 and n_classes == 2:
            prob_1d = y_prob
            y_prob_2d = np.column_stack([1.0 - prob_1d, prob_1d])
        elif y_prob.ndim == 2 and y_prob.shape[1] == n_classes:
            y_prob_2d = y_prob
        else:
            raise ValueError(
                f"Expected probabilities with shape ({len(y_true)}, {n_classes}), got {y_prob.shape}."
            )

        if len(y_prob_2d) != len(y_true):
            raise ValueError("Probability and label counts do not match.")

        if not np.isfinite(y_prob_2d).all() or (y_prob_2d < -1e-6).any() or (y_prob_2d > 1.0 + 1e-6).any():
            raise ValueError("Probabilities must be finite values between 0 and 1.")

        y_prob_2d = np.clip(y_prob_2d, 0.0, 1.0)

        if n_classes == 2:
            if len(np.unique(y_true)) == 2:
                result["roc_auc"] = float(roc_auc_score(y_true, y_prob_2d[:, 1]))
                result["pr_auc"] = float(average_precision_score(y_true, y_prob_2d[:, 1]))
            else:
                result["roc_auc"] = None
                result["pr_auc"] = None
        else:
            attack_prob = np.clip(1.0 - y_prob_2d[:, 0], 0.0, 1.0)
            result["binary_roc_auc"] = (
                float(roc_auc_score(y_true_bin, attack_prob))
                if len(np.unique(y_true_bin)) == 2
                else None
            )
            present = np.unique(y_true)
            if len(present) == n_classes:
                y_bin_mat = label_binarize(y_true, classes=labels)
                row_sums = y_prob_2d.sum(axis=1, keepdims=True)
                probs_norm = np.divide(y_prob_2d, np.where(row_sums > 0, row_sums, 1.0))
                result["roc_auc"] = float(
                    roc_auc_score(y_true, probs_norm, multi_class="ovr", average="macro", labels=labels)
                )
                result["pr_auc"] = float(
                    average_precision_score(y_bin_mat, probs_norm, average="macro")
                )
            else:
                result["roc_auc"] = None
                result["pr_auc"] = None

    return result


# ============================================================
# THRESHOLDING UTILITIES
# ============================================================

def apply_threshold(attack_probabilities, threshold=0.50):
    """Convert attack probabilities into binary predictions."""
    probabilities = np.asarray(attack_probabilities, dtype=np.float64)
    if probabilities.ndim != 1:
        raise ValueError("Expected a one-dimensional attack probability array.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities detected.")
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Probabilities must be between 0 and 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    return (probabilities >= threshold).astype(np.int32)


def find_best_threshold(y_true, attack_probabilities, minimum_recall=None):
    """Select an optimal binary decision threshold using validation data only."""
    y_true = np.asarray(y_true, dtype=np.int32)
    probabilities = np.asarray(attack_probabilities, dtype=np.float64)

    if len(y_true) != len(probabilities):
        raise ValueError("Validation labels and probabilities do not match.")
    if len(y_true) == 0:
        raise ValueError("Validation data is empty.")
    if len(np.unique(y_true)) != 2:
        raise ValueError("Threshold selection requires both classes.")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Invalid attack probabilities.")

    thresholds = np.arange(0.10, 0.901, 0.01)
    candidates = []
    for threshold in thresholds:
        predictions = apply_threshold(probabilities, float(threshold))
        precision = precision_score(y_true, predictions, zero_division=0)
        recall = recall_score(y_true, predictions, zero_division=0)
        f1 = f1_score(y_true, predictions, zero_division=0)
        cm = confusion_matrix(y_true, predictions, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        candidates.append({
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "false_alarm_rate": float(far),
        })

    if minimum_recall is not None:
        eligible = [item for item in candidates if item["recall"] >= minimum_recall]
        if not eligible:
            raise ValueError("No threshold meets the requested minimum recall.")
        candidates = eligible

    best = max(
        candidates,
        key=lambda item: (item["f1_score"], item["precision"], -item["false_alarm_rate"]),
    )
    return best, candidates


# ============================================================
# DARK SOC VISUALIZATION HELPERS
# ============================================================

def _style_dark_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor("#0f172a")
    if title:
        ax.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=10)
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(alpha=0.2, linestyle="--", color="#64748b")


def plot_confusion_matrix(cm, class_names, save_path=None, title="Confusion Matrix"):
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(
        figsize=(max(5.5, 1.3 * len(class_names)), max(4.5, 1.1 * len(class_names))),
        facecolor="#0f172a",
    )
    ax.set_facecolor("#0f172a")
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    if ax.collections and ax.collections[0].colorbar is not None:
        ax.collections[0].colorbar.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Class", color="#cbd5e1", fontsize=10)
    ax.set_ylabel("Actual Class", color="#cbd5e1", fontsize=10)
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_training_history(history_dict, save_path=None, title="LSTM Training & Validation Curves"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#0f172a")
    epochs = list(range(1, len(history_dict.get("loss", [])) + 1))

    axes[0].plot(epochs, history_dict.get("loss", []), marker="o", color="#22d3ee", linewidth=2, label="Train Loss")
    if "val_loss" in history_dict:
        axes[0].plot(epochs, history_dict["val_loss"], marker="s", color="#f59e0b", linewidth=2, label="Val Loss")
    _style_dark_ax(axes[0], "Loss Curve", "Epoch", "Sparse Categorical Crossentropy")
    axes[0].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")

    axes[1].plot(epochs, history_dict.get("accuracy", []), marker="o", color="#10b981", linewidth=2, label="Train Accuracy")
    if "val_accuracy" in history_dict:
        axes[1].plot(epochs, history_dict["val_accuracy"], marker="s", color="#a78bfa", linewidth=2, label="Val Accuracy")
    _style_dark_ax(axes[1], "Accuracy Curve", "Epoch", "Accuracy")
    axes[1].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")

    fig.suptitle(title, color="#f8fafc", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_model_comparison(comparison_df, save_path=None, title="Model Performance Comparison"):
    """Grouped bar chart comparing models across core metrics."""
    metrics_cols = [
        c for c in ["accuracy", "precision", "recall", "f1_score", "macro_f1", "weighted_f1"]
        if c in comparison_df.columns
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5), facecolor="#0f172a")
    if comparison_df.empty or not metrics_cols:
        _style_dark_ax(ax, title, "Evaluation Metric", "Score (%)")
        return fig

    melted = comparison_df.melt(id_vars=["model"], value_vars=metrics_cols, var_name="Metric", value_name="Score")
    melted["ScorePct"] = melted["Score"] * 100.0

    base_colors = ["#22d3ee", "#10b981", "#f59e0b", "#a78bfa", "#f43f5e", "#38bdf8"]
    n_models = max(1, int(comparison_df["model"].nunique()))
    palette = [base_colors[i % len(base_colors)] for i in range(n_models)]

    sns.barplot(data=melted, x="Metric", y="ScorePct", hue="model", palette=palette, ax=ax)
    _style_dark_ax(ax, title, "Evaluation Metric", "Score (%)")
    ax.set_ylim(0, 105)
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", title="Model", title_fontsize=9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, color="#e2e8f0", padding=2)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_per_class_metrics(metrics_dict, save_path=None, title="Per-Class Precision, Recall & F1-Score"):
    per_class = metrics_dict.get("per_class", {})
    rows = []
    for cname, vals in per_class.items():
        rows.append({"Class": cname, "Metric": "Precision", "Score": vals["precision"] * 100.0})
        rows.append({"Class": cname, "Metric": "Recall", "Score": vals["recall"] * 100.0})
        rows.append({"Class": cname, "Metric": "F1-Score", "Score": vals["f1_score"] * 100.0})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9.5, 4.8), facecolor="#0f172a")
    if df.empty:
        _style_dark_ax(ax, title, "Traffic Class", "Score (%)")
        return fig

    sns.barplot(data=df, x="Class", y="Score", hue="Metric", palette=["#22d3ee", "#10b981", "#f59e0b"], ax=ax)
    _style_dark_ax(ax, title, "Traffic Class", "Score (%)")
    ax.set_ylim(0, 108)
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, color="#e2e8f0", padding=2)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def plot_roc_curves(y_true, y_prob, class_names, save_path=None, title="ROC Curve Analysis"):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_classes = len(class_names)

    fig, ax = plt.subplots(figsize=(7.5, 5.5), facecolor="#0f172a")
    palette = ["#22d3ee", "#10b981", "#f59e0b", "#f43f5e", "#a78bfa"]

    if n_classes == 2:
        prob_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
        if len(np.unique(y_true)) == 2:
            fpr, tpr, _ = roc_curve(y_true, prob_pos)
            roc_val = auc(fpr, tpr)
            ax.plot(fpr, tpr, color="#22d3ee", linewidth=2.2, label=f"Attack vs Normal (AUC = {roc_val:.4f})")
    elif y_prob.ndim == 2 and y_prob.shape[1] == n_classes:
        y_bin = label_binarize(y_true, classes=list(range(n_classes)))
        for idx, cname in enumerate(class_names):
            if y_bin[:, idx].sum() > 0 and y_bin[:, idx].sum() < len(y_true):
                fpr, tpr, _ = roc_curve(y_bin[:, idx], y_prob[:, idx])
                roc_val = auc(fpr, tpr)
                ax.plot(fpr, tpr, color=palette[idx % len(palette)], linewidth=2, label=f"{cname} (AUC = {roc_val:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1.2, label="Random Baseline")
    _style_dark_ax(ax, title, "False Positive Rate", "True Positive Rate")
    ax.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig