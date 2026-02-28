"""
analysis.py - Feature Importance & Visualization
Academic Performance Forecasting & Risk Analytics System
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_curve, auc
from sklearn.preprocessing import label_binarize

OUTPUT_DIR = os.path.dirname(__file__)
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")


def ensure_plot_dir():
    os.makedirs(PLOT_DIR, exist_ok=True)


def plot_feature_importance(model, feature_names):
    """XGBoost built-in feature importance (gain)."""
    # Handle CalibratedClassifierCV wrapper
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'calibrated_classifiers_'):
        importance = model.calibrated_classifiers_[0].estimator.feature_importances_
    elif hasattr(model, 'estimator'):
        importance = model.estimator.feature_importances_
    else:
        print("  [SKIP] Cannot extract feature importances from this model type")
        return
    idx = np.argsort(importance)[::-1][:20]  # top-20

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = sns.color_palette("viridis", len(idx))
    ax.barh(
        [feature_names[i] for i in idx][::-1],
        importance[idx][::-1],
        color=colors,
    )
    ax.set_xlabel("Feature Importance (Gain)", fontsize=12)
    ax.set_title("Top 20 Feature Importances â€” XGBoost", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "feature_importance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  âœ… Saved â†’ {path}")


def plot_confusion_matrix(cm, target_classes):
    """Confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=target_classes,
        yticklabels=target_classes,
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  âœ… Saved â†’ {path}")


def plot_roc_curves(y_test, y_proba, target_classes):
    """One-vs-Rest ROC curves."""
    n_classes = len(target_classes)
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = sns.color_palette("husl", n_classes)

    for i, (cls, color) in enumerate(zip(target_classes, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{cls} (AUC = {roc_auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves (One-vs-Rest)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "roc_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  âœ… Saved â†’ {path}")


def plot_grade_distribution():
    """Histogram of G3 grades coloured by category."""
    from preprocess import load_data, create_target

    df = load_data()
    df = create_target(df)

    fig, ax = plt.subplots(figsize=(10, 6))
    palette = {"At Risk": "#e74c3c", "Pass": "#f39c12",
               "First Class": "#2ecc71", "Distinction": "#3498db"}
    for cat in ["At Risk", "Pass", "First Class", "Distinction"]:
        subset = df[df["performance_category"] == cat]["G3"]
        ax.hist(subset, bins=range(0, 22), alpha=0.7, label=cat,
                color=palette[cat], edgecolor="white")

    ax.set_xlabel("Final Grade (G3)", fontsize=12)
    ax.set_ylabel("Number of Students", fontsize=12)
    ax.set_title("Grade Distribution by Performance Category",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "grade_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  âœ… Saved â†’ {path}")


def plot_correlation_heatmap():
    """Correlation heatmap of key numeric features."""
    from preprocess import load_data, engineer_features

    df = load_data()
    df = engineer_features(df)
    cols = ["G1", "G2", "G3", "studytime", "failures", "absences",
            "Medu", "Fedu", "grade_trend", "avg_prev_grades",
            "study_efficiency", "parent_edu_avg", "alcohol_index",
            "goout", "health"]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, square=True, ax=ax, linewidths=0.5)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "correlation_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  âœ… Saved â†’ {path}")


def plot_category_pie(y_test, target_classes):
    """Pie chart of predicted vs actual class distributions."""
    from collections import Counter
    counts = Counter(y_test)
    labels = [target_classes[i] for i in sorted(counts.keys())]
    sizes = [counts[i] for i in sorted(counts.keys())]
    colors = ["#e74c3c", "#f39c12", "#2ecc71", "#3498db"]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(sizes, labels=labels, colors=colors[:len(labels)],
           autopct="%1.1f%%", startangle=140, textprops={"fontsize": 12})
    ax.set_title("Test Set â€” Category Distribution",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "category_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  âœ… Saved â†’ {path}")


def run_analysis():
    ensure_plot_dir()

    # Load saved artefacts
    model = joblib.load(os.path.join(OUTPUT_DIR, "model.pkl"))
    results = joblib.load(os.path.join(OUTPUT_DIR, "eval_results.pkl"))
    artifacts = joblib.load(os.path.join(OUTPUT_DIR, "preprocessor.pkl"))

    print("=" * 60)
    print("Generating analysis plots â€¦")
    print("=" * 60)

    plot_feature_importance(model, results["feature_names"])
    plot_confusion_matrix(results["confusion_matrix"], results["target_classes"])
    plot_roc_curves(results["y_test"], results["y_proba"], results["target_classes"])
    plot_grade_distribution()
    plot_correlation_heatmap()
    plot_category_pie(results["y_test"], results["target_classes"])

    print(f"\nðŸŽ‰ All plots saved to â†’ {PLOT_DIR}")


if __name__ == "__main__":
    run_analysis()

