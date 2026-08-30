"""Model Evaluation, Metrics Generation, and High-Resolution Visualization Suite.

This module evaluates trained models, generates comprehensive confusion matrices,
ROC/PR curves, metric comparison charts, and exploratory data analysis plots,
saving all visual artifacts in reports/figures/ and numerical metrics in reports/metrics.json.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.config import (
    CUSTOM_STOPWORDS,
    FIGURES_DIR,
    METRICS_PATH,
    RAW_DATA_PATH,
    TEST_DATA_PATH,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TFIDF_SUBLINEAR_TF,
    TRAIN_DATA_PATH,
)
from src.data_loader import load_dataset
from src.preprocessing import clean_text, preprocess_corpus
from src.train import get_candidate_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Set publication style for matplotlib & seaborn
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"


def plot_eda_visualizations(df: pd.DataFrame) -> None:
    """Generate and save EDA figures: class distribution, word counts, top keywords."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Class Distribution Plot
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    label_counts = df["label"].value_counts().sort_index()
    labels = ["Fake News (0)", "Real News (1)"]
    colors = ["#e74c3c", "#2ecc71"]

    bars = ax.bar(labels, label_counts.values, color=colors, width=0.5, edgecolor="black", linewidth=1)
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height} ({height/len(df):.1%})",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center", va="bottom",
            fontweight="bold"
        )
    ax.set_ylabel("Number of Articles", fontweight="bold")
    ax.set_title("Class Distribution: Real vs. Fake News", pad=15)
    ax.set_ylim(0, max(label_counts.values) * 1.15)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png")
    plt.close(fig)
    logger.info("Saved class_distribution.png")

    # 2. Text Length Distribution
    df["word_count"] = df["text"].apply(lambda x: len(str(x).split()))
    df["char_count"] = df["text"].apply(lambda x: len(str(x)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    sns.histplot(
        data=df,
        x="word_count",
        hue="label",
        kde=True,
        palette={0: "#e74c3c", 1: "#2ecc71"},
        ax=axes[0],
        bins=15
    )
    axes[0].set_title("Word Count Distribution by Category")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Frequency")
    axes[0].legend(title="Class", labels=["Real (1)", "Fake (0)"])

    sns.boxplot(
        data=df,
        x="label",
        y="word_count",
        palette=["#e74c3c", "#2ecc71"],
        ax=axes[1],
        width=0.4
    )
    axes[1].set_xticklabels(["Fake (0)", "Real (1)"])
    axes[1].set_title("Word Count Spread (Box Plot)")
    axes[1].set_xlabel("Category")
    axes[1].set_ylabel("Word Count")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "text_length_distribution.png")
    plt.close(fig)
    logger.info("Saved text_length_distribution.png")

    # 3. Top Keywords by Class
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    for idx, (label_val, label_title, col_color) in enumerate([
        (0, "Top Keywords in Fake News", "#e74c3c"),
        (1, "Top Keywords in Real News", "#2ecc71")
    ]):
        subset_texts = df[df["label"] == label_val]["text"]
        clean_subset = preprocess_corpus(subset_texts, remove_stopwords=True, use_lemmatization=True, custom_stopwords=CUSTOM_STOPWORDS)
        vec = TfidfVectorizer(max_features=15, ngram_range=(1, 2))
        tfidf_mat = vec.fit_transform(clean_subset)
        sum_weights = np.asarray(tfidf_mat.sum(axis=0)).flatten()
        top_indices = np.argsort(sum_weights)[::-1]
        feature_names = np.array(vec.get_feature_names_out())[top_indices]
        scores = sum_weights[top_indices]

        axes[idx].barh(feature_names[::-1], scores[::-1], color=col_color, edgecolor="black", linewidth=0.8)
        axes[idx].set_title(label_title)
        axes[idx].set_xlabel("Aggregated TF-IDF Score")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "top_words_real_vs_fake.png")
    plt.close(fig)
    logger.info("Saved top_words_real_vs_fake.png")


def evaluate_and_plot_models() -> Dict[str, Any]:
    """Train candidate models, generate benchmark comparison charts, confusion matrices, and ROC curves."""
    df_raw = load_dataset(RAW_DATA_PATH)
    plot_eda_visualizations(df_raw)

    train_df = pd.read_csv(TRAIN_DATA_PATH) if TRAIN_DATA_PATH.exists() else df_raw
    test_df = pd.read_csv(TEST_DATA_PATH) if TEST_DATA_PATH.exists() else df_raw

    X_train_clean = preprocess_corpus(train_df["text"], custom_stopwords=CUSTOM_STOPWORDS)
    X_test_clean = preprocess_corpus(test_df["text"], custom_stopwords=CUSTOM_STOPWORDS)

    y_train = train_df["label"].values
    y_test = test_df["label"].values

    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=TFIDF_SUBLINEAR_TF
    )
    X_train_vec = vectorizer.fit_transform(X_train_clean)
    X_test_vec = vectorizer.transform(X_test_clean)

    models = get_candidate_models()
    metrics_summary: Dict[str, Any] = {}
    preds_dict: Dict[str, np.ndarray] = {}
    probas_dict: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)
        preds_dict[name] = y_pred

        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test_vec)[:, 1]
            probas_dict[name] = y_proba

        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()

        metrics_summary[name] = {
            "accuracy": float(report["accuracy"]),
            "precision_fake": float(report["0"]["precision"]),
            "recall_fake": float(report["0"]["recall"]),
            "f1_fake": float(report["0"]["f1-score"]),
            "precision_real": float(report["1"]["precision"]),
            "recall_real": float(report["1"]["recall"]),
            "f1_real": float(report["1"]["f1-score"]),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "confusion_matrix": cm
        }

    # 4. Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    metric_keys = ["accuracy", "precision_real", "recall_real", "macro_f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "Macro F1"]
    model_names = list(models.keys())

    x = np.arange(len(model_names))
    width = 0.2
    palette = ["#3498db", "#9b59b6", "#2ecc71", "#e67e22"]

    for i, (m_key, m_label) in enumerate(zip(metric_keys, metric_labels)):
        values = [metrics_summary[m][m_key] for m in model_names]
        ax.bar(x + (i - 1.5) * width, values, width, label=m_label, color=palette[i], edgecolor="black", linewidth=0.7)

    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("Machine Learning Models Performance Comparison", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontweight="bold")
    ax.set_ylim(0.0, 1.15)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison_metrics.png")
    plt.close(fig)
    logger.info("Saved model_comparison_metrics.png")

    # 5. Confusion Matrices Grid
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=300)
    axes = axes.flatten()
    for idx, name in enumerate(model_names):
        cm = np.array(metrics_summary[name]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axes[idx],
            xticklabels=["Pred Fake", "Pred Real"],
            yticklabels=["True Fake", "True Real"],
            annot_kws={"size": 13, "weight": "bold"}
        )
        axes[idx].set_title(f"{name}", pad=8)

    plt.suptitle("Confusion Matrices Across Models", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices_comparison.png", bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion_matrices_comparison.png")

    # 6. ROC and Precision-Recall Curves
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    colors = ["#2980b9", "#8e44ad", "#27ae60", "#d35400"]

    for idx, (name, y_proba) in enumerate(probas_dict.items()):
        # ROC
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, color=colors[idx % len(colors)], lw=2, label=f"{name} (AUC = {roc_auc:.2f})")

        # PR Curve
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        pr_auc = auc(recall, precision)
        ax_pr.plot(recall, precision, color=colors[idx % len(colors)], lw=2, label=f"{name} (AUC = {pr_auc:.2f})")

    ax_roc.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--")
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.05])
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves Comparison")
    ax_roc.legend(loc="lower right", frameon=True)

    ax_pr.set_xlim([0.0, 1.0])
    ax_pr.set_ylim([0.0, 1.05])
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curves Comparison")
    ax_pr.legend(loc="lower left", frameon=True)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_pr_curves.png")
    plt.close(fig)
    logger.info("Saved roc_pr_curves.png")

    # Save metrics JSON
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    logger.info(f"Saved evaluation metrics to {METRICS_PATH}")

    return metrics_summary


if __name__ == "__main__":
    evaluate_and_plot_models()
