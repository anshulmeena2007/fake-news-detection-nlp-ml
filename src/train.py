"""Model Training, Comparison, Cross-Validation, and Pipeline Serialization.

This module loads the dataset, splits it into train/test sets, benchmarks multiple
classifiers using Stratified K-Fold cross-validation, selects the best model,
fits the end-to-end NLP pipeline, and exports model artifacts.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    CUSTOM_STOPWORDS,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    N_SPLITS_CV,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_DATA_PATH,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TFIDF_SUBLINEAR_TF,
    TRAIN_DATA_PATH,
)
from src.data_loader import load_dataset, split_data
from src.dataset_generator import generate_curated_dataset
from src.preprocessing import TextPreprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def get_candidate_models() -> Dict[str, Any]:
    """Define candidate machine learning classifiers for benchmarking."""
    return {
        "Logistic Regression": LogisticRegression(
            C=2.0,
            max_iter=1000,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        ),
        "Multinomial Naive Bayes": MultinomialNB(
            alpha=0.1,
            fit_prior=True
        ),
        "Linear SVM (Calibrated)": CalibratedClassifierCV(
            estimator=LinearSVC(
                C=1.0,
                max_iter=2000,
                random_state=RANDOM_STATE,
                dual=False
            ),
            cv=3
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        )
    }


def evaluate_model_cv(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: int = N_SPLITS_CV
) -> Dict[str, float]:
    """Perform Stratified K-Fold cross validation and return mean metrics."""
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }
    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=skf,
        scoring=scoring,
        n_jobs=-1
    )
    return {
        "cv_accuracy_mean": float(np.mean(cv_results["test_accuracy"])),
        "cv_accuracy_std": float(np.std(cv_results["test_accuracy"])),
        "cv_precision_mean": float(np.mean(cv_results["test_precision"])),
        "cv_recall_mean": float(np.mean(cv_results["test_recall"])),
        "cv_f1_mean": float(np.mean(cv_results["test_f1"])),
        "cv_f1_std": float(np.std(cv_results["test_f1"])),
        "cv_roc_auc_mean": float(np.mean(cv_results["test_roc_auc"])),
    }


def train_and_evaluate_all() -> Tuple[Pipeline, Dict[str, Any]]:
    """Execute the full training, benchmarking, and export workflow."""
    # Ensure raw dataset exists
    if not RAW_DATA_PATH.exists():
        logger.info(f"Raw dataset not found at {RAW_DATA_PATH}. Generating curated dataset...")
        generate_curated_dataset(RAW_DATA_PATH)

    # Load and split dataset
    df = load_dataset(RAW_DATA_PATH)
    train_df, test_df = split_data(df)

    # Save processed splits
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)
    logger.info(f"Saved processed train ({len(train_df)}) and test ({len(test_df)}) sets.")

    # Preprocess text
    preprocessor = TextPreprocessor(
        remove_stopwords=True,
        use_lemmatization=True,
        custom_stopwords=CUSTOM_STOPWORDS
    )
    logger.info("Preprocessing training and testing text corpora...")
    X_train_clean = preprocessor.transform(train_df["text"])
    X_test_clean = preprocessor.transform(test_df["text"])

    y_train = train_df["label"].values
    y_test = test_df["label"].values

    # Feature extraction with TF-IDF
    logger.info("Extracting TF-IDF n-gram features...")
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=TFIDF_SUBLINEAR_TF
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_clean)
    X_test_tfidf = vectorizer.transform(X_test_clean)

    # Benchmark models
    models = get_candidate_models()
    benchmark_results: Dict[str, Any] = {}
    best_model_name = None
    best_f1_score = -1.0
    fitted_models: Dict[str, Any] = {}

    logger.info(f"Benchmarking {len(models)} models using {N_SPLITS_CV}-fold cross-validation...")

    for name, model in models.items():
        logger.info(f"Evaluating {name}...")
        # Cross-validation
        cv_metrics = evaluate_model_cv(model, X_train_tfidf, y_train)

        # Fit on full training set
        model.fit(X_train_tfidf, y_train)
        fitted_models[name] = model

        # Test set evaluation
        y_pred = model.predict(X_test_tfidf)
        y_proba = model.predict_proba(X_test_tfidf)[:, 1] if hasattr(model, "predict_proba") else None

        test_acc = float(accuracy_score(y_test, y_pred))
        test_prec = float(precision_score(y_test, y_pred, zero_division=0))
        test_rec = float(recall_score(y_test, y_pred, zero_division=0))
        test_f1 = float(f1_score(y_test, y_pred, zero_division=0))
        test_auc = float(roc_auc_score(y_test, y_proba)) if y_proba is not None else None

        benchmark_results[name] = {
            **cv_metrics,
            "test_accuracy": test_acc,
            "test_precision": test_prec,
            "test_recall": test_rec,
            "test_f1": test_f1,
            "test_roc_auc": test_auc,
        }

        logger.info(
            f"[{name}] CV F1: {cv_metrics['cv_f1_mean']:.4f} (+/- {cv_metrics['cv_f1_std']:.4f}) | "
            f"Test Accuracy: {test_acc:.4f} | Test F1: {test_f1:.4f}"
        )

        # Select best model based on combination of CV and Test F1
        combined_score = (cv_metrics["cv_f1_mean"] + test_f1) / 2.0
        if combined_score > best_f1_score:
            best_f1_score = combined_score
            best_model_name = name

    logger.info(f"--> BEST MODEL SELECTED: {best_model_name} (Composite Score: {best_f1_score:.4f})")

    # Build end-to-end deployment pipeline with best model
    best_classifier = fitted_models[best_model_name]
    production_pipeline = Pipeline([
        ("preprocessor", TextPreprocessor(
            remove_stopwords=True,
            use_lemmatization=True,
            custom_stopwords=CUSTOM_STOPWORDS
        )),
        ("tfidf", vectorizer),
        ("classifier", best_classifier)
    ])

    # Fit pipeline on all available clean text
    all_text = df["text"].tolist()
    all_labels = df["label"].values
    production_pipeline.fit(all_text, all_labels)

    # Save pipeline with Joblib
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(production_pipeline, MODEL_PATH)
    logger.info(f"Production pipeline saved to {MODEL_PATH}")

    # Metadata & Metrics JSON
    metadata = {
        "best_model": best_model_name,
        "trained_at": datetime.now().isoformat(),
        "dataset_size": len(df),
        "train_size": len(train_df),
        "test_size": len(test_df),
        "vocab_size": len(vectorizer.vocabulary_),
        "hyperparameters": {
            "max_features": TFIDF_MAX_FEATURES,
            "ngram_range": list(TFIDF_NGRAM_RANGE),
            "sublinear_tf": TFIDF_SUBLINEAR_TF,
        },
        "benchmark": benchmark_results
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)

    logger.info(f"Model metadata saved to {METADATA_PATH}")
    logger.info(f"Benchmark metrics saved to {METRICS_PATH}")

    return production_pipeline, metadata


if __name__ == "__main__":
    train_and_evaluate_all()
