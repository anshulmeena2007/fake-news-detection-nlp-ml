"""Unit tests for Data Loading, Feature Extraction, and Model Training Pipeline."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import RAW_DATA_PATH, MODEL_PATH
from src.data_loader import load_dataset, split_data, normalize_labels
from src.train import get_candidate_models, train_and_evaluate_all


class TestPipeline:
    """Test suite for data loading and ML training pipeline."""

    def test_label_normalization(self):
        s = pd.Series(["real", "FAKE", "1", "0", 1, 0, "true", "false", None])
        normalized = normalize_labels(s)
        assert normalized.iloc[0] == 1
        assert normalized.iloc[1] == 0
        assert normalized.iloc[2] == 1
        assert normalized.iloc[3] == 0
        assert normalized.iloc[4] == 1
        assert normalized.iloc[5] == 0
        assert normalized.iloc[6] == 1
        assert normalized.iloc[7] == 0
        assert pd.isna(normalized.iloc[8])

    def test_dataset_loading(self):
        df = load_dataset(RAW_DATA_PATH)
        assert "text" in df.columns
        assert "label" in df.columns
        assert len(df) > 0
        assert set(df["label"].unique()).issubset({0, 1})

    def test_stratified_split(self):
        df = load_dataset(RAW_DATA_PATH)
        train_df, test_df = split_data(df, test_size=0.25)
        assert len(train_df) + len(test_df) == len(df)
        assert 0 in train_df["label"].values and 1 in train_df["label"].values
        assert 0 in test_df["label"].values and 1 in test_df["label"].values

    def test_candidate_models_definition(self):
        models = get_candidate_models()
        assert "Logistic Regression" in models
        assert "Multinomial Naive Bayes" in models
        assert "Linear SVM (Calibrated)" in models
        assert "Random Forest" in models

    def test_tfidf_feature_extraction(self):
        corpus = [
            "researchers discover new quantum superconductor",
            "secret alien transmission received by astronauts",
            "federal reserve holds benchmark interest rates steady"
        ]
        vectorizer = TfidfVectorizer(max_features=50, ngram_range=(1, 2))
        X = vectorizer.fit_transform(corpus)
        assert X.shape[0] == 3
        assert X.shape[1] > 0
        assert isinstance(X, np.ndarray) or hasattr(X, "toarray")

    def test_pipeline_serialization_and_metadata(self):
        assert MODEL_PATH.exists()
        import joblib
        pipeline = joblib.load(MODEL_PATH)
        assert isinstance(pipeline, Pipeline)
        assert hasattr(pipeline, "predict")
