"""Unit tests for the Prediction and Inference Engine."""

import pytest
from src.predict import FakeNewsPredictor, DISCLAIMER_TEXT


@pytest.fixture(scope="module")
def predictor():
    """Shared fixture for FakeNewsPredictor."""
    return FakeNewsPredictor()


class TestPredictor:
    """Test suite for FakeNewsPredictor."""

    def test_predictor_initialization(self, predictor):
        assert predictor.pipeline is not None
        assert hasattr(predictor.pipeline, "predict")

    def test_real_news_prediction(self, predictor):
        text = (
            "The Department of Energy announced new grants for solar photovoltaic research "
            "and electrical grid modernization across regional transmission operators."
        )
        res = predictor.predict(text)
        assert res["status"] == "success"
        assert res["prediction_label"] in ["Likely Real", "Likely Fake"]
        assert 0.0 <= res["confidence_score"] <= 1.0
        assert 0.0 <= res["probability_real"] <= 1.0
        assert 0.0 <= res["probability_fake"] <= 1.0
        assert len(res["top_keywords"]) > 0
        assert res["disclaimer"] == DISCLAIMER_TEXT

    def test_fake_news_prediction(self, predictor):
        text = (
            "SHOCKING PROOF: Secret clone factory found in government basement! "
            "Reptile billionaires beam mind control signals through 5G laser antennas!"
        )
        res = predictor.predict(text)
        assert res["status"] == "success"
        assert res["prediction_label"] == "Likely Fake"
        assert res["confidence_score"] >= 0.70

    def test_empty_string_input(self, predictor):
        res = predictor.predict("")
        assert res["status"] == "error"
        assert res["prediction_label"] == "Unknown"
        assert res["confidence_score"] == 0.0

    def test_none_input(self, predictor):
        res = predictor.predict(None)
        assert res["status"] == "error"
        assert res["prediction_label"] == "Unknown"

    def test_whitespace_and_punctuation_only_input(self, predictor):
        res = predictor.predict("   \n\t  !@#$%^&*()   ")
        assert res["status"] == "error"
        assert res["prediction_label"] == "Unknown"

    def test_batch_prediction(self, predictor):
        texts = [
            "Federal Reserve holds interest rates steady following two-day meeting.",
            "BREAKING: Secret time machine discovered under national monument!",
            "Clinical trial shows high efficacy for novel pediatric asthma treatment."
        ]
        results = predictor.predict_batch(texts)
        assert len(results) == 3
        for r in results:
            assert r["status"] == "success"
            assert "confidence_score" in r
