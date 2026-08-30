"""Unit tests for NLP Preprocessing and Text Normalization."""

import pytest
from src.preprocessing import clean_text, preprocess_corpus, TextPreprocessor


class TestPreprocessing:
    """Test suite for clean_text and TextPreprocessor."""

    def test_url_removal(self):
        text = "Breaking news available at https://example.com/news or http://test.org now"
        cleaned = clean_text(text)
        assert "http" not in cleaned
        assert "example" not in cleaned
        assert "breaking" in cleaned

    def test_html_stripping(self):
        text = "<p>Scientists discovered <b>new water ice</b> on Mars &amp; Titan.</p>"
        cleaned = clean_text(text)
        assert "<p>" not in cleaned
        assert "<b>" not in cleaned
        assert "scientist" in cleaned or "discovered" in cleaned

    def test_email_removal(self):
        text = "Send press inquiries to editor@reputable-news.com immediately."
        cleaned = clean_text(text)
        assert "editor" not in cleaned
        assert "reputable" not in cleaned
        assert "@" not in cleaned

    def test_special_char_and_number_stripping(self):
        text = "GDP grew by 4.5% in Q3, outperforming 100+ standard metrics!!!"
        cleaned = clean_text(text)
        assert "4" not in cleaned
        assert "100" not in cleaned
        assert "!" not in cleaned
        assert "%" not in cleaned

    def test_lowercasing(self):
        text = "PRESIDENT ANNOUNCES NEW POLICY IN WASHINGTON"
        cleaned = clean_text(text)
        assert cleaned == cleaned.lower()

    def test_stopword_removal(self):
        text = "This is a statement about the new bill that was passed by them"
        cleaned = clean_text(text, remove_stopwords=True)
        tokens = cleaned.split()
        assert "this" not in tokens
        assert "is" not in tokens
        assert "a" not in tokens
        assert "the" not in tokens

    def test_lemmatization(self):
        text = "studies studying studied"
        cleaned = clean_text(text, use_lemmatization=True)
        assert len(cleaned) > 0

    def test_empty_and_null_handling(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""
        assert clean_text("   \n\t  ") == ""
        assert clean_text("12345 67890 !@#$%") == ""

    def test_non_string_input(self):
        assert clean_text(12345) == ""
        assert clean_text(["list", "input"]) != ""

    def test_preprocess_corpus(self):
        corpus = [
            "NASA launches deep space probe.",
            "SHOCKING: Secret clone lab found!",
            None,
            ""
        ]
        results = preprocess_corpus(corpus)
        assert len(results) == 4
        assert isinstance(results[0], str)
        assert results[2] == ""
        assert results[3] == ""

    def test_sklearn_transformer_interface(self):
        transformer = TextPreprocessor()
        corpus = ["Scientific research advances medicine.", "Hoax claim exposed."]
        transformed = transformer.fit_transform(corpus)
        assert len(transformed) == 2
        assert isinstance(transformed[0], str)
