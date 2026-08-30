"""Configuration settings for the Fake News Detection project.

This module centralizes filesystem paths, preprocessing rules, model
hyperparameters, and evaluation metrics configuration.
"""

from pathlib import Path

# ---------------------------------------------------------
# Filesystem Paths
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATA_PATH = RAW_DATA_DIR / "news_dataset.csv"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.csv"

MODEL_DIR = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIR / "fake_news_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# Ensure runtime directories exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, FIGURES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# Dataset & Label Mappings
# ---------------------------------------------------------
LABEL_MAP = {
    0: "Fake",
    1: "Real"
}
INVERSE_LABEL_MAP = {v.lower(): k for k, v in LABEL_MAP.items()}

# Expected dataset column names (with fallback aliases)
TEXT_COLUMNS = ["text", "content", "article", "body", "statement"]
TITLE_COLUMNS = ["title", "headline"]
LABEL_COLUMNS = ["label", "class", "target", "category"]

# ---------------------------------------------------------
# NLP & Preprocessing Settings
# ---------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS_CV = 5

# TF-IDF Vectorizer Hyperparameters
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_SUBLINEAR_TF = True
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95

# Custom stopwords additions
CUSTOM_STOPWORDS = {
    "said", "also", "would", "one", "could", "told", "may", "like",
    "year", "years", "time", "day", "days", "reuters", "via", "get",
    "even", "make", "made", "many", "first", "last", "two", "new"
}
