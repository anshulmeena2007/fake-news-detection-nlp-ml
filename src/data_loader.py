"""Dataset Loading, Schema Normalization, and Dataset Generation Module.

This module provides utilities to load news datasets from CSV files, resolve
heterogeneous column naming conventions across public datasets (WELFake, ISOT,
Kaggle Fake News), clean and structure input text, and generate rich balanced
starter datasets.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    LABEL_COLUMNS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_SIZE,
    TEXT_COLUMNS,
    TITLE_COLUMNS,
)

logger = logging.getLogger(__name__)


def resolve_column(df: pd.DataFrame, candidates: list) -> Optional[str]:
    """Find the first matching column name ignoring case."""
    col_lookup = {col.lower().strip(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in col_lookup:
            return col_lookup[candidate.lower()]
    return None


def normalize_labels(label_series: pd.Series) -> pd.Series:
    """Standardize label values to integer binary format (0: Fake, 1: Real).

    Handles strings ('fake', 'real', 'true', 'false', '0', '1') and numeric values.
    """
    def _map_single_label(val):
        if pd.isna(val):
            return None
        val_str = str(val).strip().lower()
        if val_str in {"1", "real", "true", "factual", "reliable"}:
            return 1
        elif val_str in {"0", "fake", "false", "unreliable", "hoax", "satire"}:
            return 0
        try:
            val_int = int(float(val))
            return 1 if val_int == 1 else 0
        except (ValueError, TypeError):
            return None

    mapped = label_series.apply(_map_single_label)
    return mapped


def load_dataset(
    file_path: Union[str, Path] = RAW_DATA_PATH,
    combine_title_and_text: bool = True
) -> pd.DataFrame:
    """Load and normalize a CSV news dataset.

    Args:
        file_path: Path to the CSV file.
        combine_title_and_text: If True, merges 'title' and 'text' into 'text'.

    Returns:
        Cleaned DataFrame with guaranteed columns ['text', 'label'] and optional ['title'].
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Please place the dataset CSV there or run dataset generation."
        )

    logger.info(f"Loading dataset from: {path}")
    df = pd.read_csv(path, low_memory=False)

    # Resolve text, title, and label columns
    text_col = resolve_column(df, TEXT_COLUMNS)
    title_col = resolve_column(df, TITLE_COLUMNS)
    label_col = resolve_column(df, LABEL_COLUMNS)

    if label_col is None:
        raise ValueError(
            f"Could not identify a label column in {df.columns.tolist()}. "
            f"Expected one of: {LABEL_COLUMNS}"
        )

    if text_col is None and title_col is None:
        raise ValueError(
            f"Could not identify text/title columns in {df.columns.tolist()}."
        )

    # Standardize labels
    df["label"] = normalize_labels(df[label_col])
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    # Standardize content
    title_series = df[title_col].fillna("").astype(str) if title_col else pd.Series([""] * len(df))
    text_series = df[text_col].fillna("").astype(str) if text_col else pd.Series([""] * len(df))

    if combine_title_and_text:
        combined_text = title_series + " " + text_series
        df["text"] = combined_text.str.strip()
    else:
        df["text"] = text_series.str.strip()

    if title_col:
        df["title"] = title_series.str.strip()

    # Drop empty and duplicate rows
    df = df[df["text"].str.len() > 10]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    logger.info(
        f"Dataset loaded: {len(df)} records. Class balance: "
        f"Real (1)={sum(df['label']==1)}, Fake (0)={sum(df['label']==0)}"
    )
    return df[["title", "text", "label"]] if "title" in df.columns else df[["text", "label"]]


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset into stratified train and test partitions.

    Args:
        df: Input DataFrame containing 'text' and 'label'.
        test_size: Ratio for the test split.
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (train_df, test_df).
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
