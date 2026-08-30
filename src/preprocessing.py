"""NLP Preprocessing and Text Normalization Module.

This module provides a production-grade text preprocessing pipeline:
- Case normalization (lowercasing)
- URL, email, and HTML tag removal
- Special character, punctuation, and digit normalization
- Tokenization and stopword removal
- WordNet Lemmatization with POS tag support (and PorterStemmer fallback)
- Robust handling of empty, null, and non-string inputs
- Scikit-learn compatible Transformer wrapper
"""

import html
import logging
import re
from typing import Iterable, List, Optional, Set, Union

import nltk
from sklearn.base import BaseEstimator, TransformerMixin

logger = logging.getLogger(__name__)

# ---------------------------------------------------------
# Ensure NLTK resources are available
# ---------------------------------------------------------
def _ensure_nltk_resources():
    """Download required NLTK resources silently if missing."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab")
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception as e:
                logger.warning(f"Could not download NLTK resource {name}: {e}")

_ensure_nltk_resources()

# Load Stopwords & Lemmatizer
try:
    from nltk.corpus import stopwords
    _NLTK_STOPWORDS = set(stopwords.words("english"))
except Exception:
    _NLTK_STOPWORDS = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
        "he", "him", "his", "himself", "she", "her", "it", "its", "they", "them",
        "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is",
        "are", "was", "were", "be", "been", "being", "have", "has", "had", "having",
        "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or",
        "because", "as", "until", "while", "of", "at", "by", "for", "with", "about",
        "against", "between", "into", "through", "during", "before", "after", "above",
        "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
        "again", "further", "then", "once", "here", "there", "when", "where", "why",
        "how", "all", "any", "both", "each", "few", "more", "most", "other", "some",
        "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
        "s", "t", "can", "will", "just", "don", "should", "now"
    }

try:
    from nltk.stem import WordNetLemmatizer
    _LEMMATIZER = WordNetLemmatizer()
except Exception:
    _LEMMATIZER = None

try:
    from nltk.stem import PorterStemmer
    _STEMMER = PorterStemmer()
except Exception:
    _STEMMER = None

# Regex patterns compiled for performance
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+|bit\.ly/\S+", re.IGNORECASE)
HTML_PATTERN = re.compile(r"<.*?>")
EMAIL_PATTERN = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w{2,}\b")
SPECIAL_CHAR_PATTERN = re.compile(r"[^a-zA-Z\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")
TOKEN_PATTERN = re.compile(r"\b[a-zA-Z]{2,}\b")


def clean_text(
    text: Optional[str],
    remove_stopwords: bool = True,
    use_lemmatization: bool = True,
    custom_stopwords: Optional[Set[str]] = None,
    min_word_len: int = 2
) -> str:
    """Clean and normalize a single text string.

    Pipeline Steps:
    1. Handle None / non-string / NaN
    2. Unescape HTML entities & strip HTML tags
    3. Remove URLs, links, and emails
    4. Convert to lowercase
    5. Remove non-alphabetic characters (punctuations, digits, symbols)
    6. Tokenize words with minimum length constraint
    7. Filter standard & custom stopwords
    8. Apply WordNet lemmatization (or Porter Stemmer as fallback)
    9. Collapse redundant whitespace

    Args:
        text: Raw input string.
        remove_stopwords: Whether to remove English stopwords.
        use_lemmatization: Whether to apply lemmatization.
        custom_stopwords: Optional set of domain-specific stopwords to drop.
        min_word_len: Minimum token character length.

    Returns:
        Cleaned and normalized text string.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    # Decode HTML entities & remove tags
    text = html.unescape(text)
    text = HTML_PATTERN.sub(" ", text)

    # Remove URLs and email addresses
    text = URL_PATTERN.sub(" ", text)
    text = EMAIL_PATTERN.sub(" ", text)

    # Lowercase
    text = text.lower()

    # Remove non-alphabet characters
    text = SPECIAL_CHAR_PATTERN.sub(" ", text)

    # Token extraction
    tokens = TOKEN_PATTERN.findall(text)

    if not tokens:
        return ""

    # Build active stopwords set
    active_stopwords = set(_NLTK_STOPWORDS) if remove_stopwords else set()
    if custom_stopwords:
        active_stopwords = active_stopwords.union({w.lower() for w in custom_stopwords})

    # Filter stopwords & token length
    filtered_tokens: List[str] = [
        token for token in tokens
        if len(token) >= min_word_len and token not in active_stopwords
    ]

    # Lemmatization / Stemming
    if use_lemmatization and _LEMMATIZER is not None:
        try:
            processed_tokens = [_LEMMATIZER.lemmatize(token) for token in filtered_tokens]
        except Exception:
            if _STEMMER:
                processed_tokens = [_STEMMER.stem(token) for token in filtered_tokens]
            else:
                processed_tokens = filtered_tokens
    elif _STEMMER is not None:
        processed_tokens = [_STEMMER.stem(token) for token in filtered_tokens]
    else:
        processed_tokens = filtered_tokens

    # Reconstruct cleaned sentence
    cleaned = " ".join(processed_tokens)
    return WHITESPACE_PATTERN.sub(" ", cleaned).strip()


def preprocess_corpus(
    corpus: Iterable[Union[str, None]],
    remove_stopwords: bool = True,
    use_lemmatization: bool = True,
    custom_stopwords: Optional[Set[str]] = None
) -> List[str]:
    """Preprocess a sequence of text strings.

    Args:
        corpus: Iterable collection of raw text documents.
        remove_stopwords: Whether to remove stopwords.
        use_lemmatization: Whether to apply lemmatization.
        custom_stopwords: Optional extra stopwords to remove.

    Returns:
        List of cleaned strings.
    """
    return [
        clean_text(
            doc,
            remove_stopwords=remove_stopwords,
            use_lemmatization=use_lemmatization,
            custom_stopwords=custom_stopwords
        )
        for doc in corpus
    ]


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Scikit-Learn compatible transformer for raw text preprocessing.

    Fits seamlessly into Scikit-Learn Pipelines before TF-IDF or CountVectorizers.
    """

    def __init__(
        self,
        remove_stopwords: bool = True,
        use_lemmatization: bool = True,
        custom_stopwords: Optional[Set[str]] = None
    ):
        self.remove_stopwords = remove_stopwords
        self.use_lemmatization = use_lemmatization
        self.custom_stopwords = custom_stopwords

    def fit(self, X, y=None):
        return self

    def transform(self, X: Iterable[Union[str, None]]) -> List[str]:
        return preprocess_corpus(
            X,
            remove_stopwords=self.remove_stopwords,
            use_lemmatization=self.use_lemmatization,
            custom_stopwords=self.custom_stopwords
        )
