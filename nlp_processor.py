"""
QueryMate AI - NLP Processor
Handles text preprocessing, tokenization, stopword removal, and normalization.
"""

import re
import string
from typing import List

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

class NLPProcessor:
    """Lightweight NLP preprocessing utilities."""

    def __init__(self):
        self.stop_words = set()
        self._initialize_nltk()

    def _initialize_nltk(self):
        """Download required NLTK data if available."""
        if not NLTK_AVAILABLE:
            # Fallback stopwords
            self.stop_words = {
                "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
                "your", "yours", "yourself", "yourselves", "he", "him", "his",
                "himself", "she", "her", "hers", "herself", "it", "its", "itself",
                "they", "them", "their", "theirs", "themselves", "what", "which",
                "who", "whom", "this", "that", "these", "those", "am", "is", "are",
                "was", "were", "be", "been", "being", "have", "has", "had", "having",
                "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
                "or", "because", "as", "until", "while", "of", "at", "by", "for",
                "with", "about", "against", "between", "into", "through", "during",
                "before", "after", "above", "below", "to", "from", "up", "down",
                "in", "out", "on", "off", "over", "under", "again", "further",
                "then", "once", "here", "there", "when", "where", "why", "how",
                "all", "any", "both", "each", "few", "more", "most", "other",
                "some", "such", "no", "nor", "not", "only", "own", "same", "so",
                "than", "too", "very", "s", "t", "can", "will", "just", "don",
                "should", "now", "d", "ll", "m", "o", "re", "ve", "y", "ain",
                "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven",
                "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn",
                "wasn", "weren", "won", "wouldn"
            }
            return

        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            try:
                nltk.download("punkt", quiet=True)
            except Exception:
                pass

        try:
            nltk.data.find("corpora/stopwords")
        except LookupError:
            try:
                nltk.download("stopwords", quiet=True)
            except Exception:
                pass

        try:
            self.stop_words = set(stopwords.words("english"))
        except Exception:
            self.stop_words = {
                "i", "me", "my", "we", "our", "you", "your", "he", "she", "it",
                "they", "them", "what", "which", "who", "this", "that", "am",
                "is", "are", "was", "were", "be", "been", "being", "have", "has",
                "had", "do", "does", "did", "a", "an", "the", "and", "but", "if",
                "or", "because", "as", "of", "at", "by", "for", "with", "about",
                "to", "from", "in", "out", "on", "off", "over", "under", "again",
                "further", "then", "once", "here", "there", "when", "where",
                "why", "how", "all", "any", "both", "each", "few", "more", "most",
                "other", "some", "such", "no", "nor", "not", "only", "own",
                "same", "so", "than", "too", "very", "can", "will", "just"
            }

    def normalize_text(self, text: str) -> str:
        """Lowercase, expand contractions, remove extra spaces."""
        if not text:
            return ""
        text = text.lower().strip()
        # Simple contraction expansion
        contractions = {
            "what's": "what is", "where's": "where is", "how's": "how is",
            "i'm": "i am", "you're": "you are", "he's": "he is", "she's": "she is",
            "it's": "it is", "we're": "we are", "they're": "they are",
            "i've": "i have", "you've": "you have", "we've": "we have",
            "they've": "they have", "i'll": "i will", "you'll": "you will",
            "he'll": "he will", "she'll": "she will", "we'll": "we will",
            "they'll": "they will", "isn't": "is not", "aren't": "are not",
            "wasn't": "was not", "weren't": "were not", "hasn't": "has not",
            "haven't": "have not", "hadn't": "had not", "doesn't": "does not",
            "don't": "do not", "didn't": "did not", "won't": "will not",
            "wouldn't": "would not", "can't": "cannot", "couldn't": "could not",
            "shouldn't": "should not", "mustn't": "must not", "let's": "let us",
            "that's": "that is", "who's": "who is", "there's": "there is"
        }
        for c, exp in contractions.items():
            text = text.replace(c, exp)
        # Remove special characters except basic punctuation useful for meaning
        text = re.sub(r"[^a-z0-9\s\?\!\.]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words."""
        text = self.normalize_text(text)
        if not text:
            return []
        if NLTK_AVAILABLE:
            try:
                tokens = word_tokenize(text)
                return [t for t in tokens if t not in string.punctuation]
            except Exception:
                pass
        # Fallback simple tokenizer
        tokens = re.findall(r"\b[a-z0-9]+\b", text)
        return tokens

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove common English stopwords."""
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]

    def preprocess(self, text: str) -> str:
        """Full preprocessing pipeline: normalize -> tokenize -> remove stopwords -> join."""
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        return " ".join(tokens)

    def preprocess_for_matching(self, text: str) -> str:
        """Lighter preprocessing that keeps more content for better matching."""
        return self.normalize_text(text)
