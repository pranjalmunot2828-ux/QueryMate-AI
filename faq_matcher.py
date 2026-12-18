"""
QueryMate AI - FAQ Matcher
Uses TF-IDF + Cosine Similarity and optional sentence embeddings for semantic matching.
"""

import json
import os
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp_processor import NLPProcessor
from config import (
    FAQ_PATH,
    CONFIDENCE_THRESHOLD,
    HIGH_CONFIDENCE_THRESHOLD,
    SUGGESTION_THRESHOLD,
    MAX_SUGGESTIONS
)

# Optional sentence-transformers for stronger semantic matching
SENTENCE_TRANSFORMERS_AVAILABLE = False
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    pass


class FAQMatcher:
    """Matches user questions to FAQ entries using TF-IDF and optional embeddings."""

    def __init__(self, faq_path: str = FAQ_PATH):
        self.nlp = NLPProcessor()
        self.faqs: List[Dict[str, Any]] = []
        self.faq_path = faq_path
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.corpus: List[str] = []
        self.embedding_model = None
        self.faq_embeddings = None
        self._load_faqs()
        self._build_index()

    def _load_faqs(self):
        """Load FAQ knowledge base from JSON."""
        if not os.path.exists(self.faq_path):
            raise FileNotFoundError(f"FAQ file not found: {self.faq_path}")
        with open(self.faq_path, "r", encoding="utf-8") as f:
            self.faqs = json.load(f)
        if not self.faqs:
            raise ValueError("FAQ knowledge base is empty")

    def _build_corpus_entry(self, faq: Dict[str, Any]) -> str:
        """Build a rich text representation of an FAQ for matching."""
        parts = [
            faq.get("question", ""),
            " ".join(faq.get("alternatives", [])),
            " ".join(faq.get("keywords", [])),
            faq.get("category", ""),
            faq.get("intent", "")
        ]
        return self.nlp.preprocess_for_matching(" ".join(parts))

    def _build_index(self):
        """Build TF-IDF index and optional embedding index."""
        self.corpus = [self._build_corpus_entry(faq) for faq in self.faqs]

        self.tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
            min_df=1
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.corpus)

        # Optional semantic embeddings
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                # Lightweight model suitable for CPU
                self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
                questions_for_embed = [
                    faq.get("question", "") + " " + " ".join(faq.get("alternatives", [])[:3])
                    for faq in self.faqs
                ]
                self.faq_embeddings = self.embedding_model.encode(
                    questions_for_embed,
                    show_progress_bar=False,
                    convert_to_numpy=True
                )
            except Exception:
                self.embedding_model = None
                self.faq_embeddings = None

    def _tfidf_scores(self, query: str) -> np.ndarray:
        """Compute TF-IDF cosine similarity scores."""
        processed = self.nlp.preprocess_for_matching(query)
        query_vec = self.tfidf_vectorizer.transform([processed])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        return scores

    def _embedding_scores(self, query: str) -> Optional[np.ndarray]:
        """Compute embedding cosine similarity scores if model available."""
        if self.embedding_model is None or self.faq_embeddings is None:
            return None
        try:
            q_emb = self.embedding_model.encode([query], show_progress_bar=False, convert_to_numpy=True)
            scores = cosine_similarity(q_emb, self.faq_embeddings).flatten()
            return scores
        except Exception:
            return None

    def match(
        self,
        user_question: str,
        top_k: int = 5
    ) -> Tuple[Optional[Dict[str, Any]], float, List[Dict[str, Any]]]:
        """
        Find the best matching FAQ for the user question.

        Returns:
            best_faq (or None), confidence_score, list of suggested related FAQs
        """
        if not user_question or not user_question.strip():
            return None, 0.0, []

        tfidf_scores = self._tfidf_scores(user_question)
        emb_scores = self._embedding_scores(user_question)

        # Combine scores: prefer embedding when available, otherwise pure TF-IDF
        if emb_scores is not None:
            # Weighted combination
            combined = 0.45 * tfidf_scores + 0.55 * emb_scores
        else:
            combined = tfidf_scores

        # Rank
        ranked_indices = np.argsort(combined)[::-1]

        best_idx = int(ranked_indices[0])
        best_score = float(combined[best_idx])

        best_faq = None
        if best_score >= CONFIDENCE_THRESHOLD:
            best_faq = self.faqs[best_idx]

        # Suggestions: next best above suggestion threshold, different from best
        suggestions = []
        for idx in ranked_indices[1:]:
            score = float(combined[idx])
            if score < SUGGESTION_THRESHOLD:
                break
            if len(suggestions) >= MAX_SUGGESTIONS:
                break
            suggestions.append({
                "question": self.faqs[idx]["question"],
                "category": self.faqs[idx]["category"],
                "id": self.faqs[idx]["id"],
                "score": round(score, 3)
            })

        return best_faq, round(best_score, 4), suggestions

    def get_categories(self) -> List[str]:
        """Return unique sorted categories."""
        cats = sorted(set(faq["category"] for faq in self.faqs))
        return cats

    def get_faqs_by_category(self, category: str) -> List[Dict[str, Any]]:
        """Return FAQs belonging to a category (lightweight fields)."""
        result = []
        for faq in self.faqs:
            if faq["category"].lower() == category.lower():
                result.append({
                    "id": faq["id"],
                    "question": faq["question"],
                    "category": faq["category"]
                })
        return result

    def get_all_faqs_summary(self) -> List[Dict[str, Any]]:
        """Return summary of all FAQs for frontend display."""
        return [
            {
                "id": faq["id"],
                "question": faq["question"],
                "category": faq["category"]
            }
            for faq in self.faqs
        ]

    def get_stats(self) -> Dict[str, Any]:
        """Return basic knowledge base statistics."""
        categories = self.get_categories()
        return {
            "total_faqs": len(self.faqs),
            "categories": categories,
            "category_count": len(categories),
            "embedding_model_loaded": self.embedding_model is not None
        }
