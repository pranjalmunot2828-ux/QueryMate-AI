"""
QueryMate AI - Intelligent Chatbot Engine
Orchestrates the full question understanding and answer generation pipeline.
"""

import random
import re
from typing import Dict, Any, List, Optional

from faq_matcher import FAQMatcher
from nlp_processor import NLPProcessor
from config import (
    CONFIDENCE_THRESHOLD,
    HIGH_CONFIDENCE_THRESHOLD,
    GREETING_PATTERNS,
    THANKS_PATTERNS,
    FALLBACK_MESSAGE,
    GREETING_RESPONSES,
    THANKS_RESPONSES,
    RESPONSE_TYPES,
    MAX_INPUT_LENGTH
)


class ChatbotEngine:
    """
    Main chatbot brain.
    Pipeline:
        User Question
        → Input Validation
        → Text Preprocessing
        → Intent Detection (greeting / thanks / faq)
        → Semantic FAQ Similarity Search
        → Confidence Evaluation
        → Answer Generation
        → Structured Response
    """

    def __init__(self):
        self.nlp = NLPProcessor()
        self.matcher = FAQMatcher()
        self.conversation_count = 0

    def _is_greeting(self, text: str) -> bool:
        normalized = self.nlp.normalize_text(text)
        tokens = set(normalized.split())
        for pattern in GREETING_PATTERNS:
            if pattern in normalized or pattern in tokens:
                return True
        # Short pure greetings
        if len(tokens) <= 3 and any(p in tokens for p in GREETING_PATTERNS):
            return True
        return False

    def _is_thanks(self, text: str) -> bool:
        normalized = self.nlp.normalize_text(text)
        for pattern in THANKS_PATTERNS:
            if pattern in normalized:
                return True
        return False

    def _validate_input(self, message: str) -> Optional[str]:
        """Return error message if invalid, else None."""
        if message is None:
            return "No message provided."
        if not isinstance(message, str):
            return "Message must be a string."
        cleaned = message.strip()
        if not cleaned:
            return "Please type a question or message."
        if len(cleaned) > MAX_INPUT_LENGTH:
            return f"Message is too long. Please keep it under {MAX_INPUT_LENGTH} characters."
        return None

    def _build_suggested_questions(self, suggestions: List[Dict], category: str = None) -> List[str]:
        """Convert internal suggestion objects to simple question strings."""
        result = [s["question"] for s in suggestions]
        return result[:3]

    def process(self, user_message: str) -> Dict[str, Any]:
        """
        Main entry point. Processes a user message and returns a structured response.
        """
        self.conversation_count += 1

        # 1. Input validation
        error = self._validate_input(user_message)
        if error:
            return {
                "success": False,
                "user_message": user_message if isinstance(user_message, str) else "",
                "answer": error,
                "matched_question": None,
                "category": None,
                "confidence_score": 0.0,
                "suggested_questions": [
                    "How can I track my order?",
                    "What is your return policy?",
                    "How long does a refund take?"
                ],
                "response_type": RESPONSE_TYPES["clarification"],
                "error": error
            }

        user_message = user_message.strip()

        # 2. Greeting detection
        if self._is_greeting(user_message):
            answer = random.choice(GREETING_RESPONSES)
            return {
                "success": True,
                "user_message": user_message,
                "answer": answer,
                "matched_question": None,
                "category": "Greeting",
                "confidence_score": 1.0,
                "suggested_questions": [
                    "How can I track my order?",
                    "What is your return policy?",
                    "How can I cancel my order?",
                    "What payment methods are supported?"
                ],
                "response_type": RESPONSE_TYPES["greeting"]
            }

        # 3. Thanks detection
        if self._is_thanks(user_message):
            answer = random.choice(THANKS_RESPONSES)
            return {
                "success": True,
                "user_message": user_message,
                "answer": answer,
                "matched_question": None,
                "category": "Thanks",
                "confidence_score": 1.0,
                "suggested_questions": [
                    "How can I track my order?",
                    "What is your return policy?",
                    "How do I contact customer support?"
                ],
                "response_type": RESPONSE_TYPES["thanks"]
            }

        # 4. Semantic FAQ matching
        best_faq, confidence, suggestions = self.matcher.match(user_message)

        if best_faq and confidence >= CONFIDENCE_THRESHOLD:
            suggested_qs = self._build_suggested_questions(suggestions, best_faq.get("category"))
            # Ensure we always have some suggestions
            if len(suggested_qs) < 2:
                suggested_qs = [
                    "How can I track my order?",
                    "What is your return policy?",
                    "How long does a refund take?"
                ]

            response_type = RESPONSE_TYPES["faq"]
            answer = best_faq["answer"]

            # Slightly more confident phrasing for high scores
            if confidence >= HIGH_CONFIDENCE_THRESHOLD:
                prefix = ""
            else:
                prefix = "Based on the information I have: "

            return {
                "success": True,
                "user_message": user_message,
                "answer": prefix + answer if prefix else answer,
                "matched_question": best_faq["question"],
                "category": best_faq["category"],
                "confidence_score": confidence,
                "suggested_questions": suggested_qs,
                "response_type": response_type,
                "faq_id": best_faq.get("id")
            }

        # 5. Fallback – no confident match
        suggested_qs = self._build_suggested_questions(suggestions)
        if not suggested_qs:
            suggested_qs = [
                "How can I track my order?",
                "What is your return policy?",
                "How long does a refund take?",
                "How can I cancel my order?",
                "What payment methods are supported?"
            ]

        return {
            "success": True,
            "user_message": user_message,
            "answer": FALLBACK_MESSAGE,
            "matched_question": None,
            "category": None,
            "confidence_score": confidence if best_faq else 0.0,
            "suggested_questions": suggested_qs,
            "response_type": RESPONSE_TYPES["fallback"]
        }

    def get_categories(self) -> List[str]:
        return self.matcher.get_categories()

    def get_faqs_summary(self) -> List[Dict[str, Any]]:
        return self.matcher.get_all_faqs_summary()

    def get_faqs_by_category(self, category: str) -> List[Dict[str, Any]]:
        return self.matcher.get_faqs_by_category(category)

    def health(self) -> Dict[str, Any]:
        stats = self.matcher.get_stats()
        return {
            "status": "healthy",
            "engine": "QueryMate AI Chatbot Engine",
            "total_faqs": stats["total_faqs"],
            "categories": stats["categories"],
            "embedding_enabled": stats["embedding_model_loaded"],
            "conversations_processed": self.conversation_count
        }
