"""
QueryMate AI - Chatbot Engine Unit Tests
"""

import sys
import os
import pytest

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from chatbot_engine import ChatbotEngine
from config import CONFIDENCE_THRESHOLD


@pytest.fixture(scope="module")
def engine():
    return ChatbotEngine()


class TestEngineBasics:
    def test_engine_initializes(self, engine):
        assert engine is not None
        health = engine.health()
        assert health["status"] == "healthy"
        assert health["total_faqs"] >= 100

    def test_categories_exist(self, engine):
        cats = engine.get_categories()
        assert len(cats) >= 8
        assert "Orders" in cats
        assert "Payments" in cats
        assert "Returns and Refunds" in cats

    def test_faqs_summary(self, engine):
        faqs = engine.get_faqs_summary()
        assert len(faqs) >= 100
        assert "question" in faqs[0]
        assert "category" in faqs[0]


class TestGreetingsAndThanks:
    def test_greeting_hello(self, engine):
        r = engine.process("Hello")
        assert r["success"] is True
        assert r["response_type"] == "greeting"
        assert len(r["answer"]) > 0

    def test_greeting_hi(self, engine):
        r = engine.process("Hi there")
        assert r["success"] is True
        assert r["response_type"] == "greeting"

    def test_thanks(self, engine):
        r = engine.process("Thank you so much")
        assert r["success"] is True
        assert r["response_type"] == "thanks"
        assert len(r["answer"]) > 0

    def test_thanks_short(self, engine):
        r = engine.process("Thanks!")
        assert r["success"] is True
        assert r["response_type"] == "thanks"


class TestOrderQuestions:
    def test_track_order(self, engine):
        r = engine.process("How can I track my order?")
        assert r["success"] is True
        assert r["response_type"] == "faq_answer"
        assert r["answer"]
        assert r["confidence_score"] >= CONFIDENCE_THRESHOLD
        assert r["category"] is not None

    def test_track_order_variation(self, engine):
        r = engine.process("Where is my package?")
        assert r["success"] is True
        assert r["answer"]
        assert len(r["answer"]) > 20

    def test_cancel_order(self, engine):
        r = engine.process("How can I cancel my order?")
        assert r["success"] is True
        assert r["answer"]
        assert "cancel" in r["answer"].lower() or r["matched_question"] is not None

    def test_order_status(self, engine):
        r = engine.process("What is the status of my order?")
        assert r["success"] is True
        assert r["answer"]


class TestDeliveryQuestions:
    def test_delivery_time(self, engine):
        r = engine.process("How long does delivery take?")
        assert r["success"] is True
        assert r["answer"]
        assert len(r["answer"]) > 20

    def test_delayed_delivery(self, engine):
        r = engine.process("My order is delayed what should I do?")
        assert r["success"] is True
        assert r["answer"]


class TestRefundQuestions:
    def test_return_policy(self, engine):
        r = engine.process("What is your return policy?")
        assert r["success"] is True
        assert r["answer"]
        assert "return" in r["answer"].lower()

    def test_refund_time(self, engine):
        r = engine.process("How long does a refund take?")
        assert r["success"] is True
        assert r["answer"]
        assert len(r["answer"]) > 20


class TestPaymentQuestions:
    def test_payment_methods(self, engine):
        r = engine.process("What payment methods are supported?")
        assert r["success"] is True
        assert r["answer"]
        assert any(w in r["answer"].lower() for w in ["upi", "card", "payment", "cod"])

    def test_payment_failed(self, engine):
        r = engine.process("My payment failed what should I do?")
        assert r["success"] is True
        assert r["answer"]


class TestCouponQuestions:
    def test_apply_coupon(self, engine):
        r = engine.process("How do I apply a coupon code?")
        assert r["success"] is True
        assert r["answer"]


class TestAccountQuestions:
    def test_forgot_password(self, engine):
        r = engine.process("I forgot my password how do I reset it?")
        assert r["success"] is True
        assert r["answer"]
        assert "password" in r["answer"].lower()


class TestAlternativeWording:
    def test_similar_questions(self, engine):
        q1 = engine.process("Where is my order?")
        q2 = engine.process("Can you tell me the delivery status?")
        assert q1["success"] and q2["success"]
        assert q1["answer"] and q2["answer"]

    def test_spelling_variation(self, engine):
        # Minor spelling issues should still match reasonably
        r = engine.process("How to trak my ordor?")
        assert r["success"] is True
        assert r["answer"]
        # Should not be completely empty
        assert len(r["answer"]) > 10


class TestEdgeCases:
    def test_empty_input(self, engine):
        r = engine.process("")
        assert r["success"] is False or r["response_type"] == "clarification"
        assert r["answer"]

    def test_whitespace_input(self, engine):
        r = engine.process("   ")
        assert r["answer"]

    def test_unknown_question(self, engine):
        r = engine.process("What is the capital of France and how do quantum computers work?")
        assert r["success"] is True
        assert r["answer"]
        # Should be fallback or low confidence
        assert r["response_type"] in ("fallback", "faq_answer")

    def test_very_long_input(self, engine):
        long_msg = "track my order " * 100
        r = engine.process(long_msg)
        assert r["answer"]
        # Either truncated validation or processed
        assert len(r["answer"]) > 0

    def test_non_empty_answer_always(self, engine):
        questions = [
            "hello",
            "track order",
            "return policy",
            "xyzabc random nonsense 12345",
            "payment methods"
        ]
        for q in questions:
            r = engine.process(q)
            assert r["answer"], f"Empty answer for: {q}"
            assert len(r["answer"].strip()) > 0

    def test_suggested_questions_present(self, engine):
        r = engine.process("How can I track my order?")
        assert "suggested_questions" in r
        assert isinstance(r["suggested_questions"], list)


class TestConfidence:
    def test_high_confidence_for_exact(self, engine):
        r = engine.process("How can I track my order?")
        assert r["confidence_score"] >= CONFIDENCE_THRESHOLD

    def test_confidence_is_float(self, engine):
        r = engine.process("return policy")
        assert isinstance(r["confidence_score"], (int, float))
