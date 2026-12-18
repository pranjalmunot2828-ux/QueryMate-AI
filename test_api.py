"""
QueryMate AI - Flask API Integration Tests
"""

import sys
import os
import pytest
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


class TestHomepage:
    def test_homepage_returns_200(self, client):
        res = client.get("/")
        assert res.status_code == 200
        assert b"QueryMate" in res.data or b"querymate" in res.data.lower()

    def test_homepage_has_html(self, client):
        res = client.get("/")
        assert b"<!DOCTYPE html>" in res.data or b"<html" in res.data


class TestHealthEndpoint:
    def test_health_ok(self, client):
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.get_json()
        assert data["success"] is True
        assert data["status"] == "healthy"
        assert data["total_faqs"] >= 100

    def test_health_has_categories(self, client):
        res = client.get("/api/health")
        data = res.get_json()
        assert "categories" in data
        assert len(data["categories"]) >= 5


class TestChatEndpoint:
    def test_chat_greeting(self, client):
        res = client.post(
            "/api/chat",
            data=json.dumps({"message": "Hello"}),
            content_type="application/json"
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["success"] is True
        assert data["answer"]
        assert data["response_type"] == "greeting"

    def test_chat_track_order(self, client):
        res = client.post(
            "/api/chat",
            data=json.dumps({"message": "How can I track my order?"}),
            content_type="application/json"
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["success"] is True
        assert data["answer"]
        assert len(data["answer"]) > 20

    def test_chat_return_policy(self, client):
        res = client.post(
            "/api/chat",
            data=json.dumps({"message": "What is your return policy?"}),
            content_type="application/json"
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["success"] is True
        assert "return" in data["answer"].lower()

    def test_chat_empty_message(self, client):
        res = client.post(
            "/api/chat",
            data=json.dumps({"message": ""}),
            content_type="application/json"
        )
        data = res.get_json()
        assert data["answer"]
        # Should not crash

    def test_chat_missing_json(self, client):
        res = client.post(
            "/api/chat",
            data="not json",
            content_type="text/plain"
        )
        assert res.status_code in (400, 500)
        data = res.get_json()
        assert data is not None
        assert "answer" in data or "error" in data

    def test_chat_missing_message_field(self, client):
        res = client.post(
            "/api/chat",
            data=json.dumps({}),
            content_type="application/json"
        )
        data = res.get_json()
        assert data["answer"]

    def test_chat_response_structure(self, client):
        res = client.post(
            "/api/chat",
            data=json.dumps({"message": "How do I cancel my order?"}),
            content_type="application/json"
        )
        data = res.get_json()
        assert "success" in data
        assert "user_message" in data
        assert "answer" in data
        assert "confidence_score" in data
        assert "suggested_questions" in data
        assert "response_type" in data
        assert data["answer"]  # non-empty

    def test_chat_unknown_question(self, client):
        res = client.post(
            "/api/chat",
            data=json.dumps({"message": "What is the meaning of life and quantum entanglement recipes?"}),
            content_type="application/json"
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["answer"]
        assert len(data["answer"]) > 10


class TestFaqsEndpoint:
    def test_get_faqs(self, client):
        res = client.get("/api/faqs")
        assert res.status_code == 200
        data = res.get_json()
        assert data["success"] is True
        assert data["count"] >= 100
        assert len(data["faqs"]) >= 100

    def test_get_faqs_by_category(self, client):
        res = client.get("/api/faqs?category=Orders")
        assert res.status_code == 200
        data = res.get_json()
        assert data["success"] is True
        assert data["count"] > 0
        for faq in data["faqs"]:
            assert faq["category"] == "Orders"


class TestCategoriesEndpoint:
    def test_get_categories(self, client):
        res = client.get("/api/categories")
        assert res.status_code == 200
        data = res.get_json()
        assert data["success"] is True
        assert data["count"] >= 8
        assert "Orders" in data["categories"]
        assert "Payments" in data["categories"]


class TestErrorHandling:
    def test_404(self, client):
        res = client.get("/api/nonexistent")
        assert res.status_code == 404
        data = res.get_json()
        assert data["success"] is False

    def test_method_not_allowed(self, client):
        res = client.get("/api/chat")  # GET not allowed
        assert res.status_code == 405
