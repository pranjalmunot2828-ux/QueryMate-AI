"""
QueryMate AI - Flask Application
Main entry point for the web server and API endpoints.
"""

import logging
import os
from flask import Flask, render_template, request, jsonify

from chatbot_engine import ChatbotEngine
from config import HOST, PORT, DEBUG

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("QueryMateAI")

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# Initialize chatbot engine once at startup
try:
    engine = ChatbotEngine()
    logger.info("Chatbot engine initialized successfully.")
    logger.info(f"Loaded {engine.health()['total_faqs']} FAQs.")
except Exception as e:
    logger.error(f"Failed to initialize chatbot engine: {e}")
    engine = None


@app.route("/")
def index():
    """Serve the main chatbot interface."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    if engine is None:
        return jsonify({
            "success": False,
            "status": "unhealthy",
            "message": "Chatbot engine failed to initialize"
        }), 503

    health_data = engine.health()
    return jsonify({
        "success": True,
        **health_data
    }), 200


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Main chat endpoint.
    Expects JSON: {"message": "user question"}
    Returns structured response with answer, confidence, suggestions, etc.
    """
    if engine is None:
        return jsonify({
            "success": False,
            "answer": "The chatbot service is temporarily unavailable. Please try again later.",
            "error": "Engine not initialized"
        }), 503

    try:
        data = request.get_json(silent=True)

        if data is None:
            return jsonify({
                "success": False,
                "user_message": "",
                "answer": "Invalid request. Please send a JSON body with a 'message' field.",
                "matched_question": None,
                "category": None,
                "confidence_score": 0.0,
                "suggested_questions": [],
                "response_type": "error",
                "error": "Missing or invalid JSON"
            }), 400

        message = data.get("message", "")
        if message is None:
            message = ""

        logger.info(f"Received message: {str(message)[:100]}")

        result = engine.process(message)

        status_code = 200 if result.get("success") else 400
        return jsonify(result), status_code

    except Exception as e:
        logger.exception("Error processing chat request")
        return jsonify({
            "success": False,
            "user_message": "",
            "answer": "An unexpected error occurred while processing your request. Please try again.",
            "matched_question": None,
            "category": None,
            "confidence_score": 0.0,
            "suggested_questions": [
                "How can I track my order?",
                "What is your return policy?"
            ],
            "response_type": "error",
            "error": "Internal server error"
        }), 500


@app.route("/api/faqs", methods=["GET"])
def get_faqs():
    """Return summary of all FAQs or filtered by category."""
    if engine is None:
        return jsonify({"success": False, "error": "Engine not available"}), 503

    try:
        category = request.args.get("category", None)
        if category:
            faqs = engine.get_faqs_by_category(category)
        else:
            faqs = engine.get_faqs_summary()

        return jsonify({
            "success": True,
            "count": len(faqs),
            "faqs": faqs
        }), 200
    except Exception as e:
        logger.exception("Error fetching FAQs")
        return jsonify({"success": False, "error": "Failed to retrieve FAQs"}), 500


@app.route("/api/categories", methods=["GET"])
def get_categories():
    """Return list of FAQ categories."""
    if engine is None:
        return jsonify({"success": False, "error": "Engine not available"}), 503

    try:
        categories = engine.get_categories()
        return jsonify({
            "success": True,
            "count": len(categories),
            "categories": categories
        }), 200
    except Exception as e:
        logger.exception("Error fetching categories")
        return jsonify({"success": False, "error": "Failed to retrieve categories"}), 500


@app.errorhandler(404)
def not_found(e):
    return jsonify({"success": False, "error": "Endpoint not found"}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"success": False, "error": "Method not allowed"}), 405


if __name__ == "__main__":
    print("=" * 60)
    print("  QueryMate AI - Smart Shopping Customer Support Chatbot")
    print("=" * 60)
    print(f"  Starting server at http://127.0.0.1:{PORT}")
    print("  Open this URL in your browser to use the chatbot.")
    print("  Press CTRL+C to stop the server.")
    print("=" * 60)
    app.run(host=HOST, port=PORT, debug=DEBUG)
