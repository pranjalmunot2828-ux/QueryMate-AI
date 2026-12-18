"""
QueryMate AI - Configuration Settings
"""

import os

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# FAQ Knowledge Base path
FAQ_PATH = os.path.join(BASE_DIR, "faq.json")

# Confidence thresholds
CONFIDENCE_THRESHOLD = 0.35          # Minimum cosine similarity to accept a match
HIGH_CONFIDENCE_THRESHOLD = 0.55     # High confidence match
SUGGESTION_THRESHOLD = 0.25          # Threshold for related question suggestions

# NLP settings
MAX_SUGGESTIONS = 3
MAX_INPUT_LENGTH = 500

# Flask settings
DEBUG = True
HOST = "0.0.0.0"
PORT = 5000

# Response types
RESPONSE_TYPES = {
    "faq": "faq_answer",
    "greeting": "greeting",
    "thanks": "thanks",
    "fallback": "fallback",
    "clarification": "clarification"
}

# Greeting patterns
GREETING_PATTERNS = [
    "hi", "hello", "hey", "good morning", "good afternoon",
    "good evening", "howdy", "hola", "greetings", "namaste"
]

THANKS_PATTERNS = [
    "thank", "thanks", "thank you", "thx", "appreciate",
    "grateful", "thanks a lot", "thankyou"
]

# Fallback messages
FALLBACK_MESSAGE = (
    "I'm sorry, I don't have enough information to answer that question accurately. "
    "Please try rephrasing your question or contact our customer support team for further assistance. "
    "You can also browse the FAQ categories in the sidebar for common topics."
)

GREETING_RESPONSES = [
    "Hello! Welcome to QueryMate AI. How can I help you with your shopping queries today?",
    "Hi there! I'm QueryMate, your shopping assistant. What can I do for you?",
    "Hey! Ready to help with orders, payments, returns, and more. What's on your mind?"
]

THANKS_RESPONSES = [
    "You're welcome! Happy to help. Is there anything else you'd like to know?",
    "Glad I could assist! Feel free to ask if you have more questions.",
    "My pleasure! Let me know if you need help with anything else."
]
