# QueryMate AI – Smart AI-Based Online Shopping Customer Support Chatbot

**Project Title:** Smart AI-Based Online Shopping Customer Support Chatbot  
**Domain:** Artificial Intelligence · Natural Language Processing · Machine Learning · Python · Web Development  

---

## What is QueryMate AI?

QueryMate AI is an intelligent customer support chatbot designed for online shopping websites. Customers can ask questions in natural language about orders, payments, delivery, returns, refunds, discounts, accounts and other shopping-related topics.

The chatbot understands the **meaning** of questions (not just keywords), identifies intent, retrieves relevant information from a structured FAQ knowledge base, and returns clear, helpful answers.

It is built as a complete, runnable college project suitable for:
- College project submission & viva
- Practical demonstration
- GitHub portfolio
- Resume project section

---

## Why This Project?

Traditional FAQ pages force users to search or browse long lists. QueryMate AI lets users ask questions the way they naturally speak and still receive accurate answers grounded in a curated knowledge base.

---

## Project Objectives

- Understand natural-language customer questions
- Detect intent (greeting, thanks, FAQ topic)
- Use NLP preprocessing (tokenization, stop-word removal, normalization)
- Match questions using **TF-IDF + Cosine Similarity** and optional **sentence embeddings**
- Retrieve answers from a JSON FAQ knowledge base (100+ entries)
- Provide confidence scores and related question suggestions
- Offer a professional, responsive web interface
- Run fully offline / locally without paid API keys

---

## How the Chatbot Works

```
User Question
    ↓
Input Validation
    ↓
Text Preprocessing (NLP)
    ↓
Intent Detection (Greeting / Thanks / FAQ)
    ↓
Semantic Similarity Search (TF-IDF + optional Embeddings)
    ↓
Confidence Evaluation
    ↓
Answer Generation + Related Suggestions
    ↓
JSON Response → Frontend
```

### Retrieval vs Generative AI

| Feature | Method Used |
|---------|-------------|
| Understanding questions | NLP + TF-IDF + Cosine Similarity |
| Optional stronger matching | Sentence-Transformers embeddings (all-MiniLM-L6-v2) |
| Answer generation | **Retrieval** from FAQ knowledge base (not free-form generation) |
| Greetings / Thanks | Rule-based detection |
| Fallback | Helpful message + suggestions when confidence is low |

The project **does not require** any paid cloud AI API. If the optional `sentence-transformers` package is not installed, the chatbot still works using TF-IDF matching.

---

## Technologies Used

| Layer | Technology |
|-------|------------|
| Frontend | HTML5, CSS3, JavaScript (Fetch API) |
| Backend | Python 3, Flask |
| NLP / ML | NLTK, Scikit-learn (TF-IDF, Cosine Similarity), NumPy |
| Optional Semantic | sentence-transformers |
| Data | JSON FAQ knowledge base |
| Testing | pytest |

---

## Project Folder Structure

```
QueryMate_AI/
├── app.py                 # Flask application & API endpoints
├── chatbot_engine.py      # Main chatbot orchestration engine
├── nlp_processor.py       # Text preprocessing utilities
├── faq_matcher.py         # TF-IDF + embedding FAQ matching
├── config.py              # Configuration & thresholds
├── faq.json               # 100+ FAQ knowledge base
├── requirements.txt       # Python dependencies
├── run.bat                # Easy Windows start script
├── README.md              # This file
├── .gitignore
├── templates/
│   └── index.html         # Chatbot UI
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── images/logo.svg
├── tests/
│   ├── test_chatbot.py    # Engine unit tests
│   └── test_api.py        # API integration tests
└── docs/
    ├── project_overview.md
    ├── system_architecture.md
    └── testing_report.md
```

---

## How to Run (Windows + VS Code)

### 1. Install Python

- Download Python 3.9+ from https://www.python.org/downloads/
- During installation, **check "Add Python to PATH"**

Verify:

```cmd
python --version
```

### 2. Open the Project in VS Code

1. Extract `QueryMate_AI_Final.zip`
2. Open VS Code
3. File → Open Folder → select the `QueryMate_AI` folder

### 3. Create a Virtual Environment

Open the integrated terminal in VS Code (`` Ctrl+` ``) and run:

```cmd
python -m venv venv
venv\Scripts\activate
```

You should see `(venv)` in the terminal prompt.

### 4. Install Dependencies

```cmd
pip install -r requirements.txt
```

> **Note:** `sentence-transformers` will download a small model (~80 MB) the first time the app runs. This is optional; the chatbot works without it using TF-IDF only. If installation is slow, you can temporarily remove `sentence-transformers` from `requirements.txt`.

### 5. Download NLTK Data (first run)

The app will try to download required NLTK data automatically. If needed, run:

```cmd
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### 6. Start the Application

```cmd
python app.py
```

Or double-click `run.bat`.

You should see:

```
QueryMate AI - Smart Shopping Customer Support Chatbot
Starting server at http://127.0.0.1:5000
```

### 7. Open in Browser

Open **Google Chrome** (or any browser) and go to:

```
http://127.0.0.1:5000
```

You can now chat with QueryMate AI!

---

## How to Test

With the virtual environment activated:

```cmd
pytest tests/ -v
```

Or run specific files:

```cmd
pytest tests/test_chatbot.py -v
pytest tests/test_api.py -v
```

---

## How to Add New FAQs

1. Open `faq.json`
2. Add a new object following this structure:

```json
{
  "id": "ORD011",
  "category": "Orders",
  "question": "Your main question?",
  "answer": "Detailed helpful answer...",
  "keywords": ["keyword1", "keyword2"],
  "alternatives": [
    "Another way to ask the same thing?",
    "Yet another variation?"
  ],
  "intent": "your_intent_name"
}
```

3. Restart the Flask server. The new FAQ is loaded automatically.

---

## How Question Matching Works

1. User message is normalized (lowercase, contractions expanded, cleaned).
2. A rich text representation of every FAQ (question + alternatives + keywords) is vectorized with **TF-IDF** (unigrams + bigrams).
3. Cosine similarity is computed between the user question and all FAQs.
4. If `sentence-transformers` is available, embedding similarity is also computed and combined with TF-IDF scores.
5. The highest-scoring FAQ above the confidence threshold is selected.
6. Related questions (next-best matches) are returned as suggestions.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `python` not recognized | Reinstall Python and tick "Add to PATH" |
| Module not found | Activate venv and run `pip install -r requirements.txt` |
| Port 5000 already in use | Change `PORT` in `config.py` or stop the other process |
| NLTK LookupError | Run the NLTK download command shown above |
| Blank page / CSS not loading | Hard refresh (Ctrl+F5) and ensure you opened `http://127.0.0.1:5000` |
| Slow first response | sentence-transformers is loading the model; subsequent responses are faster |
| Tests fail on import | Run tests from the project root with venv activated |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Chatbot web interface |
| GET | `/api/health` | Health check & stats |
| POST | `/api/chat` | Send a message, receive answer |
| GET | `/api/faqs` | List FAQs (optional `?category=Orders`) |
| GET | `/api/categories` | List FAQ categories |

### Example Chat Request

```json
POST /api/chat
Content-Type: application/json

{
  "message": "How can I track my order?"
}
```

### Example Response

```json
{
  "success": true,
  "user_message": "How can I track my order?",
  "answer": "To track your order: 1) Log in ...",
  "matched_question": "How can I track my order?",
  "category": "Orders",
  "confidence_score": 0.87,
  "suggested_questions": ["How do I check my order status?", "..."],
  "response_type": "faq_answer"
}
```

---

## Important Notes

- This is a **demonstration project**. Answers are based on sample policies stored in `faq.json`.
- The chatbot does **not** access real customer orders, payment records, or personal accounts.
- No paid API keys or cloud billing accounts are required.
- Suitable for offline evaluation and viva demonstration.

---

## License

This project is created for educational purposes (college submission & learning).

---

**Built with ❤️ for learning AI, NLP and full-stack development.**
