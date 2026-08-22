import json
import os
import re

from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_PATH = os.path.join(BASE_DIR, "knowledge_base.json")

app = Flask(__name__)


def load_knowledge_base():
    with open(KB_PATH, "r", encoding="utf-8") as source:
        return json.load(source)


KNOWLEDGE_BASE = load_knowledge_base()

CATEGORY_EXAMPLES = {
    "billing": [
        "refund for my annual subscription",
        "cancel my plan",
        "charged twice this month",
        "need invoice for my account",
        "update my billing information",
        "payment method failed",
        "I want to cancel my subscription",
        "I need a refund"
    ],
    "technical": [
        "the app crashes when I upload a csv file",
        "error on dashboard after login",
        "website is running slowly",
        "bug in export feature",
        "upload keeps failing",
        "technical issue with reports",
        "app is broken",
        "sync error"
    ],
    "account_access": [
        "forgot my password",
        "cannot log in to my account",
        "password reset email never arrived",
        "my account is locked",
        "reset password link expired",
        "login fails",
        "access denied",
        "I cannot sign in"
    ],
}


def build_model():
    texts = []
    labels = []
    for category, examples in CATEGORY_EXAMPLES.items():
        for example in examples:
            texts.append(example)
            labels.append(category)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000))
    ])
    pipeline.fit(texts, labels)
    return pipeline


MODEL = build_model()
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from", "how",
    "i", "if", "in", "is", "it", "me", "my", "of", "on", "or", "our", "that",
    "the", "their", "this", "to", "what", "when", "where", "why", "with", "you",
    "your", "can", "could", "should", "would", "about", "into", "out", "not", "have",
    "has", "had", "we", "us", "them", "they", "he", "she"
}


def normalize_text(text):
    return re.sub(r"[^a-z0-9\s]", " ", (text or "").lower()).strip()


def meaningful_tokens(text):
    return {token for token in normalize_text(text).split() if token and token not in STOP_WORDS}


def keyword_overlap(query, candidate):
    query_tokens = meaningful_tokens(query)
    candidate_tokens = meaningful_tokens(candidate)
    if not query_tokens or not candidate_tokens:
        return 0.0
    return len(query_tokens & candidate_tokens) / max(len(query_tokens), 1)


def classify_ticket(message):
    text = normalize_text(message)
    if not text:
        return {
            "category": "account_access",
            "confidence": 0.0,
            "reason": "Empty request"
        }

    predicted = MODEL.predict([text])[0]
    confidence = float(MODEL.predict_proba([text])[0].max())
    return {
        "category": predicted,
        "confidence": round(confidence, 3),
        "reason": "model classification"
    }


def answer_faq(message):
    text = normalize_text(message)
    if not text:
        return {
            "answer": "I couldn't find enough information in the support knowledge base for that request. Please add more detail or escalate this ticket to a human agent.",
            "grounded": False,
            "source": None,
            "confidence": 0.0,
        }

    best_match = None
    best_score = 0.0

    for item in KNOWLEDGE_BASE:
        question = item.get("question", "")
        answer = item.get("answer", "")
        score = keyword_overlap(text, question) + 0.25 * keyword_overlap(text, answer)
        if score > best_score:
            best_score = score
            best_match = item

    if best_match is None or best_score < 0.2:
        return {
            "answer": "The request has not enough information in the support knowledge base. Please provide more details or escalate to a human specialist.",
            "grounded": False,
            "source": None,
            "confidence": 0.0,
        }

    return {
        "answer": best_match["answer"],
        "grounded": True,
        "source": best_match["question"],
        "confidence": round(min(best_score * 3.8, 0.99), 3),
    }


def escalate_query(message):
    text = normalize_text(message)
    if not text:
        return "Escalated to a human: the message was empty and needs clarification."

    out_of_scope_terms = [
        "legal", "contract", "lawsuit", "tax", "employment", "medical", "hr", "safety", "fraud",
        "data breach", "compliance", "regulatory"
    ]
    if any(term in text for term in out_of_scope_terms):
        return "Escalated to a human: this request is out of scope for Tier-1 support because it requires legal, policy, or specialized review."

    faq_result = answer_faq(message)
    if not faq_result["grounded"]:
        return "Escalated to a human: low confidence and no matching support article was found. Please provide more details about the issue."

    return "Escalated to a human: the request is ambiguous and needs a specialist review."


def support_agent(message):
    ticket = classify_ticket(message)
    faq = answer_faq(message)

    if ticket["confidence"] < 0.45 and not faq["grounded"]:
        reason = escalate_query(message)
        return {
            "category": "unknown",
            "confidence": ticket["confidence"],
            "response": reason,
            "escalated": True,
            "reason": reason,
            "faq_grounded": faq["grounded"],
        }

    if faq["grounded"]:
        response = (
            f"Ticket category: {ticket['category']} | "
            f"Confidence: {ticket['confidence']:.2f}. "
            f"{faq['answer']}"
        )
        return {
            "category": ticket["category"],
            "confidence": ticket["confidence"],
            "response": response,
            "escalated": False,
            "reason": "FAQ matched the supported knowledge base.",
            "faq_grounded": True,
        }

    reason = escalate_query(message)
    response = (
        f"Ticket category: {ticket['category']} | "
        f"Confidence: {ticket['confidence']:.2f}. "
        f"{reason}"
    )
    return {
        "category": ticket["category"],
        "confidence": ticket["confidence"],
        "response": response,
        "escalated": True,
        "reason": reason,
        "faq_grounded": False,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or request.form or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Please provide a support message."}), 400

    result = support_agent(message)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
