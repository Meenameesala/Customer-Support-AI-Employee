import json

from app import classify_ticket, answer_faq, escalate_query, support_agent


def test_classify_ticket_billing():
    result = classify_ticket("I need a refund for my annual subscription")
    assert result["category"] == "billing"
    assert result["confidence"] >= 0.5


def test_classify_ticket_technical():
    result = classify_ticket("The app crashes every time I upload a CSV file")
    assert result["category"] == "technical"
    assert result["confidence"] >= 0.5


def test_classify_ticket_access():
    result = classify_ticket("I cannot log in because my password reset email never arrived")
    assert result["category"] == "account_access"
    assert result["confidence"] >= 0.5


def test_answer_faq_uses_knowledge_base():
    result = answer_faq("How do I reset my password?")
    assert "password" in result["answer"].lower()
    assert result["grounded"] is True


def test_rag_rejects_low_confidence_query():
    result = answer_faq("What is the capital of France?")
    assert result["grounded"] is False
    assert "not enough information" in result["answer"].lower()


def test_escalate_query_explains_reason():
    reason = escalate_query("I need legal advice about our contract")
    assert "out of scope" in reason.lower() or "low confidence" in reason.lower()
    assert len(reason) > 20


def test_support_agent_returns_triage_and_faq_response():
    result = support_agent("I need help cancelling my annual plan")
    assert result["category"] == "billing"
    assert "billing" in result["response"].lower() or "refund" in result["response"].lower() or "plan" in result["response"].lower()
