# Customer Support AI Employee

This project contains a simple Flask-based support chatbot for a fictional SaaS product.

## Features
- Ticket classification into billing, technical, and account access categories
- FAQ support using retrieval over a small knowledge base
- Confidence-based escalation to a human with a visible reason
- Simple chat UI for end-to-end interaction

## Run locally
1. Create and activate a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Start the app: `python app.py`
4. Open http://localhost:5000 in a browser.

## Validation
Run the test suite with:

```bash
pytest -q
```
