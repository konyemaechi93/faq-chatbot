# HomeTrust App FAQ Chatbot

An FAQ chatbot that matches a user's question to the closest FAQ using TF-IDF and cosine similarity.

## How to run
1. pip install -r requirements.txt
2. uvicorn main:app --reload
3. Open http://127.0.0.1:8000/docs

## How to use the API
GET /ask?question=how can i pay

Returns: {"answer": "..."}

## Limitations
Matches words, not meaning. Unusual phrasings may fail.
