from fastapi import FastAPI
from chatbot import chatbot

app = FastAPI()

@app.get("/ask")
def ask(question: str):
    return {"answer": chatbot(question)}