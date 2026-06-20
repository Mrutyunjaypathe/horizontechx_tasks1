from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from .nlp_engine import NLPEngine

app = FastAPI(title="AI-Powered FAQ Chatbot API")

# Initialize NLP Engine
nlp_engine = None

@app.on_event("startup")
async def startup_event():
    global nlp_engine
    print("Loading NLP model and dataset...")
    nlp_engine = NLPEngine()
    print("NLP model and dataset loaded successfully.")

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    matched_question: Optional[str]
    answer: str
    similarity_score: float

@app.get("/")
def read_root():
    return {"message": "Welcome to the AI-Powered FAQ Chatbot API"}

@app.post("/chat", response_model=QueryResponse)
def chat(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
        
    result = nlp_engine.get_best_match(request.query)
    
    return QueryResponse(
        matched_question=result["question"],
        answer=result["answer"],
        similarity_score=result["score"]
    )
