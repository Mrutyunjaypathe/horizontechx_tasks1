import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os

class NLPEngine:
    def __init__(self, data_path="data/Mental_Health_FAQ.csv", model_name="all-MiniLM-L6-v2"):
        self.data_path = data_path
        self.model = SentenceTransformer(model_name)
        self.faq_data = None
        self.question_embeddings = None
        self.load_data()

    def load_data(self):
        # Determine the absolute path to the data
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        full_data_path = os.path.join(base_dir, self.data_path)
        
        if not os.path.exists(full_data_path):
            raise FileNotFoundError(f"Dataset not found at {full_data_path}")
            
        self.faq_data = pd.read_csv(full_data_path)
        
        # Ensure we have Questions and Answers columns
        if 'Questions' not in self.faq_data.columns or 'Answers' not in self.faq_data.columns:
            raise ValueError("Dataset must contain 'Questions' and 'Answers' columns.")
            
        # Clean data: drop NaNs
        self.faq_data.dropna(subset=['Questions', 'Answers'], inplace=True)
        self.faq_data.reset_index(drop=True, inplace=True)
        
        # Precompute embeddings for all questions
        questions = self.faq_data['Questions'].tolist()
        self.question_embeddings = self.model.encode(questions)

    def get_best_match(self, user_query, threshold=0.5):
        query_embedding = self.model.encode([user_query])
        
        # Compute cosine similarity
        similarities = cosine_similarity(query_embedding, self.question_embeddings)[0]
        
        # Find best match index
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        if best_score < threshold:
            return {
                "question": None,
                "answer": "I'm sorry, I couldn't find an answer to your question in my knowledge base. Could you please rephrase?",
                "score": float(best_score)
            }
            
        return {
            "question": self.faq_data.iloc[best_idx]['Questions'],
            "answer": self.faq_data.iloc[best_idx]['Answers'],
            "score": float(best_score)
        }
