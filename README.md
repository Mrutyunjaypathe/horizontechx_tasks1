# AI-Powered FAQ Chatbot using NLP and Semantic Search

This project implements an AI-powered chatbot that uses Sentence Transformers and Cosine Similarity to find the most relevant answer to a user's question from a dataset of Frequently Asked Questions.

## Project Structure
- `backend/`: FastAPI application handling the NLP logic and REST API.
- `frontend/`: Streamlit application providing the chat interface.
- `data/`: Contains the dataset (e.g., `Mental_Health_FAQ.csv`).

## Prerequisites

1. Install Python 3.8+
2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Dataset

Currently, a dummy `Mental_Health_FAQ.csv` is provided in the `data` directory.
To use the full Kaggle dataset:
1. Download it from: [Mental Health FAQ for Chatbot](https://www.kaggle.com/datasets/narendrageek/mental-health-faq-for-chatbot/data)
2. Extract the downloaded archive.
3. Replace the `data/Mental_Health_FAQ.csv` file with the downloaded `Mental_Health_FAQ.csv` file.

## Running the Application

You need to run both the backend API and the frontend Streamlit app.

### 1. Start the Backend API

Open a terminal in the project root directory and run:

```bash
python -m uvicorn backend.main:app --reload
```

The API will start at `http://127.0.0.1:8000`. You can test it by going to `http://127.0.0.1:8000/docs`.

### 2. Start the Frontend App

Open another terminal in the project root directory and run:

```bash
python -m streamlit run frontend/app.py
```

This will open the chatbot interface in your default web browser (typically at `http://localhost:8501`).

## How it Works

1. The **Backend** uses `sentence-transformers` (specifically `all-MiniLM-L6-v2`) to pre-compute embeddings for all questions in the dataset when it starts up.
2. When a user asks a question via the **Frontend**, the question is sent to the backend API.
3. The API encodes the user's question into an embedding.
4. It computes the **Cosine Similarity** between the user's query embedding and all the FAQ question embeddings.
5. It finds the highest similarity score. If it's above a certain threshold (default 0.5), it returns the corresponding answer. Otherwise, it returns a fallback message.
