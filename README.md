# Semantic Search Engine using Embeddings, ChromaDB, and FastAPI

This project implements a lightweight semantic search engine using SentenceTransformers for text embeddings, ChromaDB as a vector database, and FastAPI as a REST API service.  
It performs meaning-based search rather than keyword-based search by converting text into dense vector embeddings.

## Features

- Semantic search using SentenceTransformers embeddings
- Local vector storage using ChromaDB
- FastAPI endpoint for real-time semantic search
- Command-line (CLI) search tool
- Modular ingestion and indexing pipeline
- Clean and production-ready folder structure

## Architecture Overview

Raw CSV Dataset → ingest_data.py (cleaning) → embed_index.py (embeddings) → ChromaDB → app.py/search.py (querying)

## Project Structure

vector-semantic-search/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── ingest_data.py
│   ├── embed_index.py
│   ├── search.py
│   ├── app.py
│   ├── config.py
│   └── __init__.py
│
├── chroma_db/
├── requirements.txt
└── README.md

## Setup Instructions

### Create virtual environment (Windows)

python -m venv .venv
.\.venv\Scripts\activate.bat

### Install dependencies

pip install -r requirements.txt

## Step 1: Add Dataset

Place your CSV file at:

data/raw/faq_dataset.csv

Example:

id,title,text
1,What are embeddings?,"Embeddings are numerical vector representations..."
2,What is semantic search?,"Semantic search tries to understand meaning instead of keywords."

## Step 2: Run Ingestion

cd src
python ingest_data.py

## Step 3: Build Vector Index

python embed_index.py

## Step 4: CLI Search Tool

python search.py

## Step 5: Start FastAPI Server

uvicorn app:app --reload

Open:

- API docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## Example /search Request

{
  "query": "explain embeddings",
  "top_k": 3
}

## Technologies Used

| Component      | Technology           |
|----------------|----------------------|
| Embeddings     | SentenceTransformers |
| Vector DB      | ChromaDB             |
| API Framework  | FastAPI + Uvicorn    |
| Language       | Python 3.x           |
| Data Format    | CSV                  |

## Resume Bullet Points

- Built a semantic search engine using vector embeddings and ChromaDB.
- Developed a modular ETL pipeline for text preprocessing.
- Implemented a FastAPI microservice for semantic retrieval.
- Designed CLI and REST API interfaces for natural language queries.

## Contribution

Feel free to open issues or submit improvements.
