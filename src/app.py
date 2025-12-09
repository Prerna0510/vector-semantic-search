from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from sentence_transformers import SentenceTransformer
import chromadb

from config import CHROMA_DB_DIR, COLLECTION_NAME


# ---------- FastAPI app ----------
app = FastAPI(
    title="Semantic Search API",
    description="Simple semantic search over FAQ dataset using SentenceTransformers + ChromaDB",
    version="1.0.0",
)


# ---------- Request / Response models ----------
class SearchRequest(BaseModel):
    query: str
    top_k: int = 3


class SearchResult(BaseModel):
    id: str
    title: Optional[str] = None
    text: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]


# ---------- Load model & collection once on startup ----------
print("Loading embedding model and Chroma collection...")

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
collection = client.get_collection(name=COLLECTION_NAME)


def run_semantic_search(query: str, top_k: int = 3):
    # Encode query
    query_embedding = model.encode([query])

    # Query Chroma
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
    )

    ids_list = results.get("ids", [[]])[0]
    docs_list = results.get("documents", [[]])[0]
    metas_list = results.get("metadatas", [[]])[0]
    dists_list = results.get("distances", [[]])[0]

    search_results: List[SearchResult] = []

    for doc_id, doc, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
        title = meta.get("title") if isinstance(meta, dict) else None

        search_results.append(
            SearchResult(
                id=str(doc_id),
                title=title,
                text=doc,
                score=float(dist),
            )
        )

    return search_results


# ---------- Routes ----------
@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    results = run_semantic_search(request.query, top_k=request.top_k)

    return SearchResponse(
        query=request.query,
        results=results,
    )

@app.get("/")
def root():
    return {"message": "Semantic Search API is running. Go to /docs for Swagger UI."}