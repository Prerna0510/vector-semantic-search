import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb

from config import (
    PROCESSED_FAQ_PATH,
    CHROMA_DB_DIR,
    COLLECTION_NAME,
)


def load_processed_data():
    if not PROCESSED_FAQ_PATH.exists():
        raise FileNotFoundError(f"Processed dataset not found at: {PROCESSED_FAQ_PATH}")
    df = pd.read_csv(PROCESSED_FAQ_PATH)
    return df


def get_embedding_model():
    # Small, fast, good quality
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model


def get_collection(clear_existing: bool = True):
    # Ensure directory exists
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    if clear_existing:
        # Delete all existing documents so we can rebuild index safely
        try:
            collection.delete(where={})
            print(f"Cleared existing documents from collection: {COLLECTION_NAME}")
        except Exception as e:
            print(f"Warning while clearing collection: {e}")

    return collection


def build_index():
    print(f"Loading processed data from: {PROCESSED_FAQ_PATH}")
    df = load_processed_data()
    print(f"Processed data shape: {df.shape}")

    if "text" not in df.columns:
        raise ValueError(f"'text' column not found in processed dataset. Found columns: {df.columns.tolist()}")

    # Prepare documents
    documents = df["text"].astype(str).tolist()

    # Always generate safe unique IDs, ignore existing 'id' column to avoid NaN / duplicates
    ids = [f"doc_{i}" for i in range(len(documents))]

    # Optional metadata (title if available)
    metadatas = []
    if "title" in df.columns:
        titles = df["title"].astype(str).tolist()
        for i in range(len(documents)):
            metadatas.append({"title": titles[i]})
    else:
        for _ in range(len(documents)):
            metadatas.append({})

    print("Loading embedding model...")
    model = get_embedding_model()

    print("Computing embeddings...")
    embeddings = model.encode(documents, batch_size=32, show_progress_bar=True)

    print(f"Creating / loading Chroma collection: {COLLECTION_NAME}")
    collection = get_collection(clear_existing=True)

    print("Adding documents to Chroma collection...")
    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings.tolist(),
    )

    print("Indexing complete!")
    print(f"Total documents indexed: {len(documents)}")


def main():
    build_index()


if __name__ == "__main__":
    main()
