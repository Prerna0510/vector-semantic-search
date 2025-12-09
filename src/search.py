from sentence_transformers import SentenceTransformer
import chromadb

from config import CHROMA_DB_DIR, COLLECTION_NAME


# ---- Load once (faster) ----
print("Loading embedding model and Chroma collection...")

MODEL = SentenceTransformer("all-MiniLM-L6-v2")
CLIENT = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
COLLECTION = CLIENT.get_collection(name=COLLECTION_NAME)


def semantic_search(query: str, top_k: int = 1):
    # Get embedding for the query
    query_embedding = MODEL.encode([query])

    # Query Chroma - only top 1 result
    results = COLLECTION.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
    )

    return results


def pretty_print_results(query: str, results):
    print("\n" + "=" * 60)
    print(f"Query: {query}")
    print("=" * 60)

    ids_list = results.get("ids", [[]])[0]
    docs_list = results.get("documents", [[]])[0]
    metas_list = results.get("metadatas", [[]])[0]
    dists_list = results.get("distances", [[]])[0]

    if not ids_list:
        print("\n❌ No results found.")
        return

    # Take only the first (best) result
    doc_id = ids_list[0]
    doc = docs_list[0]
    meta = metas_list[0]
    dist = dists_list[0]

    title = meta.get("title") if isinstance(meta, dict) else None

    print(f"\nResult")
    print(f"ID: {doc_id}")
    if title:
        print(f"Title: {title}")
    print(f"Score (distance): {dist:.4f}")
    print(f"Text: {doc}")


def main():
    print("Semantic Search over FAQ dataset")
    print("Type your question (or 'exit' to quit).")

    while True:
        query = input("\nYour query: ").strip()
        if query.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        if not query:
            print("Please enter a non-empty query.")
            continue

        try:
            results = semantic_search(query, top_k=1)  # <--- only 1 result
            pretty_print_results(query, results)
        except Exception as e:
            print(f"Error during search: {e}")


if __name__ == "__main__":
    main()
