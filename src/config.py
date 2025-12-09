import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Files
RAW_FAQ_PATH = RAW_DATA_DIR / "faq_dataset.csv"
PROCESSED_FAQ_PATH = PROCESSED_DATA_DIR / "faq_processed.csv"

# Vector DB config
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "faq_semantic_search"
