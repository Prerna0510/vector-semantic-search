import pandas as pd
from config import RAW_FAQ_PATH, PROCESSED_FAQ_PATH, PROCESSED_DATA_DIR

def load_raw_data():
    if not RAW_FAQ_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {RAW_FAQ_PATH}")
    df = pd.read_csv(RAW_FAQ_PATH)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Keep only necessary columns, rename to standard names
    # Expecting columns: id, title, text
    expected_cols = {"id", "text"}
    if not expected_cols.issubset(df.columns):
        raise ValueError(f"Dataset must contain at least columns: {expected_cols}, found: {df.columns.tolist()}")

    # Standardize column names
    df = df.copy()
    df = df[["id", "title", "text"]] if "title" in df.columns else df[["id", "text"]]

    # Drop rows with missing text
    df["text"] = df["text"].astype(str)
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]

    # Reset index
    df = df.reset_index(drop=True)
    return df

def save_processed_data(df: pd.DataFrame):
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_FAQ_PATH, index=False)
    print(f"Processed data saved to: {PROCESSED_FAQ_PATH}")

def main():
    print(f"Loading raw data from: {RAW_FAQ_PATH}")
    df_raw = load_raw_data()
    print(f"Raw shape: {df_raw.shape}")

    df_clean = clean_data(df_raw)
    print(f"Cleaned shape: {df_clean.shape}")

    save_processed_data(df_clean)

if __name__ == "__main__":
    main()
