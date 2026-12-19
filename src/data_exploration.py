from pathlib import Path
import pandas as pd


def main() -> None:
    data_path = Path("dataset/raw_financial_phrasebank.csv")
    df = pd.read_csv(data_path)

    print("=== Exploratory Data Analysis ===")
    print(f"Total rows: {len(df)}")
    print("Missing values per column:\n", df.isna().sum())

    empty_count = df["text"].fillna("").str.strip().eq("").sum()
    print(f"Empty/whitespace-only texts: {empty_count}")

    dup_exact = df.duplicated(subset=["text"]).sum()
    dup_text_label = df.duplicated(subset=["text", "sentiment"]).sum()
    print(f"Duplicate texts (any label): {dup_exact}")
    print(f"Exact duplicate (text, sentiment) pairs: {dup_text_label}")

    word_counts = df["text"].fillna("").astype(str).str.split().str.len()
    print("Word count summary:\n", word_counts.describe())

    print("\nClass distribution:")
    counts = df["sentiment"].value_counts(dropna=False)
    pcts = df["sentiment"].value_counts(normalize=True, dropna=False) * 100
    print(pd.DataFrame({"count": counts, "percent": pcts.round(2)}))


if __name__ == "__main__":
    main()