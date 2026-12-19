import re
from pathlib import Path
import pandas as pd
import nltk
from nltk.corpus import stopwords

NEGATIONS = {"no", "nor", "not", "never", "neither", "nowhere", "hardly", "scarcely", "barely"}
VALID_LABELS = {"Positive", "Negative", "Neutral"}


def clean_raw_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)          # Strip HTML tags if any
    text = re.sub(r"&[a-zA-Z]+;", " ", text)        # Strip HTML entities
    text = re.sub(r"\s+", " ", text).strip()        # Normalize whitespace
    return text


def normalize_label(label: str) -> str | None:
    if pd.isna(label):
        return None
    cleaned = str(label).strip().capitalize()
    return cleaned if cleaned in VALID_LABELS else None


def get_stopwords_keep_negations() -> set[str]:
    try:
        sw = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        sw = set(stopwords.words("english"))
    return sw - NEGATIONS


def preprocess_text_for_tfidf(text: str, remove_stops: bool = False) -> str:
    text = clean_raw_text(text).lower()
    if remove_stops:
        stops = get_stopwords_keep_negations()
        tokens = [tok for tok in text.split() if tok not in stops]
        return " ".join(tokens)
    return text


def run_preprocessing(
    input_path: Path = Path("dataset/raw_financial_phrasebank.csv"),
    output_path: Path = Path("dataset/clean_financial_phrasebank.csv"),
) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    df["text"] = df["text"].apply(clean_raw_text)
    df["sentiment"] = df["sentiment"].apply(normalize_label)

    df = df.dropna(subset=["text", "sentiment"])
    df = df[df["text"].str.len() > 0]

    # Remove duplicate texts BEFORE any train/test split to prevent leakage
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    print(f"Cleaned rows: {len(df)} (removed {before_dedup - len(df)} duplicate texts)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    run_preprocessing()