from pathlib import Path
import zipfile
import pandas as pd
from huggingface_hub import hf_hub_download


def main() -> None:
    out_path = Path("dataset/raw_financial_phrasebank.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    local_zip = hf_hub_download(
        repo_id="takala/financial_phrasebank",
        filename="data/FinancialPhraseBank-v1.0.zip",
        repo_type="dataset",
    )

    extract_dir = Path("dataset/_extracted")
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(local_zip, "r") as zf:
        zf.extractall(extract_dir)

    target_txt = next(extract_dir.rglob("*50Agree*.txt"))
    rows = []
    for line in target_txt.read_text(encoding="latin-1").splitlines():
        if "@" in line:
            sentence, sentiment = line.rsplit("@", 1)
            rows.append({
                "text": sentence.strip(),
                "sentiment": sentiment.strip().capitalize(),
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"Extracted {target_txt.name} -> Saved {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()