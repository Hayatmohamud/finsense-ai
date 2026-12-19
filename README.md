# FinSense AI: Financial News Sentiment Classification Using NLP and Machine Learning

**Author:** Hayat Mohamud  
**Task Type:** Multi-Class Text Classification (`Positive`, `Negative`, `Neutral`)  
**Language:** English  

## Project Overview

FinSense AI classifies English financial sentences into **Positive**, **Negative**, and **Neutral** sentiment using TF-IDF vectorization and classical machine learning models. Manual review of high-volume financial headlines and earnings commentary is slow and inconsistent; FinSense AI provides a reproducible baseline pipeline for automated financial sentiment classification.

> **Disclaimer:** FinSense AI is an educational NLP project. It does not predict stock/market prices or provide financial or investment advice.

## Dataset Details

- **Dataset:** Financial PhraseBank (`sentences_50agree`)
- **Source:** https://huggingface.co/datasets/takala/financial_phrasebank
- **License:** CC BY-NC-SA 3.0 (https://creativecommons.org/licenses/by-nc-sa/3.0/)
- **Attribution:** Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts*.
- **Size & Split:** 4,846 raw sentences (4,838 unique non-empty rows after cleaning and deduplication), split 80% train (`3,870` rows) and 20% stratified test (`968` rows).
- **Columns:** `text` (input sentence) and `sentiment` (`Positive`, `Negative`, `Neutral`).

## Cleaning & Preprocessing

1. Stripped leftover HTML tags/entities and normalized extra whitespace (`src/preprocess.py`).
2. Normalized and validated sentiment labels (`Positive`, `Negative`, `Neutral`) and removed empty/missing texts.
3. Removed duplicate texts **before** train/test splitting to prevent data leakage across train and test sets.
4. Fit `TfidfVectorizer` strictly inside training folds/splits (`min_df=2`, `sublinear_tf=True`), preserving negation terms if stopword removal is toggled.

## Approaches Compared (Same Stratified Split)

All three approaches were tuned on the training set via 5-fold stratified cross-validation (`scoring="f1_macro"`) and evaluated on the held-out `968`-row test set:

| Approach | CV Macro F1 | Test Accuracy | Test Macro F1 | F1 (Negative) | F1 (Neutral) | F1 (Positive) |
| --- | --- | --- | --- | --- | --- | --- |
| **TF-IDF + Linear SVC** | **0.7374** | **0.7531** | **0.7086** | **0.6721** | **0.8202** | 0.6335 |
| TF-IDF + Logistic Regression | 0.7262 | 0.7428 | 0.7026 | 0.6614 | 0.8097 | **0.6365** |
| TF-IDF + Multinomial Naive Bayes | 0.6499 | 0.7149 | 0.6320 | 0.5673 | 0.8078 | 0.5210 |

### Model Selection Rule & Winner

- **Selection Rule:** Highest **Test Macro F1-score**, which weights `Negative`, `Neutral`, and `Positive` equally so performance on smaller classes (`Negative` and `Positive`) is not masked by the larger `Neutral` class.
- **Winning Model:** **TF-IDF + Linear SVC** (`Test Macro F1 = 0.7086`, `Test Accuracy = 0.7531`), saved with its fitted pipeline in `models/best_model.joblib`.

