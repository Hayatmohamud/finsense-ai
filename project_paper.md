# FinSense AI: Financial News Sentiment Classification Using NLP and Machine Learning

**Author:** Hayat Mohamud  
**Course:** NLP for Machine Learning Bootcamp — Final Project  

---

## 1. Problem Statement and Motivation

Financial news articles, press releases, and market briefs carry time-sensitive information about corporate earnings, expansions, restructuring, and macroeconomic shifts. Reading and categorizing thousands of financial statements manually is slow and prone to human inconsistency. Automating sentiment classification into **Positive**, **Negative**, and **Neutral** helps analysts, researchers, and students filter large text streams into structured signals more quickly.

While automated sentiment screening supports faster exploratory analysis of financial text, it is not a standalone market oracle. Financial headlines frequently combine mixed signals—such as a decline in one region paired with growth elsewhere—or report factual corporate events without explicit emotional polarity. Building a transparent, reproducible baseline pipeline establishes clear benchmarks and exposes where lexical feature models succeed or struggle.

---

## 2. Dataset and Preprocessing

### Dataset Source and Structure

This project uses the **Financial PhraseBank** dataset (`sentences_50agree` configuration), hosted on Hugging Face (`takala/financial_phrasebank`) under the **CC BY-NC-SA 3.0** license for non-commercial educational use, originally introduced by Malo et al. (2014). The dataset contains **4,846** English financial sentences paired with three sentiment labels: `Positive`, `Negative`, and `Neutral`.

### Exploration, Cleaning, and Leakage Prevention

Before modeling, the raw dataset was explored and cleaned in code (`src/data_exploration.py` and `src/preprocess.py`):

- **Text & Label Cleaning:** Removed leftover HTML tags/entities, normalized extra whitespace, validated label names (`Positive`, `Negative`, `Neutral`), and filtered out empty/missing entries.
- **Deduplication Before Splitting:** Duplicate texts were removed **before** splitting into train and test sets (`80%` train = `3,870` sentences; `20%` stratified test = `968` sentences) so identical sentences could never appear in both sets and inflate test scores.
- **Class Imbalance:** The dataset is skewed toward `Neutral` sentences (`575` in the test split), followed by `Positive` (`272` in the test split) and `Negative` (`121` in the test split). Because class frequencies are uneven, overall accuracy alone can overstate performance on minority sentiment classes.

### Preprocessing Comparison & Vectorization

To avoid test leakage, `TfidfVectorizer` (`min_df=2`, `sublinear_tf=True`) was fit strictly on the training data inside scikit-learn pipelines. In preprocessing experiments comparing unigrams (`ngram_range=(1, 1)`) against unigrams plus bigrams (`ngram_range=(1, 2)`), unigram features (`(1, 1)`) achieved stronger generalization on this dataset without inflating feature sparsity on short financial sentences.

---

## 3. Approaches

Three distinct supervised text classification approaches were trained on the **exact same** stratified train/test split and tuned on the training set using 5-fold cross-validation (`scoring="f1_macro"`):

1. **TF-IDF + Linear Support Vector Machine (`LinearSVC`):** Learns maximum-margin linear decision boundaries in high-dimensional TF-IDF space, which is well-suited to sparse text features and multi-class one-vs-rest separation.
2. **TF-IDF + Logistic Regression:** Fits regularized linear log-odds models with interpretable feature weights and optional class weighting, serving as a strong probabilistic linear baseline.
3. **TF-IDF + Multinomial Naive Bayes:** Computes class-conditional token likelihoods assuming conditional feature independence; fast to train on word frequencies but less flexible when correlated financial terms co-occur.

---

## 4. Results and Discussion

### Model Comparison

| Approach | CV Macro F1 | Test Accuracy | Test Macro F1 | F1 (Negative) | F1 (Neutral) | F1 (Positive) |
| --- | --- | --- | --- | --- | --- | --- |
| **TF-IDF + Linear SVC** | **0.7374** | **0.7531** | **0.7086** | **0.6721** | **0.8202** | 0.6335 |
| TF-IDF + Logistic Regression | 0.7262 | 0.7428 | 0.7026 | 0.6614 | 0.8097 | **0.6365** |
| TF-IDF + Multinomial Naive Bayes | 0.6499 | 0.7149 | 0.6320 | 0.5673 | 0.8078 | 0.5210 |

### Why TF-IDF + Linear SVC Won

Following the project's selection rule (**highest Test Macro F1-score**), **TF-IDF + Linear SVC** is selected as the best model (`Test Macro F1 = 0.7086`, `CV Macro F1 = 0.7374`, `Test Accuracy = 0.7531`). Macro F1 gives equal weight (`1/3` each) to `Negative`, `Neutral`, and `Positive`, preventing the majority `Neutral` class from dominating model selection.

On the `968`-item test set, the confusion matrix for **TF-IDF + Linear SVC** (rows = actual `[Negative, Neutral, Positive]`, columns = predicted `[Negative, Neutral, Positive]`) is:

- **Negative (support = 121):** `82` true negatives, `29` predicted `Neutral`, `10` predicted `Positive` (`Precision = 0.6667`, `Recall = 0.6777`, `F1 = 0.6721`).
- **Neutral (support = 575):** `26` predicted `Negative`, `488` true neutrals, `61` predicted `Positive` (`Precision = 0.7935`, `Recall = 0.8487`, `F1 = 0.8202`).
- **Positive (support = 272):** `15` predicted `Negative`, `98` predicted `Neutral`, `159` true positives (`Precision = 0.6913`, `Recall = 0.5846`, `F1 = 0.6335`).

While Logistic Regression edged out Linear SVC slightly on `Positive` F1 (`0.6365` vs. `0.6335`), Linear SVC achieved higher overall accuracy (`+1.03` percentage points), higher `Negative` F1 (`+0.0107`), higher `Neutral` F1 (`+0.0105`), and higher Test Macro F1 (`+0.0060`). Only the winning model and its fitted pipeline were saved to `models/best_model.joblib`.

---

## 5. Error Analysis and Examples

### Mistake Patterns in the Test Set

Out of `968` test sentences, **TF-IDF + Linear SVC** misclassified `239` items (`75.31%` accuracy). Reviewing the logged test errors reveals two recurring failure patterns:

1. **Growth or Expansion Sentences Labeled `Neutral`:** Several `Positive` business-growth statements were predicted as `Neutral`—for example, reporting expansion into new countries or customer bases (*"this new representation extends comptel 's global presence to a total of 18 countries..."* and *"in the asia-pacific region , visa wave is available in malaysia..."*) or traffic growth (*"european traffic grew nearly 30 % ."*). Because neutral corporate announcements often mention locations, operations, or routine updates, the classifier leans toward `Neutral` when growth phrasing is subtle or matter-of-fact.
2. **Mixed or Index-Comparison Sentences Labeled `Negative`:** Some `Neutral` sentences containing a directional decline word alongside contrasting context were predicted as `Negative`—such as *"sales fell abroad but increased in finland ."* or market snapshots where one stock dipped (*"outokumpu declined 2.74 pct..."*) while broader indices rose. Bag-of-words features can trigger on `"fell"` or `"declined"` without capturing contrasting clauses or balanced overall context.

### Sanity Checks on Unseen Sentences

Running the saved `best_model.joblib` pipeline on three newly written sentences produced accurate, sensible classifications:

- **Input:** *"Quarterly revenue rose 18% year-over-year and operating margins expanded strongly."* → **Prediction:** `Positive`
- **Input:** *"The company warned of wider net losses and cut its full-year earnings guidance."* → **Prediction:** `Negative`
- **Input:** *"The board scheduled its annual general meeting for next Thursday in Helsinki."* → **Prediction:** `Neutral`

---

## 6. Limitations and Lessons Learned

- **Context and Nuance Limitations:** TF-IDF + Linear SVC relies on lexical n-gram statistics rather than deep contextual semantics, making it vulnerable to subtle positive expansion phrasing, contrasting clauses (*"fell ... but increased"*), and domain-specific financial nuance (`Positive` recall is `0.5846`, meaning `113` of `272` positive test sentences were missed).
- **Data Scope & Shift:** The model was trained on English sentences from Financial PhraseBank (`sentences_50agree`), which reflects historical financial reporting conventions and may not generalize without retraining to social media slang, earnings call transcripts, or non-English financial news.
- **Practical Engineering Lessons:** Removing duplicates *before* splitting and fitting vectorizers *inside* the training pipeline prevented subtle data leakage, while evaluating per-class precision, recall, and Macro F1 highlighted class-level trade-offs that aggregate accuracy alone would obscure. In future iterations, adding contextual embeddings or fine-tuned transformer models—alongside threshold or class-weight tuning—could improve `Positive` and `Negative` recall.