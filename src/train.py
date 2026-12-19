from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocess import preprocess_text_for_tfidf, run_preprocessing

SANITY_TEXTS = [
    "Quarterly revenue rose 18% year-over-year and operating margins expanded strongly.",
    "The company warned of wider net losses and cut its full-year earnings guidance.",
    "The board scheduled its annual general meeting for next Thursday in Helsinki.",
]


def main() -> None:
    clean_path = Path("dataset/clean_financial_phrasebank.csv")
    if not clean_path.exists():
        df = run_preprocessing()
    else:
        df = pd.read_csv(clean_path)

    X_raw = df["text"].apply(lambda t: preprocess_text_for_tfidf(t, remove_stops=False))
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. Preprocessing comparison on Logistic Regression (unigrams vs unigrams+bigrams)
    prep_results = []
    for ngram_cfg in [(1, 1), (1, 2)]:
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=ngram_cfg, min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        prep_results.append({
            "ngram_range": str(ngram_cfg),
            "test_accuracy": round(accuracy_score(y_test, preds), 4),
            "test_macro_f1": round(f1_score(y_test, preds, average="macro"), 4),
        })

    prep_df = pd.DataFrame(prep_results).sort_values("test_macro_f1", ascending=False)
    best_ngram = eval(prep_df.iloc[0]["ngram_range"])
    print("Preprocessing Comparison (Unigrams vs Unigrams+Bigrams):\n", prep_df.to_string(index=False))

    # 2. Train & tune 3 distinct approaches on training set only (using best ngram_range)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "TF-IDF + Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"clf__C": [0.5, 1.0, 2.0, 5.0], "clf__class_weight": [None, "balanced"]},
        ),
        "TF-IDF + Multinomial Naive Bayes": (
            MultinomialNB(),
            {"clf__alpha": [0.1, 0.5, 1.0, 2.0]},
        ),
        "TF-IDF + Linear SVC": (
            LinearSVC(random_state=42),
            {"clf__C": [0.25, 0.5, 1.0, 2.0], "clf__class_weight": [None, "balanced"]},
        ),
    }

    comparison_rows = []
    fitted_pipelines = {}

    for name, (estimator, param_grid) in candidates.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=best_ngram, min_df=2, sublinear_tf=True)),
            ("clf", estimator),
        ])
        grid = GridSearchCV(pipe, param_grid=param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        grid.fit(X_train, y_train)

        best_pipe = grid.best_estimator_
        fitted_pipelines[name] = best_pipe

        test_preds = best_pipe.predict(X_test)
        acc = accuracy_score(y_test, test_preds)
        macro_f1 = f1_score(y_test, test_preds, average="macro")
        per_class_f1 = f1_score(y_test, test_preds, average=None, labels=["Negative", "Neutral", "Positive"])

        comparison_rows.append({
            "Approach": name,
            "CV Macro F1": round(grid.best_score_, 4),
            "Test Accuracy": round(acc, 4),
            "Test Macro F1": round(macro_f1, 4),
            "F1 (Negative)": round(per_class_f1[0], 4),
            "F1 (Neutral)": round(per_class_f1[1], 4),
            "F1 (Positive)": round(per_class_f1[2], 4),
            "Best Params": str(grid.best_params_),
        })

    comp_df = pd.DataFrame(comparison_rows).sort_values("Test Macro F1", ascending=False)
    Path("results").mkdir(parents=True, exist_ok=True)
    comp_df.to_csv("results/comparison_table.csv", index=False)

    print("\n=== Model Comparison Table ===")
    print(comp_df.to_string(index=False))

    # 3. Select & save ONLY the winning model
    winner_name = comp_df.iloc[0]["Approach"]
    winner_pipeline = fitted_pipelines[winner_name]
    Path("models").mkdir(parents=True, exist_ok=True)
    model_path = Path("models/best_model.joblib")
    joblib.dump({"model_name": winner_name, "pipeline": winner_pipeline}, model_path)
    print(f"\nWinner selected by Test Macro F1: {winner_name} -> saved to {model_path}")

    # 4. Detailed evaluation, error analysis (5+ mistakes), and sanity checks
    winner_preds = winner_pipeline.predict(X_test)
    labels_order = ["Negative", "Neutral", "Positive"]
    cm = confusion_matrix(y_test, winner_preds, labels=labels_order)
    cls_report = classification_report(y_test, winner_preds, labels=labels_order, digits=4)

    mistakes = []
    for text_val, true_lbl, pred_lbl in zip(X_test, y_test, winner_preds):
        if true_lbl != pred_lbl:
            mistakes.append((text_val, true_lbl, pred_lbl))

    sanity_preds = winner_pipeline.predict([
        preprocess_text_for_tfidf(t, remove_stops=False) for t in SANITY_TEXTS
    ])

    report_lines = [
        f"Best Model: {winner_name}",
        "\nConfusion Matrix [Negative, Neutral, Positive]:",
        str(cm),
        "\nClassification Report:",
        cls_report,
        f"\nError Analysis (Showing up to 8 of {len(mistakes)} misclassified test items):",
    ]
    for idx, (txt, actual, pred) in enumerate(mistakes[:8], start=1):
        report_lines.append(f"{idx}. Actual={actual} | Predicted={pred} | Text=\"{txt}\"")

    report_lines.append("\nSanity Checks on New Unseen Sentences:")
    for raw_t, pred_lbl in zip(SANITY_TEXTS, sanity_preds):
        report_lines.append(f"- [{pred_lbl}] {raw_t}")

    report_text = "\n".join(report_lines)
    Path("results/evaluation_report.txt").write_text(report_text, encoding="utf-8")
    print("\nSaved detailed evaluation report to results/evaluation_report.txt")


if __name__ == "__main__":
    main()