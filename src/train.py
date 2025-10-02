
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA_CSV = os.path.join(BASE, "data", "processed.csv")
MODELS_DIR = os.path.join(BASE, "models")
REPORTS_DIR = os.path.join(BASE, "reports")

RANDOM_STATE = 42

def load_data():
    if not os.path.exists(DATA_CSV):
        raise SystemExit("Data file not found. Run: python src/data.py")
    df = pd.read_csv(DATA_CSV)
    return df

def plot_confusion(cm, classes, out_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title('Confusion Matrix')
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.set_yticklabels(classes)

    thresh = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'), ha="center", va="center")

    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)

def evaluate(name, y_true, y_pred, target_names):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    report = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
    return {
        "name": name,
        "accuracy": acc,
        "precision_weighted": prec,
        "recall_weighted": rec,
        "f1_weighted": f1,
        "report_text": report
    }

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = load_data()
    X = df["text_clean"].fillna("")
    y = df["label"].astype(str)
    classes = sorted(y.unique().tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Pipelines with TF-IDF (bonus) + two classifiers
    models = [
        ("LogisticRegression", Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", max_features=50000)),
            ("clf", LogisticRegression(max_iter=200, random_state=RANDOM_STATE, n_jobs=None))
        ])),
        ("MultinomialNB", Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", max_features=50000)),
            ("clf", MultinomialNB())
        ]))
    ]

    results = []
    best = None
    best_score = -1
    for name, pipe in models:
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        res = evaluate(name, y_test, y_pred, classes)
        results.append(res)
        print(f"\n{name} results:")
        print(f"Accuracy: {res['accuracy']:.4f} | Precision_w: {res['precision_weighted']:.4f} | Recall_w: {res['recall_weighted']:.4f} | F1_w: {res['f1_weighted']:.4f}")
        print(res["report_text"])

        if res["accuracy"] > best_score:
            best_score = res["accuracy"]
            best = (name, pipe, y_pred)

    # Save reports
    metrics = {r["name"]: {k: v for k, v in r.items() if k != "report_text"} for r in results}
    with open(os.path.join(REPORTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Save detailed classification report of best
    best_name, best_pipe, best_pred = best
    with open(os.path.join(REPORTS_DIR, "classification_report.txt"), "w") as f:
        f.write([r for r in results if r["name"] == best_name][0]["report_text"])

    # Confusion matrix for best model
    cm = confusion_matrix(y_test, best_pred, labels=classes)
    plot_confusion(cm, classes, os.path.join(REPORTS_DIR, "confusion_matrix.png"))

    # Persist best model
    out_model = os.path.join(MODELS_DIR, "best_model.joblib")
    joblib.dump(best_pipe, out_model)
    print(f"\nSaved best model ({best_name}) to {out_model}")
    print("Saved metrics and confusion matrix under reports/.")

if __name__ == "__main__":
    main()
