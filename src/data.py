
import os
import re
import json
import pandas as pd
from collections import Counter

from sklearn.datasets import fetch_20newsgroups

CATEGORIES = ['comp.graphics', 'rec.sport.hockey', 'sci.med', 'talk.politics.misc']
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
PROCESSED_CSV = os.path.join(DATA_DIR, "processed.csv")

def clean_text(s: str) -> str:
    s = s or ""
    s = s.lower()
    # Remove email headers and quoted lines quickly
    s = re.sub(r'(^|\n)>(.*)', ' ', s)
    s = re.sub(r'from:.*|subject:.*|organization:.*|writes:.*', ' ', s, flags=re.IGNORECASE)
    # Strip URLs and non-letters
    s = re.sub(r'http\S+|www\.\S+', ' ', s)
    s = re.sub(r'[^a-z\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Downloading 20 Newsgroups subset...")
    dataset = fetch_20newsgroups(subset='all', categories=CATEGORIES, remove=('headers','quotes','footers'))
    texts = dataset.data
    labels = dataset.target
    target_names = dataset.target_names

    df = pd.DataFrame({"text": texts, "label_id": labels})
    df["label"] = df["label_id"].apply(lambda i: target_names[i])
    df["text_clean"] = df["text"].apply(clean_text)

    # Basic EDA
    by_label = df["label"].value_counts().to_dict()
    print("Samples per category:", json.dumps(by_label, indent=2))

    # Count top words in cleaned text (very rough)
    def top_words(series, n=20):
        c = Counter()
        for s in series:
            c.update(s.split())
        return c.most_common(n)

    top = top_words(df["text_clean"], n=25)
    print("Top 25 words (rough, stopwords not removed):", top)

    df.to_csv(PROCESSED_CSV, index=False, encoding="utf-8")
    print(f"Wrote {PROCESSED_CSV} with {len(df)} rows.")

if __name__ == "__main__":
    main()
