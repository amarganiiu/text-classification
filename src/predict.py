
import sys
import os
import joblib

BASE = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH = os.path.join(BASE, "models", "best_model.joblib")

def main():
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py \"your text here\"")
        sys.exit(1)

    text = sys.argv[1]
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Train first: python src/train.py")
        sys.exit(1)

    pipe = joblib.load(MODEL_PATH)
    pred = pipe.predict([text])[0]
    probs = pipe.predict_proba([text])[0] if hasattr(pipe, "predict_proba") else None

    print(f"Prediction: {pred}")
    if probs is not None:
        # Show top 3
        classes = pipe.classes_
        top = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)[:3]
        print("Top-3 probabilities:")
        for cls, p in top:
            print(f"  {cls}: {p:.3f}")

if __name__ == "__main__":
    main()
