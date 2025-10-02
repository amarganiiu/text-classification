
import os
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

BASE = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH = os.path.join(BASE, "models", "best_model.joblib")

app = FastAPI(title="Text Classification API", version="1.0.0")

class PredictIn(BaseModel):
    text: str

class PredictOut(BaseModel):
    label: str
    probabilities: dict

def get_model():
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError("Model not found. Train first: python src/train.py")
    return joblib.load(MODEL_PATH)

@app.post("/predict", response_model=PredictOut)
def predict(payload: PredictIn):
    pipe = get_model()
    pred = pipe.predict([payload.text])[0]

    # get class probabilities
    proba = pipe.predict_proba([payload.text])[0]
    classes = pipe.classes_

    # pair classes with probs, sort, and take top-3
    top3 = sorted(
        zip(classes, proba),
        key=lambda x: x[1],
        reverse=True
    )[:3]

    probs = {cls: round(float(p), 3) for cls, p in top3}

    return {"label": str(pred), "probabilities": probs}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.app:app", host="127.0.0.1", port=5000, reload=True)
