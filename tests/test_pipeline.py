# tests/test_pipeline.py
import os
import sys
import json
import joblib
import pandas as pd
from pathlib import Path

from src.app import app
from fastapi.testclient import TestClient

BASE = Path(__file__).resolve().parents[1]
DATA_CSV = BASE / "data" / "processed.csv"
MODEL_PATH = BASE / "models" / "best_model.joblib"
METRICS_JSON = BASE / "reports" / "metrics.json"
CONFUSION_PNG = BASE / "reports" / "confusion_matrix.png"

CLASSES = {"comp.graphics", "rec.sport.hockey", "sci.med", "talk.politics.misc"}

def _run(cmd: str):
    # Run a project command with the SAME Python used by pytest
    import subprocess, shlex
    parts = shlex.split(cmd)
    if parts[0] in ("python", "python3"):
        parts[0] = sys.executable
    print(f"Running: {' '.join(parts)}")
    res = subprocess.run(parts, cwd=str(BASE))
    assert res.returncode == 0, f"Command failed: {cmd}"

def test_data_exists_or_builds():
    if not DATA_CSV.exists():
        _run("python src/data.py")
    assert DATA_CSV.exists(), "processed.csv missing after data step"
    df = pd.read_csv(DATA_CSV)
    assert len(df) >= 3000, f"Too few rows: {len(df)}"
    assert {"text_clean", "label"}.issubset(df.columns), "Expected columns missing"

def test_training_artifacts():
    if not MODEL_PATH.exists() or not METRICS_JSON.exists():
        _run("python src/train.py")
    assert MODEL_PATH.exists(), "best_model.joblib missing"
    assert METRICS_JSON.exists(), "metrics.json missing"
    assert CONFUSION_PNG.exists(), "confusion_matrix.png missing"

    metrics = json.loads(METRICS_JSON.read_text())
    assert "LogisticRegression" in metrics and "MultinomialNB" in metrics
    for m in metrics.values():
        assert 0.0 <= m["accuracy"] <= 1.0

def test_model_predicts_on_samples():
    pipe = joblib.load(MODEL_PATH)
    samples = [
        "MRI scan shows abnormal tissue near spinal cord",
        "The goalie blocked the puck in overtime hockey game",
        "OpenGL rendering pipeline and GPU rasterization",
        "The senator proposed a new healthcare bill",
    ]
    preds = [pipe.predict([s])[0] for s in samples]
    for y in preds:
        assert y in CLASSES

def test_fastapi_endpoint_roundtrip():
    client = TestClient(app)
    resp = client.post("/predict", json={"text": "The match went to overtime after a late goal"})
    assert resp.status_code == 200
    data = resp.json()
    assert "label" in data and data["label"] in CLASSES
