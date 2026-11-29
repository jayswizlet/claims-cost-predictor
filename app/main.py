"""
Serve the trained model over HTTP.

    uvicorn app.main:app --reload --port 8000
"""

import joblib
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pathlib import Path

from app.schemas import MemberFeatures, PredictionResponse
from config import HIGH_COST_THRESHOLD_USD

MODEL_PATH = Path("model.joblib")
DECISION_THRESHOLD = 0.15  # keep in sync with evaluate.CHOSEN_THRESHOLD

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup, refusing to boot if it is missing."""
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"{MODEL_PATH} not found. Run `python train.py` before starting the API.")
    model = joblib.load(MODEL_PATH)
    yield
    model = None


app = FastAPI(
    title="Claims Risk API",
    description="Predicts whether a member is likely to exceed the plan-paid threshold.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    """Liveness check for Render: cheap, and reports whether the model actually loaded."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: MemberFeatures):
    """Score one member against the decision threshold."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    # Cross-field sanity checks live in MemberFeatures, so anything reaching
    # here is already valid. Hand the pipeline the row exactly as received.
    row = pd.DataFrame([features.model_dump()])
    probability = float(model.predict_proba(row)[0, 1])

    return PredictionResponse(
        is_high_cost=probability >= DECISION_THRESHOLD,
        probability=round(probability, 4),
        threshold_dollars=HIGH_COST_THRESHOLD_USD,
    )
