import logging
import os
from contextlib import asynccontextmanager

import joblib
import numpy as np
import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from prometheus_client import Counter, Histogram, CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import Response

from app import db

log = logging.getLogger("uvicorn.error")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")
bundle = joblib.load(os.getenv("MODEL_PATH", "model/model.joblib"))
pipeline = bundle["pipeline"]
task = bundle["task"]
n_features = len(bundle["feature_names"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.ensure_schema()
    yield


app = FastAPI(title="Churn ML API", version="1.1.0", lifespan=lifespan)
REQUESTS = Counter("ml_requests_total", "Successfully predicted and saved requests")
ERRORS = Counter("ml_errors_total", "Failed prediction requests including validation and storage")
DB_ERRORS = Counter("ml_db_errors_total", "Prediction storage failures")
LATENCY = Histogram("ml_latency_seconds", "Model inference duration in seconds")


class PredictIn(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    features: list[float] = Field(min_length=1)


class FeedbackIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prediction_id: int = Field(strict=True, ge=1, le=2147483647)
    true_label: int = Field(strict=True, ge=0, le=1, description="0 — malignant, 1 — benign")


class FeedbackOut(FeedbackIn):
    class_id: int
    is_correct: bool


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    if request.url.path == "/predict":
        ERRORS.inc()
    return await request_validation_exception_handler(request, exc)


@app.get("/health")
def health():
    try:
        db.check_connection()
    except psycopg.Error:
        raise HTTPException(503, "Database unavailable") from None
    return {"status": "ok", "model_version": MODEL_VERSION, "database": "ok"}


@app.get("/metadata")
def metadata():
    return {
        "task": task, "n_features": n_features,
        "feature_names": bundle["feature_names"],
        "variant": bundle.get("variant"), "version": MODEL_VERSION,
        "class_names": bundle.get("class_names", []),
    }


@app.post("/predict")
def predict(payload: PredictIn):
    if len(payload.features) != n_features:
        ERRORS.inc()
        raise HTTPException(422, f"Expected {n_features} features")
    x = np.asarray(payload.features, dtype=float).reshape(1, -1)
    try:
        with LATENCY.time():
            if task == "classification":
                proba = pipeline.predict_proba(x)[0]
                index = int(proba.argmax())
                label = pipeline.classes_[index]
                class_id = label.item() if hasattr(label, "item") else label
                result = {"class_id": class_id, "proba": proba.round(6).tolist()}
            else:
                result = {"prediction": round(float(pipeline.predict(x)[0]), 6)}
    except Exception:
        ERRORS.inc()
        log.exception("Model inference failed")
        raise HTTPException(500, "Model inference failed") from None
    try:
        prediction_id = db.save_prediction(payload.features, result)
    except psycopg.Error:
        ERRORS.inc()
        DB_ERRORS.inc()
        log.exception("Prediction storage failed")
        raise HTTPException(503, "Prediction could not be saved; retry later") from None
    REQUESTS.inc()
    return {"prediction_id": prediction_id, "model_version": MODEL_VERSION, **result}


@app.post("/feedback", response_model=FeedbackOut)
def feedback(payload: FeedbackIn):
    """Сохранить или исправить истинную метку уже выполненного прогноза."""
    try:
        class_id = db.save_feedback(payload.prediction_id, payload.true_label)
    except psycopg.Error:
        log.exception("Feedback storage failed")
        raise HTTPException(503, "Feedback could not be saved; retry later") from None
    if class_id is None:
        raise HTTPException(404, "Prediction not found")
    return FeedbackOut(
        prediction_id=payload.prediction_id, true_label=payload.true_label,
        class_id=class_id, is_correct=(class_id == payload.true_label),
    )


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})
