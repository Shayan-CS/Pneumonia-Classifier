"""
FastAPI application: chest X-ray pneumonia classification (NORMAL vs PNEUMONIA).

Run locally: uvicorn main:app --reload --host 0.0.0.0 --port 8000
Web UI: http://localhost:8000/demo
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, List

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import UnidentifiedImageError

from app.inference import PneumoniaModel, is_allowed_image_content_type

API_VERSION = "1.0.0"
START_MONOTONIC = time.monotonic()
START_TIME = time.time()

MODEL_PATH = os.environ.get("MODEL_PATH", "")
_model_impl: PneumoniaModel | None = None


def get_model() -> PneumoniaModel:
    global _model_impl
    if _model_impl is None:
        path = MODEL_PATH or None
        _model_impl = PneumoniaModel(model_path=path if path else None)
    return _model_impl


def iso_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_predict_payload(pred, ts: str | None = None) -> dict[str, Any]:
    ts = ts or iso_timestamp()
    return {
        "label": pred.label,
        "confidence": round(float(pred.confidence), 4),
        "scores": {k: round(float(v), 6) for k, v in pred.scores.items()},
        "timestamp": ts,
    }


app = FastAPI(
    title="Pneumonia Classifier API",
    description="Binary classification of chest X-rays (NORMAL vs PNEUMONIA) using ResNet18.",
    version=API_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


@app.get("/")
async def api_home() -> dict[str, str]:
    return {"message": "🫁 Pneumonia Classifier API"}


@app.get("/demo", response_class=HTMLResponse)
async def demo_ui(request: Request) -> Any:
    """Interactive web UI for uploads and predictions."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/v1")
async def api_v1_root() -> dict[str, Any]:
    return {
        "version": API_VERSION,
        "endpoints": [
            "/api/v1/health",
            "/api/v1/model-info",
            "/api/v1/stats",
            "/api/v1/predict",
            "/api/v1/batch-predict",
        ],
    }


@app.get("/api/v1/health")
async def health() -> dict[str, Any]:
    m = get_model()
    return {
        "status": "healthy",
        "model_loaded": m.model_loaded,
        "timestamp": iso_timestamp(),
    }


@app.get("/api/v1/model-info")
async def model_info() -> dict[str, Any]:
    return {
        "name": "ResNet18 Pneumonia Classifier",
        "input_size": [224, 224],
        "num_classes": 2,
        "classes": ["NORMAL", "PNEUMONIA"],
    }


@app.get("/api/v1/stats")
async def stats() -> dict[str, Any]:
    uptime_sec = time.monotonic() - START_MONOTONIC
    return {
        "version": API_VERSION,
        "uptime": round(uptime_sec, 3),
        "endpoints": [
            "GET /api/v1/health",
            "GET /api/v1/model-info",
            "GET /api/v1/stats",
            "POST /api/v1/predict",
            "POST /api/v1/batch-predict",
        ],
    }


async def _read_upload(file: UploadFile) -> bytes:
    return await file.read()


def _predict_from_upload(body: bytes, content_type: str | None) -> Any:
    if not is_allowed_image_content_type(content_type):
        raise HTTPException(status_code=400, detail="File must be an image (e.g. PNG or JPEG).")
    try:
        return get_model().predict_bytes(body)
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}") from e


@app.post("/api/v1/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    body = await _read_upload(file)
    pred = _predict_from_upload(body, file.content_type)
    return json_predict_payload(pred)


@app.post("/api/v1/batch-predict")
async def batch_predict(files: List[UploadFile] = File(...)) -> dict[str, Any]:
    if len(files) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 images per batch.")

    results: list[dict[str, Any]] = []
    for f in files:
        body = await f.read()
        pred = _predict_from_upload(body, f.content_type)
        results.append({"filename": f.filename, **json_predict_payload(pred)})

    return {"total": len(files), "processed": len(results), "results": results}


# Legacy path for older clients / docs (optional alias)
@app.post("/predict")
async def predict_legacy(file: UploadFile = File(...)) -> dict[str, Any]:
    return await predict(file)
