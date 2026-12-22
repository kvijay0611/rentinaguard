import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.inference import InferenceError, RetinaGuardService
from app.models import DEFAULT_MODEL, load_checkpoint

if os.getenv("RETINAGUARD_DEVICE", "").lower() == "cpu":
    device = torch.device("cpu")
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
service = RetinaGuardService(device)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load(load_checkpoint)
    yield


app = FastAPI(
    title="RetinaGuard AI API",
    description=(
        "Diabetic retinopathy screening API. Upload a fundus image to receive a "
        "DR grade or an abstain decision, confidence, an other-abnormality flag, "
        "a recommendation, and a Grad-CAM overlay."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "name": "RetinaGuard AI API",
        "docs": "/docs",
        "health": "/api/health",
        "models": "/api/models",
        "predict": "/api/predict",
    }


@app.get("/api/health")
def health():
    loaded = [item["id"] for item in service.available_models() if item["loaded"]]
    return {
        "status": "ok" if loaded else "unavailable",
        "device": str(device),
        "default_model": DEFAULT_MODEL,
        "loaded_models": loaded,
        "load_errors": service.load_errors,
    }


@app.get("/api/models")
def list_models():
    return {
        "default_model": DEFAULT_MODEL,
        "models": service.available_models(),
    }


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(..., description="Fundus image"),
    model: str = Form(DEFAULT_MODEL, description="baseline_224, exp01_384, or exp02_coral"),
    conf_threshold: float = Form(0.75, ge=0.0, le=1.0),
    other_threshold: float = Form(0.5, ge=0.0, le=1.0),
    include_images: bool = Query(True, description="Include base64 PNG images in the response"),
):
    contents = await file.read()
    try:
        return service.predict(
            image_bytes=contents,
            filename=file.filename,
            model_id=model,
            conf_threshold=conf_threshold,
            other_threshold=other_threshold,
            include_images=include_images,
        )
    except InferenceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
