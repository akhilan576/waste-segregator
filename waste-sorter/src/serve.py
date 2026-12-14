"""Production service: FastAPI JSON API + the same Gradio UI, one process.

Run locally:
    uvicorn serve:api --host 0.0.0.0 --port 7860

Endpoints:
    GET  /healthz   liveness/readiness probe for the platform
    POST /predict   multipart image -> JSON (label, confidence, abstain, top-3)
    POST /gradcam   multipart image -> PNG heatmap overlay
    GET  /          the Gradio UI
"""

from __future__ import annotations

import io
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image, UnidentifiedImageError

from app import build_demo
from inference import WasteClassifier
from theme import CSS, HEAD, build_theme

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "8")) * 1024 * 1024

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("waste.api")

STATE: dict = {"clf": None, "error": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load once, before the platform sends traffic. Fail loudly if the model is bad.
    if STATE["clf"] is None and STATE["error"] is None:
        try:
            started = time.perf_counter()
            STATE["clf"] = WasteClassifier()
            log.info(
                "model loaded path=%s classes=%s threshold=%.2f in %.1fs",
                STATE["clf"].model_path,
                STATE["clf"].class_names,
                STATE["clf"].threshold,
                time.perf_counter() - started,
            )
        except Exception as exc:  # pragma: no cover - startup failure path
            STATE["error"] = str(exc)
            log.exception("model failed to load")
    yield


api = FastAPI(title="Waste Segregation API", version="1.0.0", lifespan=lifespan)


@api.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = request_id
    if request.url.path not in {"/healthz", "/favicon.ico"}:
        log.info(
            "%s %s -> %s %.0fms rid=%s",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
            request_id,
        )
    return response


def get_classifier() -> WasteClassifier:
    if STATE["error"]:
        raise HTTPException(503, f"Model unavailable: {STATE['error']}")
    if STATE["clf"] is None:
        raise HTTPException(503, "Model is still starting up")
    return STATE["clf"]


async def read_image(file: UploadFile) -> Image.Image:
    # Reject oversized uploads before reading them into memory where possible.
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File is not a readable image")


@api.get("/healthz")
def healthz():
    if STATE["error"] or STATE["clf"] is None:
        return JSONResponse(
            {"status": "unavailable", "error": STATE["error"]},
            status_code=503,
        )
    clf = STATE["clf"]
    return {
        "status": "ok",
        "model": clf.model_path.name,
        "classes": clf.class_names,
        "threshold": clf.threshold,
        "open_vocab": clf.open_vocab.to_json() if clf.open_vocab else None,
        "extended": clf.extended.to_json() if clf.extended else None,
    }


@api.get("/readyz")
def readyz():
    return healthz()


@api.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = await read_image(file)
    clf = get_classifier()

    started = time.perf_counter()
    result = clf.predict(image, with_gradcam=False)
    latency_ms = (time.perf_counter() - started) * 1000

    payload = result.to_json()
    payload["latency_ms"] = round(latency_ms, 1)
    log.info(
        "predict label=%s conf=%.3f abstain=%s ms=%.0f",
        result.label,
        result.confidence,
        result.abstain,
        latency_ms,
    )
    return payload


@api.post("/gradcam")
async def gradcam(file: UploadFile = File(...)):
    image = await read_image(file)
    clf = get_classifier()

    result = clf.predict(image, with_gradcam=True)
    buffer = io.BytesIO()
    result.overlay.save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")


# Mount the UI last so the API routes above take precedence.
# Gradio 6 takes theme/css/head on the mount call, not on Blocks(), so the
# FastAPI-served UI needs them passed here or it renders unstyled.
api = gr.mount_gradio_app(
    api,
    build_demo(),
    path="/",
    theme=build_theme(),
    css=CSS,
    head=HEAD,
)
