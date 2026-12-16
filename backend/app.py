from collections import OrderedDict
from contextlib import asynccontextmanager
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import UUID, uuid4
from zipfile import BadZipFile

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import torch
import uvicorn
from yaml import YAMLError

CODE_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = CODE_DIR / "frontend"
OUR_MODEL = "yolo26s_rdd_yolo_e_ufa.pt"
PHOTO_SIZES = (512, 576, 608, 640, 672, 704, 800, 960, 1024, 1152, 1280)
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
DEVICE = "cuda:0" if os.getenv("RDD_DEVICE", "auto").lower() != "cpu" and torch.cuda.is_available() else "cpu"
inference_lock = Lock()
annotation_lock = Lock()

sys.path.insert(0, str(CODE_DIR))
from backend.assessment import (
    EVALUATION_CONFIDENCE, frame_key, match_frame, merge_annotations, read_annotations, video_references,
)
from interfaces import CLASS_DESCRIPTIONS, F2_WEIGHTS_NAME, detect
from project_paths import ASSETS_DIR, MODELS_DIR
from video_processing import process_video

SAMPLE_PATH = ASSETS_DIR / "2026_10_18_16_49_IMG_6480_t00091s_f002745.jpg"


@asynccontextmanager
async def lifespan(server: FastAPI):
    with TemporaryDirectory(prefix="road-scanner-video-") as tmp:
        server.state.video_dir = Path(tmp)
        server.state.annotations = OrderedDict()
        yield


app = FastAPI(title="Дорожный сканер", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="frontend")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


def list_weights() -> list[str]:
    weights = sorted(file.name for file in MODELS_DIR.glob("*.pt") if file.is_file())
    if (MODELS_DIR / F2_WEIGHTS_NAME).is_file():
        weights.append(F2_WEIGHTS_NAME)
    return weights


def checkpoint_path(weights: str) -> Path:
    if weights not in list_weights():
        raise HTTPException(422, "Выберите доступный файл весов.")
    return MODELS_DIR / weights


@app.get("/api/config")
def config() -> dict:
    weights = list_weights()
    return {
        "weights": weights,
        "default_model": OUR_MODEL if OUR_MODEL in weights else next(iter(weights), ""),
        "photo_sizes": PHOTO_SIZES,
        "device": "CUDA" if DEVICE != "cpu" else "CPU",
    }


@app.get("/api/sample")
def sample() -> FileResponse:
    if not SAMPLE_PATH.is_file():
        raise HTTPException(404, "Кадр для предпросмотра недоступен.")
    return FileResponse(SAMPLE_PATH, media_type="image/jpeg")


@app.post("/api/annotations")
def annotations(request: Request, files: list[UploadFile] = File()) -> dict:
    loaded = {}
    try:
        for file in files:
            merge_annotations(loaded, read_annotations(file.filename or "", file.file))
    except (BadZipFile, OSError, RuntimeError, ValueError, YAMLError) as error:
        raise HTTPException(422, str(error)) from error
    if not loaded:
        raise HTTPException(422, "Выберите файлы разметки кадров.")

    key = uuid4()
    with annotation_lock:
        saved = request.app.state.annotations
        saved[key] = loaded
        if len(saved) > 16:
            saved.popitem(last=False)
    return {"id": key, "frames": len(loaded)}


def selected_annotations(request: Request, key: UUID | None) -> dict:
    if key is None:
        return {}
    with annotation_lock:
        saved = request.app.state.annotations
        if key not in saved:
            raise HTTPException(422, "Разметка больше недоступна. Загрузите её заново.")
        saved.move_to_end(key)
        return saved[key]


@app.post("/api/photo")
def photo(
    request: Request, weights: str = Form(), confidence: float = Form(ge=0.05, le=0.9),
    size: int = Form(), image: UploadFile | None = File(None), annotation_id: UUID | None = Form(None),
) -> dict:
    checkpoint = checkpoint_path(weights)
    reference = selected_annotations(request, annotation_id)
    if size not in PHOTO_SIZES:
        raise HTTPException(422, "Выберите доступный размер входа.")

    try:
        if image is None:
            path = Path(sample().path)
            filename, raw = path.name, path.read_bytes()
        else:
            filename, raw = image.filename or "", image.file.read()
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR) if raw else None
        if frame is None:
            raise ValueError("Не удалось прочитать изображение.")
        height, width = frame.shape[:2]
        with inference_lock:
            detections = detect(
                frame, conf_thr=EVALUATION_CONFIDENCE, weights=checkpoint, imgsz=size, device=DEVICE, rect=False,
            )
        labels = reference.get(frame_key(filename))
        assessment = match_frame(labels, detections, width, height) if labels is not None else None
    except (cv2.error, OSError, ValueError, RuntimeError) as error:
        raise HTTPException(422, str(error)) from error
    candidates = [
        {"class": item.cls, "label": CLASS_DESCRIPTIONS[item.cls], "confidence": item.conf, "box": item.box}
        for item in sorted(detections, key=lambda item: -item.conf)
    ]
    return {"width": width, "height": height, "candidates": candidates, "assessment": assessment,
            "detections": [item for item in candidates if item["confidence"] >= confidence]}


@app.post("/api/video")
def video(
    request: Request, file: UploadFile = File(), weights: str = Form(),
    confidence: float = Form(ge=0.05, le=0.9), every_n: int = Form(ge=1, le=30),
    annotation_id: UUID | None = Form(None),
) -> dict:
    checkpoint = checkpoint_path(weights)
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in VIDEO_TYPES:
        raise HTTPException(422, "Выберите файл MP4, MOV, AVI, MKV или WebM.")
    references = video_references(filename, selected_annotations(request, annotation_id))

    key = uuid4()
    folder: Path = request.app.state.video_dir
    source, output = folder / f"{key}-input{suffix}", folder / f"{key}.mp4"
    assessments = []
    try:
        with source.open("wb") as stream:
            shutil.copyfileobj(file.file, stream)
        with inference_lock:
            result = process_video(
                source, output, every_n=every_n, conf_thr=confidence, weights=checkpoint, device=DEVICE,
                evaluation_frames=set(references), evaluation_conf=EVALUATION_CONFIDENCE,
                on_evaluated=lambda frame, boxes, w, h: assessments.append(match_frame(references[frame], boxes, w, h)),
            )
    except (cv2.error, OSError, ValueError, RuntimeError) as error:
        output.unlink(missing_ok=True)
        raise HTTPException(422, str(error)) from error
    finally:
        source.unlink(missing_ok=True)
    return {
        "video": f"/api/videos/{key}", "processed": result.analyzed_frames,
        "detections": len(result.detections), "assessments": assessments, "render_confidence": confidence,
    }


@app.get("/api/videos/{key}")
def result_video(request: Request, key: UUID) -> FileResponse:
    output = request.app.state.video_dir / f"{key}.mp4"
    if not output.is_file():
        raise HTTPException(404, "Результат видео недоступен.")
    return FileResponse(output, media_type="video/mp4")

def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=7861)


if __name__ == "__main__":
    main()
