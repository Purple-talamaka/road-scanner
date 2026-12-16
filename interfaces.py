from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from project_paths import MODELS_DIR

CLASS_NAMES = ['D00', 'D10', 'D20', 'D40']
CLASS_DESCRIPTIONS = {
    'D00': 'продольная трещина',
    'D10': 'поперечная трещина',
    'D20': 'аллигаторная трещина (сетка)',
    'D40': 'выбоина',
}
COLORS = {'D00': (0, 200, 0), 'D10': (255, 128, 0), 'D20': (0, 0, 255), 'D40': (0, 215, 255)}

DEFAULT_WEIGHTS = MODELS_DIR / 'YOLOv8_Small_RDD.pt'
F2_WEIGHTS_NAME = 'yolo26s_rdd_yolo_f2.onnx'
F2_IMAGE_SIZE = 800

_models: dict = {}


@dataclass
class Detection:
    cls: str
    conf: float
    box: tuple[float, float, float, float]


def class_code(name: str) -> str:
    n = name.strip().lower()
    if n in {c.lower() for c in CLASS_NAMES}:
        return n.upper()
    if 'longitud' in n:
        return 'D00'
    if 'transv' in n:
        return 'D10'
    if 'alligat' in n:
        return 'D20'
    if 'pothole' in n:
        return 'D40'
    raise ValueError(f'неизвестный класс в весах: {name!r}')


def load_model(weights: str | Path | None = None):
    from ultralytics import YOLO
    path = str(Path(weights) if weights else DEFAULT_WEIGHTS)
    if path not in _models:
        _models[path] = YOLO(path)
    return _models[path]


def detect(image: np.ndarray, conf_thr: float = 0.25, weights: str | Path | None = None,
           imgsz: int = 640, device: str = 'cpu', *, rect: bool = True) -> list[Detection]:
    if weights is not None and Path(weights).name == F2_WEIGHTS_NAME:
        imgsz = F2_IMAGE_SIZE
        device = 'cpu'
    model = load_model(weights)
    res = model.predict(image, imgsz=imgsz, conf=conf_thr, device=device, rect=rect, verbose=False)[0]
    out = []
    for b in res.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        out.append(Detection(class_code(model.names[int(b.cls)]), float(b.conf), (x1, y1, x2, y2)))
    return out


def draw_detections(image: np.ndarray, dets: Sequence[Detection], *, show_confidence: bool = True) -> np.ndarray:
    out = image.copy()
    scale = max(image.shape[:2]) / 1280.0
    thick = max(2, int(round(3 * scale)))
    fs = max(0.5, 0.8 * scale)
    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        c = COLORS[d.cls]
        cv2.rectangle(out, (x1, y1), (x2, y2), c, thick)
        label = f'{d.cls} {d.conf:.2f}' if show_confidence else d.cls
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), c, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 2)
    return out


def process_image(path: str, conf_thr: float = 0.25, weights: str | Path | None = None
                  ) -> tuple[np.ndarray, list[Detection]]:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'не удалось прочитать изображение: {path}')
    dets = detect(img, conf_thr, weights)
    return draw_detections(img, dets), dets
