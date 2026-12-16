from collections import Counter
from csv import DictReader
from math import isfinite
from pathlib import PurePosixPath
import re
from typing import BinaryIO
from zipfile import ZipFile

import yaml

from interfaces import Detection, class_code
from project_paths import ASSETS_DIR
from scripts.cvat_yolo import CANON, Box
from scripts.eval_detections import IOU_THRS, match_class

EVALUATION_CONFIDENCE = 0.001


def portable_path(name: str) -> PurePosixPath:
    return PurePosixPath(name.replace("\\", "/"))


def frame_key(filename: str) -> str:
    return portable_path(filename).stem.casefold()


def read_boxes(content: bytes, names: dict[int, str], filename: str) -> list[Box]:
    boxes = []
    for index, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            label, *coords = line.split()
            cls = names[int(label)]
            x, y, width, height = map(float, coords)
            if not all(isfinite(v) and 0 <= v <= 1 for v in (x, y, width, height)) or min(width, height) == 0:
                raise ValueError
        except (ValueError, KeyError) as error:
            raise ValueError(f"{filename}, строка {index}: нужна разметка YOLO для прямоугольных рамок.") from error
        boxes.append(Box(cls, x, y, width, height))
    return boxes


def merge_annotations(target: dict[str, list[Box]], incoming: dict[str, list[Box]]) -> None:
    for frame, boxes in incoming.items():
        if frame in target:
            lhs = Counter((b.cls, b.cx, b.cy, b.w, b.h) for b in target[frame])
            rhs = Counter((b.cls, b.cx, b.cy, b.w, b.h) for b in boxes)
            if lhs != rhs:
                raise ValueError(f"Для кадра {frame} загружены разные версии разметки.")
        else:
            target[frame] = boxes


def archive_classes(archive: ZipFile, members: dict) -> dict[int, str]:
    names_files = [info for path, info in members.items() if path.name == "obj.names"]
    if len(names_files) > 1:
        raise ValueError("Выберите выгрузки CVAT отдельными ZIP-файлами.")
    if names_files:
        values = archive.read(names_files[0]).decode("utf-8-sig").splitlines()
        declared = dict(enumerate(line.strip() for line in values if line.strip()))
    else:
        config = next((info for path, info in members.items() if path.name == "data.yaml"), None)
        if config is None:
            return dict(enumerate(CANON))
        details = yaml.safe_load(archive.read(config))
        names = details.get("names") if isinstance(details, dict) else None
        if isinstance(names, list):
            declared = dict(enumerate(names))
        elif isinstance(names, dict):
            declared = {int(index): label for index, label in names.items()}
        else:
            raise ValueError("В data.yaml отсутствует список классов names.")
    if not declared or any(not isinstance(name, str) for name in declared.values()):
        raise ValueError("В архиве некорректный список классов.")
    return {index: class_code(name) for index, name in declared.items()}


def read_annotations(filename: str, stream: BinaryIO) -> dict[str, list[Box]]:
    path = portable_path(filename)
    if path.suffix.lower() == ".txt":
        return {frame_key(path.name): read_boxes(stream.read(), dict(enumerate(CANON)), filename)}
    if path.suffix.lower() != ".zip":
        raise ValueError("Выберите архив YOLO (.zip) или текстовые файлы разметки (.txt).")

    result = {}
    with ZipFile(stream) as archive:
        members = {portable_path(info.filename.casefold()): info for info in archive.infolist() if not info.is_dir()}
        names = archive_classes(archive, members)
        layout_dirs = {"labels", "obj_train_data", "obj_valid_data", "obj_test_data"}
        lists = {"train.txt", "val.txt", "valid.txt", "test.txt"}
        for member, info in members.items():
            if member.suffix == ".txt" and (layout_dirs.intersection(member.parts[:-1])
                    or (len(member.parts) == 1 and member.name not in lists)):
                boxes = read_boxes(archive.read(info), names, info.filename)
                merge_annotations(result, {frame_key(member.name): boxes})

        if any(member.name == "obj.names" for member in members):
            for member, info in members.items():
                if member.name in lists:
                    for line in archive.read(info).decode("utf-8-sig").splitlines():
                        if portable_path(line.strip()).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                            result.setdefault(frame_key(line.strip()), [])
    if not result:
        raise ValueError(f"{filename}: не найдены файлы разметки кадров.")
    return result


def video_references(filename: str, uploaded: dict[str, list[Box]]) -> dict[int, list[Box]]:
    if not uploaded:
        return {}
    stem = frame_key(filename)
    stems = {stem}
    catalog = ASSETS_DIR / "videos.csv"
    if catalog.is_file():
        with catalog.open(encoding="utf-8-sig", newline="") as source:
            for row in DictReader(source):
                aliases = {frame_key(row.get(key, "")) for key in ("file", "current_name", "new_name")}
                if stem in aliases:
                    stems.update(aliases - {""})
                    break

    named, numbered = {}, {}
    for frame, boxes in uploaded.items():
        match = re.fullmatch(r"(.+)_t\d+s_f(\d+)", frame)
        if match and match[1] in stems:
            named[int(match[2])] = boxes
        elif (match := re.fullmatch(r"frame_(\d+)", frame)) is not None:
            numbered[int(match[1])] = boxes
    return named or numbered


def match_frame(labels: list[Box], detections: list[Detection], width: int, height: int) -> dict:
    frame = "frame"
    truth = {frame: [(item.cls, item.xyxy(width, height)) for item in labels]}
    preds = {frame: [(box.cls, box.conf, box.box) for box in detections]}
    result = {"targets": dict(Counter(box.cls for box in labels)), "ranked": {}}
    for code in CANON:
        scores = [box.conf for box in detections if box.cls == code]
        if not scores:
            continue
        ranked = [[float(score), 0] for score in sorted(scores, reverse=True)]
        for index, iou in enumerate(IOU_THRS):
            _, matches, _ = match_class(truth, preds, code, [frame], iou)
            for row, matched in zip(ranked, matches):
                if matched:
                    row[1] |= 1 << index
        result["ranked"][code] = ranked
    return result
