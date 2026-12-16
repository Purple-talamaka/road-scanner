from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2

from interfaces import Detection, detect, draw_detections


@dataclass
class VideoDetection:
    frame_number: int
    time_s: float
    detection: Detection


@dataclass
class VideoResult:
    total_frames: int
    analyzed_frames: int
    detections: list[VideoDetection]


def process_video(
    path: str | Path,
    output_path: str | Path,
    *,
    every_n: int = 6,
    conf_thr: float = 0.25,
    weights: str | Path | None = None,
    device: str = "cpu",
    on_progress: Callable[[int, int | None], None] | None = None,
    evaluation_frames: set[int] | None = None,
    on_evaluated: Callable[[int, list[Detection], int, int], None] | None = None,
    evaluation_conf: float = 0.001,
) -> VideoResult:
    try:
        import av
    except ModuleNotFoundError as error:
        raise RuntimeError("Для обработки видео установите PyAV: python -m pip install av.") from error

    if every_n < 1:
        raise ValueError("Шаг выборки кадров должен быть не меньше 1.")

    hits = []
    total = analyzed = 0
    time_base = Fraction(1, 1000)
    previous_pts = -1
    initial_time = None
    with Path(path).open("rb") as source, av.open(source) as input_video:
        if not input_video.streams.video:
            raise ValueError("В выбранном файле нет видеодорожки.")
        stream = input_video.streams.video[0]
        fps = stream.average_rate or Fraction(30)
        expected = (stream.frames + every_n - 1) // every_n if stream.frames else None

        with av.open(str(output_path), mode="w", format="mp4", options={"movflags": "+faststart"}) as output:
            encoder = output.add_stream("libx264", rate=fps / every_n)
            encoder.pix_fmt = "yuv420p"
            encoder.options = {"preset": "fast", "crf": "23"}
            encoder.codec_context.time_base = time_base
            encoder.time_base = time_base
            for total, frame in enumerate(input_video.decode(stream), 1):
                index = total - 1
                if index % every_n:
                    continue
                source_time = frame.time if frame.time is not None else float(index / fps)
                if initial_time is None:
                    initial_time = source_time
                pts = max(previous_pts + 1, round((source_time - initial_time) / time_base))
                previous_pts = pts

                image = frame.to_ndarray(format="bgr24")
                rotation = getattr(frame, "rotation", 0)
                if rotation == 90:
                    image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
                elif rotation == -90 or rotation == 270:
                    image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                elif abs(rotation) == 180:
                    image = cv2.rotate(image, cv2.ROTATE_180)

                evaluate = on_evaluated is not None and evaluation_frames is not None and index in evaluation_frames
                detections = detect(image, conf_thr=evaluation_conf if evaluate else conf_thr,
                                    weights=weights, device=device)
                if evaluate:
                    height, width = image.shape[:2]
                    on_evaluated(index, detections, width, height)
                    detections = [box for box in detections if box.conf >= conf_thr]
                marked = draw_detections(image, detections)
                height, width = marked.shape[:2]
                if not analyzed:
                    encoder.width = width + width % 2
                    encoder.height = height + height % 2
                if (width, height) != (encoder.width, encoder.height):
                    marked = cv2.resize(marked, (encoder.width, encoder.height))

                encoded_frame = av.VideoFrame.from_ndarray(marked, format="bgr24")
                encoded_frame.pts = pts
                encoded_frame.time_base = time_base
                for packet in encoder.encode(encoded_frame):
                    output.mux(packet)
                analyzed += 1
                hits.extend(VideoDetection(total, float(pts * time_base), d) for d in detections)
                if on_progress and (analyzed == 1 or analyzed % 10 == 0):
                    on_progress(analyzed, expected)

            if not analyzed:
                raise ValueError("Не удалось прочитать ни одного кадра.")
            for packet in encoder.encode():
                output.mux(packet)
    return VideoResult(total, analyzed, hits)
