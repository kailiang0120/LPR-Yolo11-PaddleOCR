"""Run YOLO license-plate detection on videos or live sources using a YAML preset."""

from __future__ import annotations


import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence
import inspect

import os
import pickle
import subprocess
import sys

import cv2
import numpy as np
import typer
import yaml
from ultralytics import YOLO


import crop_plate as cp

app = typer.Typer(
    add_help_option=True, no_args_is_help=True, rich_markup_mode="markdown"
)


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data


def ensure_defaults(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg.setdefault("model", {})
    cfg.setdefault("source", {})
    cfg.setdefault("output", {})
    cfg.setdefault("visuals", {})
    cfg.setdefault("logging", {})
    return cfg


def _color(
    value: Sequence[int] | None, fallback: Sequence[int]
) -> tuple[int, int, int]:
    source = value if value is not None else fallback
    if len(source) != 3:
        raise ValueError(f"Color triplets must have 3 entries, got {source}")
    return tuple(int(max(0, min(255, c))) for c in source)


def _resolve_source(raw: Any) -> int | str:
    if isinstance(raw, (int, float)):
        return int(raw)
    if isinstance(raw, str):
        candidate = Path(raw)
        if candidate.exists():
            return str(candidate)
        if raw.isdigit():
            return int(raw)
        return raw
    raise ValueError("source.input must be a path, URL, or camera index")


def _write_json(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)


def _annotate(
    frame: np.ndarray, detections: List[Dict[str, Any]], visuals: Dict[str, Any]
) -> np.ndarray:
    """
    Draw bounding boxes and either OCR text+conf or label+conf on the frame.
    """
    annotated = frame.copy()
    box_color = _color(visuals.get("box_color"), (0, 255, 0))
    text_color = _color(visuals.get("text_color"), (0, 0, 0))
    bg_color = _color(visuals.get("text_bg_color"), (0, 255, 0))
    font_scale = float(visuals.get("font_scale", 0.6))
    thickness = int(visuals.get("thickness", 2))

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = det.get("label", "")
        conf = float(det.get("confidence", 0.0))
        ocr_text = det.get("ocr_text")
        ocr_conf = float(det.get("ocr_conf", 0.0))

        # Prefer OCR text if available
        if ocr_text:
            caption = f"{ocr_text} {ocr_conf:.2f}"
        else:
            caption = f"{label} {conf:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, thickness)

        (text_width, text_height), baseline = cv2.getTextSize(
            caption, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        y_text = max(0, y1 - text_height - baseline - 4)

        cv2.rectangle(
            annotated,
            (x1, y_text),
            (x1 + text_width + 6, y_text + text_height + baseline + 6),
            bg_color,
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            caption,
            (x1 + 3, y_text + text_height + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            thickness,
            lineType=cv2.LINE_AA,
        )

    return annotated


def _prepare_writer(
    cap: cv2.VideoCapture, output_cfg: Dict[str, Any]
) -> cv2.VideoWriter | None:
    if not output_cfg.get("save_video", True):
        return None
    video_path = Path(
        output_cfg.get("video_path", "outputs/inference/annotated.mp4")
    ).expanduser()
    video_path.parent.mkdir(parents=True, exist_ok=True)

    fps = output_cfg.get("video_fps")
    if fps is None or fps <= 0:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    codec = output_cfg.get("video_codec", "mp4v")
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer at {video_path}")
    output_cfg["_video_target"] = video_path
    return writer


def _save_frame(
    frame: np.ndarray, frame_index: int, output_cfg: Dict[str, Any]
) -> None:
    if not output_cfg.get("save_frames", False):
        return
    frames_dir = Path(
        output_cfg.get("frames_dir", "outputs/inference/frames")
    ).expanduser()
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_path = frames_dir / f"frame_{frame_index:06d}.png"
    cv2.imwrite(str(frame_path), frame)


import atexit
import struct


class OCRClient:
    """Manages a persistent OCR subprocess."""

    def __init__(self):
        self.process = None
        self._start_process()
        atexit.register(self.close)

    def _start_process(self):
        ocr_service_path = Path(__file__).parent / "ocr_service.py"
        if not ocr_service_path.exists():
            raise FileNotFoundError(f"OCR service not found: {ocr_service_path}")

        self.process = subprocess.Popen(
            [sys.executable, str(ocr_service_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,  # Pass stderr through
            bufsize=0,  # Unbuffered
        )

    def predict_batch(
        self, plate_images: List[np.ndarray]
    ) -> List[Tuple[Optional[str], float]]:
        if not plate_images:
            return []

        if self.process is None or self.process.poll() is not None:
            print("OCR process died, restarting...", file=sys.stderr)
            self._start_process()

        try:
            # Send data
            pickle_data = pickle.dumps(plate_images)
            length_bytes = struct.pack("!I", len(pickle_data))

            self.process.stdin.write(length_bytes)
            self.process.stdin.write(pickle_data)
            self.process.stdin.flush()

            # Receive data
            length_bytes = self.process.stdout.read(4)
            if not length_bytes:
                raise RuntimeError("OCR process closed connection")

            length = struct.unpack("!I", length_bytes)[0]
            response_data = self.process.stdout.read(length)

            if len(response_data) != length:
                raise RuntimeError("Incomplete response from OCR process")

            return pickle.loads(response_data)

        except Exception as e:
            print(f"OCR communication error: {e}", file=sys.stderr)
            # Return empty results for this batch
            return [(None, 0.0)] * len(plate_images)

    def close(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None


# Global OCR client instance
_ocr_client = None


def get_ocr_client() -> OCRClient:
    global _ocr_client
    if _ocr_client is None:
        _ocr_client = OCRClient()
    return _ocr_client


def batch_ocr_subprocess(
    plate_images: List[np.ndarray],
) -> List[tuple[str | None, float]]:
    """
    Wrapper to use the persistent OCR client.
    """
    client = get_ocr_client()
    return client.predict_batch(plate_images)


def _maybe_print(
    frame_idx: int, detections: int, logging_cfg: Dict[str, Any], start_time: float
) -> None:
    every = int(logging_cfg.get("print_every", 0))
    if every <= 0:
        return
    if frame_idx % every == 0:
        elapsed = time.time() - start_time
        typer.echo(
            f"[frame {frame_idx}] detections={detections} elapsed={elapsed:.1f}s"
        )


@app.command(help="Run the YOLO plate detector on a video file, stream, or camera.")
def run(
    config: Path = typer.Option(..., "-c", "--config", help="YAML config path."),
    source: str = typer.Option(
        None, "--source", help="Override for source.input (path/URL/index)."
    ),
    weights: Path = typer.Option(None, "--weights", help="Override for model.weights."),
    device: str = typer.Option(
        None, "--device", help="Override device string (cpu, cuda:0, mps)."
    ),
    conf: float = typer.Option(None, "--conf", help="Override model.confidence."),
    max_frames: int = typer.Option(
        None, "--max-frames", help="Stop after N processed frames."
    ),
    no_show: bool = typer.Option(
        False, "--no-show", help="Disable the OpenCV preview window."
    ),
) -> None:
    try:
        cfg = ensure_defaults(load_config(config))
    except Exception as exc:
        typer.echo(f"Error loading config: {exc}", err=True)
        raise typer.Exit(code=1)

    if source is not None:
        cfg["source"]["input"] = source
    if weights is not None:
        cfg["model"]["weights"] = str(weights)
    if device is not None:
        cfg["model"]["device"] = device
    if conf is not None:
        cfg["model"]["confidence"] = conf
    if max_frames is not None:
        cfg["source"]["max_frames"] = max(1, max_frames)
    if no_show:
        cfg["output"]["show_live"] = False

    run_inference(cfg)


def run_inference(cfg: Dict[str, Any]) -> None:
    model_cfg = cfg["model"]
    source_cfg = cfg["source"]
    output_cfg = cfg["output"]
    visuals_cfg = cfg["visuals"]
    logging_cfg = cfg["logging"]

    # Load YOLO model
    weights_path = Path(model_cfg.get("weights", "models/yolo11s_ft.pt")).expanduser()
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    model = YOLO(str(weights_path))
    confidence = float(model_cfg.get("confidence", 0.35))
    iou = float(model_cfg.get("iou", 0.45))
    image_size = int(model_cfg.get("image_size", 640))
    classes = model_cfg.get("classes")
    device = model_cfg.get("device")

    # Source
    source_input = source_cfg.get("input")
    if source_input is None:
        raise ValueError("source.input is required in the config")
    capture_source = _resolve_source(source_input)

    cap = cv2.VideoCapture(capture_source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video/camera source: {source_input}")

    writer = _prepare_writer(cap, output_cfg)

    json_records: List[Dict[str, Any]] = []
    save_json = output_cfg.get("save_json", True)
    show_live = output_cfg.get("show_live", True)
    window_name = output_cfg.get("window_name", "Plate Detector")
    close_key = output_cfg.get("close_on_key", "q")
    close_key_code = (
        ord(close_key.lower()) if isinstance(close_key, str) and close_key else None
    )

    stride = max(1, int(source_cfg.get("stride", 1)))
    max_frames = source_cfg.get("max_frames")
    frame_idx = 0
    processed_frames = 0
    start_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if max_frames is not None and processed_frames >= max_frames:
                break

            run_detection = frame_idx % stride == 0
            detections: List[Dict[str, Any]] = []
            annotated = frame

            if run_detection:
                # YOLO detection
                result = model.predict(
                    source=frame,
                    conf=confidence,
                    iou=iou,
                    imgsz=image_size,
                    device=device,
                    classes=classes,
                    verbose=False,
                )[0]
                names = result.names or {}

                if result.boxes is not None:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].round().int().tolist()
                        label_idx = int(box.cls[0]) if box.cls is not None else 0
                        label = names.get(label_idx, f"cls_{label_idx}")
                        conf_score = float(box.conf[0]) if box.conf is not None else 0.0

                        detections.append(
                            {
                                "bbox": [x1, y1, x2, y2],
                                "confidence": conf_score,
                                "class_id": label_idx,
                                "label": label,
                            }
                        )

                # Collect all cropped plates for batch OCR
                plate_images = []
                valid_indices = []

                for idx, det in enumerate(detections):
                    cropped_plate = cp.crop_plate(frame, det["bbox"])
                    # Filter out invalid crops (None)
                    if cropped_plate is not None:
                        plate_images.append(cropped_plate)
                        valid_indices.append(idx)
                    else:
                        # Initialize empty result for invalid crops
                        det["ocr_text"] = None
                        det["ocr_conf"] = 0.0

                # Run batch OCR via persistent subprocess
                if plate_images:
                    ocr_results = batch_ocr_subprocess(plate_images)

                    # Assign OCR results back to detections
                    for idx, (text, score) in zip(valid_indices, ocr_results):
                        detections[idx]["ocr_text"] = text
                        detections[idx]["ocr_conf"] = score
                else:
                    # No valid plates to process
                    pass

                # Draw boxes + text
                annotated = _annotate(frame, detections, visuals_cfg)
                processed_frames += 1

                # JSON logging
                if save_json:
                    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                    timestamp = frame_idx / fps if fps else None
                    json_records.append(
                        {
                            "frame_index": frame_idx,
                            "time_sec": timestamp,
                            "detections": detections,
                        }
                    )

                _maybe_print(frame_idx, len(detections), logging_cfg, start_time)

            # Write video
            if writer is not None:
                writer.write(annotated)

            # Optionally save frames
            _save_frame(annotated, frame_idx, output_cfg)

            # Show window
            if show_live:
                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if close_key_code is not None and key == close_key_code:
                    break

            frame_idx += 1

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_live:
            cv2.destroyAllWindows()

    # Save JSON
    if save_json:
        json_path = Path(
            output_cfg.get("json_path", "outputs/inference/detections.json")
        ).expanduser()
        _write_json(json_records, json_path)
        output_cfg["_json_target"] = json_path

    target = (
        output_cfg.get("_video_target") if output_cfg.get("save_video", True) else None
    )
    if target:
        typer.echo(f"Annotated video saved to {target}")
    if save_json:
        json_target = output_cfg.get("_json_target")
        typer.echo(f"JSON detections saved to {json_target}")


if __name__ == "__main__":
    app()
