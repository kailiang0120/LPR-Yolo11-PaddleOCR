# YOLOOCR Edge LPR System

Real-time, two-stage license plate recognition tuned for edge devices (Raspberry Pi 5 friendly). Stage one detects plates with YOLOv11; stage two crops candidates and sends them to PaddleOCR.

## Quickstart Demo

Prereq: Python 3.11 (tested on 3.11), otherwise might have version incompatible issues

1) (Optional) create a virtual env  
```bash
python -m venv .venv
.venv\Scripts\activate
```
2) Install runtime deps (GPU-ready Paddle + Torch 2.9.1 pins)  
```bash
pip install -r requirements.txt
```
```bash
pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
```

3) Run the sample video and inspect the outputs  
```bash
python scripts/run_plate_inference.py --config config/plate_inference.yaml --source "input video/video.mp4"
# headless: add --no-show
# shorter smoke test: add --max-frames 200
```

What you get:
- Uses the shipped weights at `models/yolo11s_ft.onnx` (or swap with `--weights models/yolo11s_ft.pt`)
- Annotated MP4 + JSON detections saved under `outputs/inference/`
- Live window unless `--no-show` is set

## Inference Config Knobs

- `config/plate_inference.yaml` controls the source, output paths, drawing colors, and thresholds.  
- CLI flags `--source/--weights/--device/--conf/--max-frames/--no-show` override the YAML so you can point at webcams (`--source 0`) or different videos without editing the file.  
- ONNX Runtime is bundled (`onnxruntime==1.23.2`) for fast `.onnx` execution; Torch is available if you prefer `.pt` weights.

## OCR Stage (PaddleOCR)

- `scripts/run_plate_inference.py` crops each detected plate and reuses a persistent OCR subprocess defined in `scripts/ocr_service.py`.  
- PaddleOCR (`paddleocr==3.3.2`, `paddlex==3.3.9`, `paddlepaddle-gpu==3.2.0`) is pinned for the PP-OCRv5 server recognizer. If you are CPU-only, replace `paddlepaddle-gpu` with `paddlepaddle` in `requirements.txt` before installing.

## Training Overview (what/why, not how)

- Dataset: Roboflow “License Plate Recognition” v11 — download from https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/11/download/yolov11 and drop it under `data/` (it already matches `data/data.yaml` with a single `License_Plate` class).  
- Model choice: YOLOv11n/s keeps inference light for Pi-class devices while retaining plate recall; exported ONNX is used for portability.  
- Typical recipe (see `notebooks/yolov11_plate_training.ipynb` if you want a guided run):  
  - Image size 640 during training for robust boxes; inference config uses 512 for speed.  
  - Confidence 0.35 / IoU 0.45 in `config/plate_inference.yaml` balance recall vs. false positives.  
  - Small batch sizes (8–16) and ~100 epochs are usually enough because the dataset is focused and single-class.  
- Keep the tuned checkpoint in `models/` and update the YAML `model.weights` path accordingly. No dataset prep or training commands are repeated here—refer to Ultralytics docs or the notebook if you need step-by-step instructions.

## Project Layout

- `data/` — YOLO-format dataset (`images/<split>`, `labels/<split>`, `data.yaml`).  
- `config/plate_inference.yaml` — reusable inference preset.  
- `models/` — tuned weights (`.pt` and `.onnx`).  
- `scripts/run_plate_inference.py` — main demo runner (video/stream/cam).  
- `scripts/ocr_service.py` + `scripts/enhance.py` — persistent PaddleOCR worker and plate enhancer.  
- `input video/` — sample clips to try immediately.  
- `outputs/` — inference artefacts (annotated MP4/PNG/JSON).  
- `notebooks/yolov11_plate_training.ipynb` — optional, Colab-friendly training walkthrough.
