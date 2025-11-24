# YOLO Plate Inference Configuration

This folder hosts YAML presets that describe how to run the trained YOLOv11 detector against any video stream. The defaults target `models/yolo11s_ft.pt`, but you can duplicate the file to track multiple checkpoints or camera profiles.

## `plate_inference.yaml`

| Section   | Key fields | Notes |
|-----------|------------|-------|
| `model`   | `weights`, `confidence`, `iou`, `image_size`, `device`, `classes` | Points to the tuned checkpoint in `models/`. Use `classes: [0]` if you only want the plate class. Device accepts `cpu`, `cuda`, numeric GPU IDs, or `auto`; invalid GPU requests automatically fall back to CPU. |
| `source`  | `input`, `stride`, `max_frames` | Accepts file paths, RTSP/HTTP URLs, or numeric camera indexes. `stride` lets you skip frames for faster-but-coarser evaluation. |
| `output`  | `save_video`, `video_path`, `video_codec`, `video_fps`, `save_json`, `json_path`, `save_frames`, `frames_dir`, `show_live`, `window_name`, `close_on_key` | Controls how results are persisted (MP4, per-frame PNGs, JSON metadata) and whether an OpenCV preview window appears. |
| `visuals` | `box_color`, `text_color`, `text_bg_color`, `font_scale`, `thickness` | Colors/thickness for drawing bounding boxes and labels. |
| `logging` | `print_every` | Console heartbeat interval in frames. |

### Workflow

1. Copy the config file if you need different presets (e.g., one for USB cameras and another for RTSP feeds).
2. Update the `source.input` value to your video file, RTSP URL, or camera index.
3. (Optional) Tweak thresholds and output paths.
4. Run the helper script: `python scripts/run_plate_inference.py --config config/plate_inference.yaml`.
5. Review the annotated video/JSON inside `outputs/inference/`.

Each preset is portable, so you can version-control them or hand them to teammates/runners without editing the Python script.

**Headless tip:** add `--no-show` when running on servers without a display, and `--max-frames 200` if you only need a short sample from a long stream.
