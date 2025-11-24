from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import cv2
import numpy as np
import pandas as pd
import typer

app = typer.Typer(add_completion=False, help="Audit YOLO-format datasets.")


@dataclass(slots=True)
class LabelLine:
    cls: int
    x_center: float
    y_center: float
    width: float
    height: float


def read_label(path: Path) -> List[LabelLine]:
    """Parse a YOLO label file."""
    items: List[LabelLine] = []
    if not path.exists():
        return items
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls, xc, yc, w, h = parts
        items.append(
            LabelLine(
                cls=int(cls),
                x_center=float(xc),
                y_center=float(yc),
                width=float(w),
                height=float(h),
            )
        )
    return items


def image_hash(path: Path, sample_size: int = 128) -> str:
    """Return perceptual hash for duplicate checks."""
    img = cv2.imread(str(path))
    if img is None:
        return ""
    img = cv2.resize(img, (sample_size, sample_size))
    return hashlib.md5(img.tobytes()).hexdigest()


def collect_pairs(image_dir: Path, label_dir: Path) -> Iterable[tuple[Path, Path]]:
    """Yield image-label pairs."""
    for image_path in sorted(image_dir.rglob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        rel = image_path.relative_to(image_dir).with_suffix(".txt")
        yield image_path, label_dir / rel


def audit_split(image_dir: Path, label_dir: Path) -> dict:
    """Compute stats for a split."""
    pairs = list(collect_pairs(image_dir, label_dir))
    rows = []
    class_counts: Counter[int] = Counter()
    missing_labels: List[str] = []
    orphan_labels: List[str] = []
    hashes: Counter[str] = Counter()

    for image_path, label_path in pairs:
        labels = read_label(label_path)
        if not labels:
            missing_labels.append(str(image_path))
        for lbl in labels:
            class_counts[lbl.cls] += 1
            rows.append(
                {
                    "image": str(image_path),
                    "class": lbl.cls,
                    "width": lbl.width,
                    "height": lbl.height,
                }
            )
        hashes[image_hash(image_path)] += 1

    if label_dir.exists():
        for lbl_path in label_dir.rglob("*.txt"):
            rel = lbl_path.relative_to(label_dir)
            has_match = False
            for ext in (".jpg", ".jpeg", ".png", ".bmp"):
                if (image_dir / rel.with_suffix(ext)).exists():
                    has_match = True
                    break
            if not has_match:
                orphan_labels.append(str(lbl_path))

    df = pd.DataFrame(rows)
    bbox_stats = (
        df[["width", "height"]].describe().T.round(4).to_dict()
        if not df.empty
        else {}
    )
    dupes = [h for h, count in hashes.items() if count > 1 and h]

    return {
        "num_images": len(pairs),
        "class_counts": dict(class_counts),
        "missing_labels": missing_labels,
        "orphan_labels": orphan_labels,
        "bbox_stats": bbox_stats,
        "duplicate_hashes": dupes,
    }


@app.command()
def main(
    data_dir: Path = typer.Option(Path("data"), help="Dataset root."),
    splits: List[str] = typer.Option(
        ["train", "val", "test"],
        help="Splits to audit. Directories must exist inside data_dir.",
    ),
    report_path: Path = typer.Option(
        Path("outputs/data_audit.json"),
        help="Where to write the summary.",
    ),
) -> None:
    """Audit YOLO dataset."""
    summary: dict[str, dict] = {}
    for split in splits:
        image_dir = data_dir / "images" / split
        label_dir = data_dir / "labels" / split
        if not image_dir.exists():
            typer.echo(f"Skip missing image split: {image_dir}")
            continue
        if not label_dir.exists():
            typer.echo(f"Label split missing: {label_dir}")
        typer.echo(f"Auditing {split} split ...")
        summary[split] = audit_split(image_dir, label_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    typer.echo(f"Report saved to {report_path}")

if __name__ == "__main__":
    app()

