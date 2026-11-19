"""Export du dataset aux formats YOLO et COCO."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import ForgeConfig
from .engine import DatasetEngine


def export_dataset(cfg: ForgeConfig, preview: bool = True) -> Path:
    out = Path(cfg.output_dir)
    w, h = cfg.size
    engine = DatasetEngine(cfg)
    split_rng = np.random.default_rng(None if cfg.seed is None else cfg.seed + 1)

    coco = {
        split: {
            "images": [], "annotations": [],
            "categories": [{"id": i, "name": c} for i, c in enumerate(cfg.classes)],
        }
        for split in ("train", "val")
    }
    ann_id = 0
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    for idx, sample in enumerate(engine.generate()):
        split = "val" if split_rng.random() < cfg.val_split else "train"
        name = f"{idx:06d}"
        sample.image.save(out / "images" / split / f"{name}.png")

        lines = []
        for b in sample.boxes:
            cx, cy = (b.x + b.w / 2) / w, (b.y + b.h / 2) / h
            lines.append(f"{b.class_id} {cx:.6f} {cy:.6f} {b.w / w:.6f} {b.h / h:.6f}")
            coco[split]["annotations"].append({
                "id": ann_id, "image_id": idx, "category_id": b.class_id,
                "bbox": [b.x, b.y, b.w, b.h], "area": b.w * b.h, "iscrowd": 0,
            })
            ann_id += 1
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
        coco[split]["images"].append({"id": idx, "file_name": f"{name}.png", "width": w, "height": h})

        if preview and idx < 16:
            _save_preview(out, name, sample, cfg.classes)

    for split, data in coco.items():
        (out / f"annotations_{split}.json").write_text(json.dumps(data), encoding="utf-8")

    # Fichier de configuration prêt pour Ultralytics YOLO
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(cfg.classes))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n",
        encoding="utf-8",
    )
    return out


def _save_preview(out: Path, name: str, sample, classes):
    from PIL import ImageDraw

    prev_dir = out / "preview"
    prev_dir.mkdir(exist_ok=True)
    img = sample.image.resize((sample.image.width * 3, sample.image.height * 3), 0)
    d = ImageDraw.Draw(img)
    for b in sample.boxes:
        d.rectangle([b.x * 3, b.y * 3, (b.x + b.w) * 3, (b.y + b.h) * 3], outline=(255, 0, 0), width=2)
        d.text((b.x * 3 + 2, b.y * 3 + 2), classes[b.class_id], fill=(255, 255, 0))
    img.save(prev_dir / f"{name}.png")
