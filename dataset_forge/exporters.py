"""Export du dataset : YOLO, COCO, manifeste de traçabilité et rapport qualité."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from .config import ForgeConfig
from .engine import DatasetEngine
from .report import ReportBuilder, write_report


def _split_for(index: int, n: int, val_split: float) -> str:
    """Répartition déterministe et entrelacée : la validation couvre toute la plage du plan LHS."""
    if val_split <= 0:
        return "train"
    step = 1.0 / val_split
    return "val" if int((index + 1) / step) != int(index / step) else "train"


def export_dataset(cfg: ForgeConfig, preview: bool = True) -> Path:
    cfg.validate()
    out = Path(cfg.output_dir)
    w, h = cfg.size
    engine = DatasetEngine(cfg)
    report = ReportBuilder(cfg)

    cats = [{"id": i, "name": c} for i, c in enumerate(cfg.classes)]
    coco = {s: {"images": [], "annotations": [], "categories": cats} for s in ("train", "val")}
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)

    ann_id = 0
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as manifest:
        for idx, sample in enumerate(engine.generate()):
            split = _split_for(idx, cfg.num_images, cfg.val_split)
            name = f"{idx:06d}"
            sample.image.save(out / "images" / split / f"{name}.png")

            lines = []
            for b in sample.boxes:
                if b.ignore:  # présent dans l'image mais trop petit/masqué : signalé en COCO uniquement
                    coco[split]["annotations"].append({
                        "id": ann_id, "image_id": idx, "category_id": b.class_id, "bbox": [b.x, b.y, b.w, b.h],
                        "area": b.w * b.h, "iscrowd": 1, "ignore": 1,
                        "visibility": b.visibility, "truncation": b.truncation})
                    ann_id += 1
                    continue
                cx, cy = (b.x + b.w / 2) / w, (b.y + b.h / 2) / h
                lines.append(f"{b.class_id} {cx:.6f} {cy:.6f} {b.w / w:.6f} {b.h / h:.6f}")
                coco[split]["annotations"].append({
                    "id": ann_id, "image_id": idx, "category_id": b.class_id,
                    "bbox": [b.x, b.y, b.w, b.h], "area": b.w * b.h, "iscrowd": 0,
                    **({"visibility": b.visibility, "truncation": b.truncation} if b.visibility is not None else {}),
                })
                ann_id += 1
            (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
            coco[split]["images"].append({"id": idx, "file_name": f"{name}.png", "width": w, "height": h})

            # Manifeste : paramètres exacts de chaque image -> traçabilité et analyse d'erreurs
            manifest.write(json.dumps({"file": f"images/{split}/{name}.png", "split": split,
                                       **sample.plan.to_dict(), "objects": [o.__dict__ | {"cell": list(o.cell)}
                                                                            for o in sample.rendered]}) + "\n")
            report.add(sample, split)
            if preview and idx < 16:
                _save_preview(out, name, sample, cfg.classes)

    for s, data in coco.items():
        (out / f"annotations_{s}.json").write_text(json.dumps(data), encoding="utf-8")

    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(cfg.classes))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n", encoding="utf-8")

    write_report(report.build(engine.dedup), out)
    # Données brutes du rapport : permettent de refaire le rapport après fusion de lots (dataset-forge-parallel)
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in report.records:
            f.write(json.dumps(r, default=float) + "\n")
    used = {a for r in report.records for a in r["params"].get("assets", [])}
    if used and cfg.assets_dir:
        from .assets.catalog import Catalog, write_attribution
        write_attribution(Catalog(cfg.assets_dir), used, out)
    return out


def _save_preview(out: Path, name: str, sample, classes):
    prev_dir = out / "preview"
    prev_dir.mkdir(exist_ok=True)
    img = sample.image.convert("RGB")
    img = img.resize((img.width * 3, img.height * 3), Image.NEAREST)
    d = ImageDraw.Draw(img)
    colors = [(255, 60, 60), (60, 200, 255), (255, 210, 0), (120, 255, 120), (255, 120, 255)]
    for b in sample.boxes:
        col = (140, 140, 140) if b.ignore else colors[b.class_id % len(colors)]
        d.rectangle([b.x * 3, b.y * 3, (b.x + b.w) * 3, (b.y + b.h) * 3], outline=col, width=2)
        label = classes[b.class_id] + (f" {b.visibility:.0%}" if b.visibility is not None else "")
        d.text((b.x * 3 + 2, b.y * 3 + 2), label, fill=col)
    img.save(prev_dir / f"{name}.png")
