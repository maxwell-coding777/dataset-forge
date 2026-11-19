"""dataset-forge-audit : contrôle d'un dataset généré, avant l'entraînement.

    uv run dataset-forge-audit --data output/bike_qqvga -c configs/bike3d.yaml

À grande échelle, on ne regarde pas 10 000 images. L'audit signale les cas douteux,
avec le fichier et la raison, et produit deux planches :
- audit_random.png  : tirage aléatoire (revue visuelle représentative)
- audit_flagged.png : cas signalés, boîtes dessinées et raison écrite

Règles (seuils lus dans la config quand elle est donnée) :
- taille hors bornes      proportion ou surface de boîte hors de object_size / min_box_area
- chevauchement fort      deux boîtes avec IoU > 0,5 (deux vélos difficiles à séparer)
- très masqué             visibilité < 0,35 (calculée au rendu, dans COCO)
- image peu exploitable   contraste très faible, ou image presque noire / blanche
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import ForgeConfig


def _font(size=11):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / max(a[2] * a[3] + b[2] * b[3] - inter, 1e-9)


def audit(data: Path, cfg: ForgeConfig | None = None, sample: int = 48, seed: int = 0) -> dict:
    W, H = cfg.size if cfg else (None, None)
    sizes = (cfg.render3d.get("object_size", {}) if cfg else {})
    areas = (cfg.render3d.get("min_box_area", {}) if cfg else {})
    classes = cfg.classes if cfg else None
    vis = {}
    for s in ("train", "val"):
        f = data / f"annotations_{s}.json"
        if f.exists():
            c = json.loads(f.read_text(encoding="utf-8"))
            names = {i["id"]: i["file_name"] for i in c["images"]}
            for a in c["annotations"]:
                if not a.get("ignore") and a.get("visibility") is not None:
                    vis.setdefault(f"{s}/{names[a['image_id']]}", []).append(a["visibility"])
    rows, flagged, reasons = [], [], Counter()
    for img_f in sorted((data / "images").rglob("*.png")):
        split = img_f.parent.name
        lab = data / "labels" / split / f"{img_f.stem}.txt"
        boxes = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                if line.strip():
                    c, x, y, w, h = line.split()
                    boxes.append((int(c), float(x), float(y), float(w), float(h)))
        g = np.asarray(Image.open(img_f).convert("L"), dtype=np.float32)
        why = []
        for c, x, y, w, h in boxes:
            name = classes[c] if classes and c < len(classes) else str(c)
            frac, area = max(w, h), w * h
            if name in sizes and not sizes[name][0] * 0.95 <= frac <= sizes[name][1] * 1.1:
                why.append(f"taille {frac:.2f} hors {sizes[name]}")
            if name in areas and area < areas[name] * 0.95:
                why.append(f"surface {area * 100:.1f} % < {areas[name] * 100:.0f} %")
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                iou = _iou(boxes[i][1:], boxes[j][1:])
                if iou > 0.5:
                    why.append(f"chevauchement IoU {iou:.2f}")
        v = vis.get(f"{split}/{img_f.name}", [])
        if v and min(v) < 0.35:
            why.append(f"très masqué (visibilité {min(v):.2f})")
        if g.std() < 10:
            why.append(f"contraste très faible (écart type {g.std():.1f})")
        if g.mean() < 15 or g.mean() > 240:
            why.append(f"image {'noire' if g.mean() < 15 else 'blanche'} (moyenne {g.mean():.0f})")
        rows.append((img_f, boxes))
        if why:
            flagged.append((img_f, boxes, why))
            reasons.update(r.split(" ")[0] for r in why)
    rnd = random.Random(seed)
    _sheet([(f, b, []) for f, b in rnd.sample(rows, min(sample, len(rows)))], data / "audit_random.png")
    if flagged:
        _sheet(flagged[:sample], data / "audit_flagged.png")
    n_boxes = sum(len(b) for _, b in rows)
    rep = {"images": len(rows), "boxes": n_boxes, "empty_images": sum(1 for _, b in rows if not b),
           "flagged_images": len(flagged), "reasons": dict(reasons),
           "flagged": [{"file": str(f.relative_to(data)), "why": w} for f, _, w in flagged]}
    lines = ["# Audit dataset-forge", "",
             f"- Images : **{rep['images']}**, boîtes : **{n_boxes}**, images sans objet : {rep['empty_images']}",
             f"- Images signalées : **{len(flagged)}** ({100 * len(flagged) / max(len(rows), 1):.1f} %)", ""]
    if reasons:
        lines += ["| Raison | Images |", "|---|---|"] + [f"| {k} | {v} |" for k, v in reasons.most_common()]
        lines += ["", "Planches : `audit_random.png` (tirage aléatoire), `audit_flagged.png` (cas signalés).", "",
                  "## Cas signalés", ""] + [f"- `{x['file']}` : {', '.join(x['why'])}" for x in rep["flagged"][:500]]
    (data / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (data / "audit.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return rep


def _sheet(items, dst: Path, cols: int = 6, z: int = 2):
    if not items:
        return
    font = _font()
    tiles = []
    for f, boxes, why in items:
        im = Image.open(f).convert("RGB")
        w, h = im.size
        t = im.resize((w * z, h * z), Image.NEAREST)
        d = ImageDraw.Draw(t)
        for _, x, y, bw, bh in boxes:
            d.rectangle([(x - bw / 2) * w * z, (y - bh / 2) * h * z, (x + bw / 2) * w * z, (y + bh / 2) * h * z],
                        outline=(255, 60, 60), width=2)
        d.rectangle([0, 0, t.width, 14], fill=(0, 0, 0))
        d.text((3, 1), f"{f.parent.name}/{f.name}  " + "; ".join(why)[:60], fill=(255, 230, 0), font=font)
        tiles.append(t)
    tw, th = tiles[0].size
    sheet = Image.new("RGB", (cols * (tw + 4), ((len(tiles) + cols - 1) // cols) * (th + 4)), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (tw + 4), (i // cols) * (th + 4)))
    sheet.save(dst)


def main(argv=None):
    p = argparse.ArgumentParser(prog="dataset-forge-audit", description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, help="Dataset généré")
    p.add_argument("-c", "--config", help="Config du dataset (seuils de taille et de surface)")
    p.add_argument("--sample", type=int, default=48, help="Images par planche")
    a = p.parse_args(argv)
    rep = audit(Path(a.data), ForgeConfig.from_yaml(a.config) if a.config else None, a.sample)
    print(f"{rep['images']} images, {rep['boxes']} boîtes, {rep['flagged_images']} image(s) signalée(s) "
          f"{rep['reasons'] or ''} -> {a.data}/audit.md")


if __name__ == "__main__":
    main()
