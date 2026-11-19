"""Augmentation pendant l'entraînement, calée sur le capteur (Albumentations).

Le rendu fixe une dégradation par image ; l'augmentation en ajoute à chaque époque, sans re-rendre,
dans les mêmes ordres de grandeur que la config `camera:` (les plages sont lues dans la config).
Les boîtes YOLO suivent les transformations géométriques (miroir, recadrage, distorsion).

En ligne (boucle d'entraînement) :

    from dataset_forge.augment import sensor_augmentations
    aug = sensor_augmentations("configs/bike3d.yaml")
    out = aug(image=img, bboxes=yolo_boxes, class_labels=classes)

Hors ligne (copies augmentées du jeu d'entraînement, la validation est laissée intacte) :

    uv sync --extra train
    uv run dataset-forge-augment -c configs/bike3d.yaml --data output/bike_qqvga --copies 2 -o output/bike_aug
    uv run dataset-forge-augment -c configs/bike3d.yaml --data output/bike_qqvga --preview aug.png
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import ForgeConfig


def _range(spec: dict | None):
    if not spec:
        return None
    t = spec.get("type")
    if t in ("uniform", "loguniform", "int_uniform"):
        return float(spec["low"]), float(spec["high"])
    if t == "constant":
        return float(spec["value"]), float(spec["value"])
    return None


def sensor_augmentations(config, strength: float = 0.5, p: float = 0.5, min_visibility: float = 0.6):
    """Chaîne Albumentations dont les amplitudes sont une fraction (`strength`) des plages de `camera:`.

    `min_visibility` : une boîte qui perd plus de 40 % de sa surface (recadrage) est retirée.
    """
    try:
        import albumentations as A
    except ImportError as e:
        raise RuntimeError("Installer Albumentations : uv sync --extra train") from e

    cfg = ForgeConfig.from_yaml(config) if isinstance(config, (str, Path)) else config
    cam, s = cfg.camera, float(strength)

    class Vignette(A.ImageOnlyTransform):
        """Vignettage supplémentaire (lens shading), même profil que effects.apply_optics."""

        def __init__(self, limit: float, p: float = 0.5):
            super().__init__(p=p)
            self.limit = limit

        def get_params_dependent_on_data(self, params, data):
            return {"v": float(np.random.uniform(0, self.limit))}

        def apply(self, img, v=0.0, **_):
            h, w = img.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w]
            r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / np.sqrt(2)
            k = (1 - v * np.clip(r, 0, 1) ** 2)[..., None] if img.ndim == 3 else 1 - v * np.clip(r, 0, 1) ** 2
            return np.clip(img.astype(np.float32) * k, 0, 255).astype(img.dtype)

    tf = [
        A.HorizontalFlip(p=0.5),  # vélos de profil dans les deux sens
        A.Affine(scale=(1 - 0.15 * s, 1 + 0.15 * s), translate_percent=(-0.08 * s, 0.08 * s),
                 rotate=(-6 * s, 6 * s), border_mode=4, p=p),  # bord réfléchi : pas de cadre noir artificiel
    ]
    dist = _range(cam.get("distortion"))
    if dist and dist[1] > 0:
        d = 0.3 * s * dist[1]
        tf.append(A.OpticalDistortion(distort_limit=(-d, d), p=p * 0.5))
    vig = _range(cam.get("vignette"))
    if vig:
        tf.append(Vignette(limit=0.5 * s * vig[1], p=p))
    blur = _range(cam.get("blur_sigma"))
    if blur:
        tf.append(A.GaussianBlur(blur_limit=0, sigma_limit=(0.1, max(0.2, s * blur[1])), p=p))
    mot = _range(cam.get("motion_px"))
    if mot and mot[1] >= 1:
        k = max(3, int(2 * round(s * mot[1]) + 1))
        tf.append(A.MotionBlur(blur_limit=(3, k), angle_range=(0, 360), p=p * 0.5))
    gam = _range(cam.get("gamma"))
    g = 0.3 * s if gam is None else 0.5 * s * (gam[1] - gam[0])
    tf.append(A.RandomGamma(gamma_limit=(100 * (1 - g), 100 * (1 + g)), p=p))
    tf.append(A.RandomBrightnessContrast(brightness_limit=0.15 * s, contrast_limit=0.25 * s, p=p))
    noise = _range(cam.get("noise"))
    if noise:
        tf.append(A.GaussNoise(std_range=(0.0, 2 * s * noise[1]), per_channel=cfg.color_mode != "grayscale", p=p))
    jpg = _range(cam.get("jpeg_quality"))
    if jpg:
        tf.append(A.ImageCompression(quality_range=(int(jpg[0]), 100), p=p * 0.5))
    if cfg.color_mode == "grayscale":
        tf.append(A.ToGray(num_output_channels=3, p=1.0))  # capteur N&B : rien ne réintroduit de couleur
    # Même règle que le rendu : une boîte réduite sous la surface minimale n'est plus comptée
    W, H = cfg.size
    min_area = min(cfg.render3d.get("min_box_area", {}).values(), default=0.0) * W * H
    return A.Compose(tf, bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"],
                                                  min_visibility=min_visibility, min_area=min_area, clip=True))


def _read_yolo(path: Path):
    boxes, labels = [], []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                c, *b = line.split()
                boxes.append([float(x) for x in b])
                labels.append(int(c))
    return boxes, labels


def augment_sample(aug, img: Image.Image, boxes, labels):
    out = aug(image=np.asarray(img.convert("RGB")), bboxes=boxes, class_labels=labels)
    im = Image.fromarray(out["image"])
    return (im.convert("L") if img.mode == "L" else im), [list(b) for b in out["bboxes"]], list(out["class_labels"])


def offline(cfg, data: Path, out: Path, copies: int, strength: float):
    """Copie le dataset et ajoute `copies` versions augmentées de chaque image d'entraînement."""
    aug = sensor_augmentations(cfg, strength)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(data, out, ignore=shutil.ignore_patterns("shards", "preview"))
    imgs = sorted((data / "images" / "train").glob("*.png"))
    n = 0
    for f in imgs:
        boxes, labels = _read_yolo(data / "labels" / "train" / f"{f.stem}.txt")
        img = Image.open(f)
        for k in range(copies):
            im, b, l = augment_sample(aug, img, boxes, labels)
            name = f"{f.stem}_aug{k}"
            im.save(out / "images" / "train" / f"{name}.png")
            (out / "labels" / "train" / f"{name}.txt").write_text(
                "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, (x, y, w, h) in zip(l, b)), encoding="utf-8")
            n += 1
    yaml_txt = (out / "data.yaml").read_text(encoding="utf-8").splitlines()
    yaml_txt[0] = f"path: {out.resolve()}"
    (out / "data.yaml").write_text("\n".join(yaml_txt) + "\n", encoding="utf-8")
    print(f"{len(imgs)} images d'entraînement + {n} copies augmentées dans {out}/ (validation inchangée)")


def preview(cfg, data: Path, dst: Path, strength: float, n: int = 6, variants: int = 4):
    """Planche : chaque ligne = une image d'origine puis `variants` tirages augmentés, boîtes dessinées."""
    aug = sensor_augmentations(cfg, strength)
    imgs = sorted((data / "images" / "train").glob("*.png"))[:n]
    z = 2
    rows = []
    for f in imgs:
        boxes, labels = _read_yolo(data / "labels" / "train" / f"{f.stem}.txt")
        img = Image.open(f)
        tiles = [(img, boxes)] + [augment_sample(aug, img, boxes, labels)[:2] for _ in range(variants)]
        row = []
        for im, bb in tiles:
            w, h = im.size
            t = im.convert("RGB").resize((w * z, h * z), Image.NEAREST)
            d = ImageDraw.Draw(t)
            for x, y, bw, bh in bb:
                d.rectangle([(x - bw / 2) * w * z, (y - bh / 2) * h * z, (x + bw / 2) * w * z, (y + bh / 2) * h * z],
                            outline=(255, 60, 60), width=2)
            row.append(t)
        rows.append(row)
    tw, th = rows[0][0].size
    sheet = Image.new("RGB", ((variants + 1) * (tw + 4), len(rows) * (th + 4)), (255, 255, 255))
    for i, row in enumerate(rows):
        for j, t in enumerate(row):
            sheet.paste(t, (j * (tw + 4), i * (th + 4)))
    sheet.save(dst)
    print(f"Planche : {dst} (colonne 1 = image d'origine)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="dataset-forge-augment", description=__doc__.split("\n")[0])
    p.add_argument("-c", "--config", required=True, help="Config du dataset (plages de camera:)")
    p.add_argument("--data", required=True, help="Dataset généré (images/ et labels/)")
    p.add_argument("-o", "--output-dir", help="Dataset de sortie avec les copies augmentées")
    p.add_argument("--copies", type=int, default=2)
    p.add_argument("--strength", type=float, default=0.5, help="Fraction des plages de camera: (0 à 1)")
    p.add_argument("--preview", help="Écrire une planche d'aperçu (PNG) au lieu d'un dataset")
    a = p.parse_args(argv)
    cfg = ForgeConfig.from_yaml(a.config)
    if a.preview:
        preview(cfg, Path(a.data), Path(a.preview), a.strength)
    elif a.output_dir:
        offline(cfg, Path(a.data), Path(a.output_dir), a.copies, a.strength)
    else:
        p.error("préciser -o (dataset augmenté) ou --preview (planche)")


if __name__ == "__main__":
    main()
