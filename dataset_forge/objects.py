"""Objets à détecter : formes ombrées procédurales ou découpes PNG réelles."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _shape_mask(kind: str, size: int, rng: np.random.Generator) -> Image.Image:
    """Masque 'L' de la forme, suréchantillonné x4 pour des bords anticrénelés."""
    s = size * 4
    aspect = rng.uniform(0.6, 1.4)
    w, h = (s, int(s * aspect)) if aspect < 1 else (int(s / aspect), s)
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    if kind == "circle":
        d.ellipse([0, 0, w - 1, h - 1], fill=255)
    elif kind == "rectangle":
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=int(min(w, h) * rng.uniform(0, 0.2)), fill=255)
    elif kind == "triangle":
        d.polygon([(w / 2, 0), (w - 1, h - 1), (0, h - 1)], fill=255)
    else:
        raise ValueError(f"Forme procédurale inconnue : {kind}")
    return mask.rotate(rng.uniform(-30, 30), expand=True, resample=Image.BICUBIC)


def procedural_object(kind: str, size: int, rng: np.random.Generator) -> Image.Image:
    """Objet RGBA avec couleur, ombrage directionnel et texture de surface."""
    mask = _shape_mask(kind, size, rng)
    w, h = mask.size
    base = rng.uniform(0.1, 0.95, size=3)
    # Ombrage : dégradé dans une direction aléatoire (simule une lumière)
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = (np.cos(ang) * xx / w + np.sin(ang) * yy / h)
    grad = (grad - grad.min()) / (np.ptp(grad) + 1e-6)
    shade = 0.55 + 0.6 * grad
    grain = rng.normal(1.0, 0.05, size=(h, w))
    rgb = np.clip(base[None, None, :] * (shade * grain)[..., None], 0, 1)
    obj = Image.fromarray((rgb * 255).astype(np.uint8), "RGB")
    obj.putalpha(mask.filter(ImageFilter.GaussianBlur(1.5)))
    obj = obj.crop(mask.getbbox())
    target = max(4, size)
    ratio = target / max(obj.size)
    return obj.resize((max(2, int(obj.width * ratio)), max(2, int(obj.height * ratio))), Image.LANCZOS)


class AssetLibrary:
    """Découpes réelles : <assets_dir>/<classe>/*.png (avec canal alpha)."""

    def __init__(self, root: str | None, classes: list[str]):
        self.items: dict[str, list[Path]] = {}
        if root and Path(root).is_dir():
            for c in classes:
                files = sorted((Path(root) / c).glob("*.png"))
                if files:
                    self.items[c] = files

    def has(self, cls: str) -> bool:
        return cls in self.items

    def sample(self, cls: str, size: int, rng: np.random.Generator) -> Image.Image:
        path = self.items[cls][rng.integers(len(self.items[cls]))]
        img = Image.open(path).convert("RGBA")
        if rng.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rng.uniform(-15, 15), expand=True, resample=Image.BICUBIC)
        bbox = img.getchannel("A").getbbox()
        if bbox:
            img = img.crop(bbox)
        ratio = size / max(img.size)
        return img.resize((max(2, int(img.width * ratio)), max(2, int(img.height * ratio))), Image.LANCZOS)


def make_object(cls: str, size: int, rng: np.random.Generator, assets: AssetLibrary) -> Image.Image:
    if assets.has(cls):
        return assets.sample(cls, size, rng)
    return procedural_object(cls, size, rng)
