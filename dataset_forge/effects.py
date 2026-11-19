"""Effets photométriques pour imiter une vraie caméra basse résolution."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter


def _to_pil(a: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "RGB")


def _to_np(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.float32) / 255.0


def lighting(a, rng):
    """Exposition, contraste, balance des blancs."""
    a = a * rng.uniform(0.6, 1.3)
    mean = a.mean()
    a = (a - mean) * rng.uniform(0.75, 1.25) + mean
    return a * rng.uniform(0.9, 1.1, size=3)


def vignette(a, rng):
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    return a * (1 - rng.uniform(0.15, 0.45) * np.clip(r / 1.4, 0, 1) ** 2)[..., None]


def blur(a, rng):
    return _to_np(_to_pil(a).filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0))))


def motion_blur(a, rng):
    k = int(rng.integers(3, 6))
    horizontal = rng.random() < 0.7
    out = np.zeros_like(a)
    for i in range(k):
        shift = i - k // 2
        out += np.roll(a, shift, axis=1 if horizontal else 0)
    return out / k


def sensor_noise(a, rng):
    """Bruit de capteur : grenaille (dépend de la luminosité) + bruit de lecture."""
    shot = rng.normal(0, 1, a.shape) * np.sqrt(np.clip(a, 0, 1)) * rng.uniform(0.01, 0.05)
    read = rng.normal(0, rng.uniform(0.003, 0.02), a.shape)
    return a + shot + read


def jpeg(a, rng):
    buf = io.BytesIO()
    _to_pil(a).save(buf, "JPEG", quality=int(rng.integers(35, 90)))
    buf.seek(0)
    return _to_np(Image.open(buf).convert("RGB"))


# Ordre réaliste : optique -> capteur -> compression
PIPELINE = [
    ("lighting", lighting),
    ("vignette", vignette),
    ("blur", blur),
    ("motion_blur", motion_blur),
    ("sensor_noise", sensor_noise),
    ("jpeg", jpeg),
]


def apply_camera_effects(a: np.ndarray, rng: np.random.Generator, probs: dict) -> np.ndarray:
    for name, fn in PIPELINE:
        if rng.random() < probs.get(name, 0.0):
            a = fn(a, rng)
    return np.clip(a, 0, 1)
