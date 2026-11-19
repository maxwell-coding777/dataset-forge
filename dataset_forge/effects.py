"""Effets caméra paramétrés : chaque effet reçoit une valeur explicite issue du plan."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter


def _to_pil(a: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "RGB")


def _to_np(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.float32) / 255.0


def apply_camera(a: np.ndarray, cam: dict, rng: np.random.Generator) -> np.ndarray:
    """Ordre physique : exposition -> optique (vignettage, flou) -> capteur (bruit) -> compression."""
    # Exposition, contraste, balance des blancs (chaud > 1, froid < 1)
    a = a * cam.get("exposure", 1.0)
    m = a.mean()
    a = (a - m) * cam.get("contrast", 1.0) + m
    wb = cam.get("white_balance", 1.0)
    a = a * np.array([wb, 1.0, 1.0 / wb], dtype=np.float32)

    v = cam.get("vignette", 0.0)
    if v > 0:
        h, w = a.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        a = a * (1 - v * np.clip(r / 1.4, 0, 1) ** 2)[..., None]

    sigma = cam.get("blur_sigma", 0.0)
    if sigma > 0.15:
        a = _to_np(_to_pil(a).filter(ImageFilter.GaussianBlur(float(sigma))))

    if cam.get("motion_blur", False):
        k = int(rng.integers(3, 6))
        axis = 1 if rng.random() < 0.7 else 0
        a = sum(np.roll(a, i - k // 2, axis=axis) for i in range(k)) / k

    noise = cam.get("noise", 0.0)
    if noise > 0:
        a = np.clip(a, 0, 1)
        a = a + rng.normal(0, 1, a.shape) * np.sqrt(a) * noise + rng.normal(0, noise * 0.3, a.shape)

    q = cam.get("jpeg_quality")
    if q is not None and q < 100:
        buf = io.BytesIO()
        _to_pil(a).save(buf, "JPEG", quality=int(q))
        buf.seek(0)
        a = _to_np(Image.open(buf).convert("RGB"))

    return np.clip(a, 0, 1)
