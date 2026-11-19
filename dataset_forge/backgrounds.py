"""Arrière-plans procéduraux réalistes (bruit fractal, horizon, textures)."""
from __future__ import annotations

import numpy as np
from PIL import Image


def fractal_noise(rng: np.random.Generator, w: int, h: int, octaves: int = 5) -> np.ndarray:
    """Bruit fractal 2D (somme d'octaves de bruit lissé) normalisé dans [0, 1]."""
    out = np.zeros((h, w), dtype=np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cells = 2 ** (o + 1)
        small = rng.random((cells + 1, cells + 1)).astype(np.float32)
        layer = np.asarray(
            Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        out += layer * amp
        total += amp
        amp *= 0.5
    out /= total
    return (out - out.min()) / (np.ptp(out) + 1e-6)


def _random_color(rng: np.random.Generator, lo: float = 0.15, hi: float = 0.85) -> np.ndarray:
    return rng.uniform(lo, hi, size=3).astype(np.float32)


def outdoor_scene(rng, w, h):
    """Ciel en dégradé + sol texturé séparés par un horizon irrégulier."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    horizon = int(h * rng.uniform(0.25, 0.6))
    sky_top = np.array([0.35, 0.55, 0.85]) * rng.uniform(0.7, 1.1)
    sky_bot = np.array([0.75, 0.82, 0.9]) * rng.uniform(0.8, 1.1)
    t = np.linspace(0, 1, h)[:, None, None]
    img[:] = sky_top * (1 - t) + sky_bot * t
    clouds = fractal_noise(rng, w, h, 4)[..., None]
    img = img * (1 - 0.35 * clouds) + 0.35 * clouds

    ground_col = _random_color(rng, 0.2, 0.6) * np.array([0.9, 1.0, 0.7])
    tex = fractal_noise(rng, w, h, 6)[..., None]
    ground = ground_col * (0.6 + 0.6 * tex)
    ridge = (fractal_noise(rng, w, 1, 4)[0] - 0.5) * h * 0.15
    rows = np.arange(h)[:, None]
    mask = (rows >= horizon + ridge[None, :])[..., None]
    return np.where(mask, ground, img)


def indoor_scene(rng, w, h):
    """Mur + sol avec texture, comme une pièce ou un entrepôt."""
    wall = _random_color(rng, 0.4, 0.9)
    floor = _random_color(rng, 0.2, 0.6)
    split = int(h * rng.uniform(0.4, 0.75))
    img = np.empty((h, w, 3), dtype=np.float32)
    img[:split] = wall
    img[split:] = floor
    tex = fractal_noise(rng, w, h, 6)[..., None]
    img *= 0.8 + 0.4 * tex
    if rng.random() < 0.5:  # lames de parquet / carrelage
        step = rng.integers(6, 20)
        img[split:, ::step] *= 0.8
    return img


def texture_scene(rng, w, h):
    """Texture organique colorée (herbe, roche, sable...)."""
    a, b = _random_color(rng), _random_color(rng)
    n = fractal_noise(rng, w, h, 6)[..., None]
    return a * (1 - n) + b * n


SCENES = {"outdoor": outdoor_scene, "indoor": indoor_scene, "texture": texture_scene}


def render_background(scene: str, rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    """Renvoie un fond float32 (h, w, 3) dans [0, 1] pour la scène demandée."""
    if scene not in SCENES:
        raise ValueError(f"Scène inconnue : {scene} (choix : {list(SCENES)})")
    return np.clip(SCENES[scene](rng, w, h), 0, 1).astype(np.float32)
