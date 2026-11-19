"""Dégradation capteur : du rendu propre à l'image d'une petite caméra QQVGA / QVGA.

Chaque effet reçoit une valeur explicite issue du plan (`camera:` dans la config),
ce qui rend chaque image traçable dans manifest.jsonl. Ordre physique :

0. atmosphère   brouillard / voile selon la profondeur, traînées de pluie
1. optique      distorsion en barillet, vignettage (lens shading), flou optique, bougé caméra
                -> appliqués à la résolution de rendu (suréchantillonnée)
2. pixels       intégration sur la surface du pixel : réduction par moyenne
                vers la résolution cible (160x120 ou 320x240)
3. capteur      exposition / auto-exposition, conversion mono (capteur N&B),
                bruit photonique + bruit de lecture + bruit de lignes, saturation
4. ISP          courbe de tons (gamma, contraste), niveau de noir relevé,
                renforcement de netteté (halos), quantification 8 bits, JPEG

Tous les paramètres sont optionnels : absents, l'effet est neutre.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)  # ITU-R 601, comme PIL "L"


def _to_pil(a: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "RGB")


def _to_np(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.float32) / 255.0


def _gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    """Flou gaussien en flottant (sans quantification 8 bits intermédiaire)."""
    if sigma <= 0.05:
        return a
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    pad = ((r, r), (0, 0), (0, 0))
    b = np.pad(a, pad, mode="reflect")
    b = sum(k[i] * b[i:i + a.shape[0]] for i in range(len(k)))
    b = np.pad(b, ((0, 0), (r, r), (0, 0)), mode="reflect")
    return sum(k[i] * b[:, i:i + a.shape[1]] for i in range(len(k)))


def _line_blur(a: np.ndarray, length: float, angle_deg: float) -> np.ndarray:
    """Bougé : moyenne le long d'un segment de `length` pixels (sous-pixel par interpolation)."""
    if length < 1.0:
        return a
    n = max(2, int(np.ceil(length)) * 2)
    th = np.radians(angle_deg)
    dx, dy = np.cos(th), np.sin(th)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    acc = np.zeros_like(a)
    for t in np.linspace(-length / 2, length / 2, n):
        x = np.clip(xx + t * dx, 0, w - 1)
        y = np.clip(yy + t * dy, 0, h - 1)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
        fx, fy = (x - x0)[..., None], (y - y0)[..., None]
        acc += ((a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy)
                + (a[y1, x0] * (1 - fx) + a[y1, x1] * fx) * fy)
    return acc / n


def _bilinear(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    return ((a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy) + (a[y1, x0] * (1 - fx) + a[y1, x1] * fx) * fy)


# Distorsion radiale (barillet, k > 0), coordonnées normalisées par la demi-diagonale :
#   source = d (1 + k |d|²) / (1 + k)   -> les coins restent aux coins, les bords se courbent.
def distort_image(a: np.ndarray, k: float) -> np.ndarray:
    if k <= 0:
        return a
    h, w = a.shape[:2]
    R = np.hypot(w / 2, h / 2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = (xx + 0.5 - w / 2) / R, (yy + 0.5 - h / 2) / R
    f = (1 + k * (dx * dx + dy * dy)) / (1 + k)
    return _bilinear(a, dx * f * R + w / 2 - 0.5, dy * f * R + h / 2 - 0.5)


def distort_points(x: np.ndarray, y: np.ndarray, size: tuple[int, int], k: float):
    """Position dans l'image distordue d'un point projeté (pixels, sans distorsion) : inverse de distort_image."""
    if k <= 0:
        return x, y
    w, h = size
    R = np.hypot(w / 2, h / 2)
    ux, uy = (np.asarray(x, float) - w / 2) / R, (np.asarray(y, float) - h / 2) / R
    ru = np.hypot(ux, uy) * (1 + k)
    rd = ru.copy()
    for _ in range(20):  # Newton : rd + k rd³ = ru (1 + k)
        rd = rd - (rd + k * rd ** 3 - ru) / (1 + 3 * k * rd ** 2)
    s = np.where(ru > 1e-9, rd / np.maximum(np.hypot(ux, uy), 1e-12), 1 + k)  # au centre : grandissement 1 + k
    return ux * s * R + w / 2, uy * s * R + h / 2


def downsample(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Intégration sur la surface du pixel : moyenne par blocs (BOX), pas d'anticrénelage « parfait »."""
    w, h = size
    if a.shape[1] == w and a.shape[0] == h:
        return a
    chans = [np.asarray(Image.fromarray(np.ascontiguousarray(a[..., c], dtype=np.float32), "F")
                        .resize((w, h), Image.BOX)) for c in range(a.shape[2])]
    return np.stack(chans, axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Optique (à la résolution de rendu ; `scale` = facteur de suréchantillonnage)
# ---------------------------------------------------------------------------

def apply_atmosphere(a: np.ndarray, cam: dict, rng: np.random.Generator, depth: np.ndarray | None = None,
                     scale: float = 1.0) -> np.ndarray:
    """Météo, avant l'objectif : brouillard / voile selon la profondeur, traînées de pluie.

    `depth` : carte de profondeur grossière (m, inf = ciel), suréchantillonnée ici à la taille de l'image.
    `fog_visibility` (m) : distance où il ne reste que 37 % du contraste (1 - e^-1 de voile).
    `rain` (0-1) : densité des traînées de pluie (gouttes éclairées, filées par la pose).
    """
    vis = float(cam.get("fog_visibility", 0.0))
    if vis > 0 and depth is not None:
        h, w = a.shape[:2]
        d = np.asarray(Image.fromarray(np.nan_to_num(depth, posinf=1e4).astype(np.float32), "F")
                       .resize((w, h), Image.BILINEAR))
        f = (1 - np.exp(-d / vis))[..., None]
        col = float(cam.get("fog_level", 0.7))
        a = a * (1 - f) + col * f
    rain = float(cam.get("rain", 0.0))
    if rain > 0:
        h, w = a.shape[:2]
        streaks = np.zeros((h, w), np.float32)
        n = int(rain * w * h / (40 * scale * scale))
        ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
        streaks[ys, xs] = rng.uniform(0.15, 0.45, n).astype(np.float32)
        ang = 90 + float(rng.normal(0, 8))  # chute presque verticale, un peu de vent
        streaks = _line_blur(streaks[..., None], float(rng.uniform(6, 14)) * scale, ang)[..., 0] * 6
        a = np.clip(a + streaks[..., None] * float(cam.get("rain_brightness", 0.5)), 0, 1)
    return a


def apply_optics(a: np.ndarray, cam: dict, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Les tailles (flou, bougé) sont exprimées en pixels de l'image FINALE."""
    a = distort_image(a, float(cam.get("distortion", 0.0)))  # objectif grand angle
    v = float(cam.get("vignette", 0.0))
    if v > 0:  # lens shading : atténuation radiale, coins à (1 - v) du centre
        h, w = a.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / np.sqrt(2)
        p = float(cam.get("vignette_power", 2.0))
        a = a * (1 - v * np.clip(r, 0, 1) ** p)[..., None]

    length = float(cam.get("motion_px", 0.0))
    if cam.get("motion_blur", False) and length < 1.0:  # ancien format booléen
        length = float(rng.uniform(2, 5))
    if length >= 1.0:  # bougé de la caméra (tout le champ)
        angle = float(cam.get("motion_angle", rng.normal(0, 20) if rng.random() < 0.7 else rng.normal(90, 20)))
        a = _line_blur(a, length * scale, angle)

    a = _gauss(a, float(cam.get("blur_sigma", 0.0)) * scale)
    return a


# ---------------------------------------------------------------------------
# 3-4. Capteur et ISP (à la résolution finale)
# ---------------------------------------------------------------------------

def apply_sensor(a: np.ndarray, cam: dict, rng: np.random.Generator, mono: bool = False) -> np.ndarray:
    # Exposition : gain fixe, puis auto-exposition pondérée au centre si demandée
    a = a * float(cam.get("exposure", 1.0))
    ae = cam.get("ae_target")
    if ae is not None:
        h, w = a.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        wgt = np.exp(-(((xx - w / 2) / (0.35 * w)) ** 2 + ((yy - h / 2) / (0.35 * h)) ** 2))
        lum = a @ LUMA
        a = a * float(ae) / max(float((lum * wgt).sum() / wgt.sum()), 1e-4)

    wb = float(cam.get("white_balance", 1.0))
    if not mono and wb != 1.0:
        a = a * np.array([wb, 1.0, 1.0 / wb], dtype=np.float32)
    if mono:  # capteur N&B : le bruit naît sur un seul canal
        a = np.repeat((a @ LUMA)[..., None], 3, axis=2)

    # Bruit : photonique (∝ √signal), lecture (constant), lignes (offset par ligne, CMOS bas coût)
    shot, read, row = float(cam.get("noise", 0.0)), float(cam.get("read_noise", -1.0)), float(cam.get("row_noise", 0.0))
    if read < 0:
        read = shot * 0.3
    if shot > 0 or read > 0 or row > 0:
        a = np.clip(a, 0, None)
        ch = 1 if mono else 3
        h, w = a.shape[:2]
        n = rng.normal(0, 1, (h, w, ch)).astype(np.float32) * np.sqrt(a[..., :ch]) * shot
        n += rng.normal(0, read, (h, w, ch)).astype(np.float32)
        if row > 0:
            n += rng.normal(0, row, (h, 1, 1)).astype(np.float32)
        a = a + (np.repeat(n, 3, axis=2) if mono else n)
    a = np.clip(a, 0, 1)  # saturation du capteur : hautes lumières brûlées

    # Courbe de tons : gamma (>1 écrase les ombres), contraste autour du gris moyen, noir relevé
    g = float(cam.get("gamma", 1.0))
    if g != 1.0:
        a = a ** g
    c = float(cam.get("contrast", 1.0))
    if c != 1.0:
        m = float(a.mean())
        a = np.clip((a - m) * c + m, 0, 1)
    bl = float(cam.get("black_level", 0.0))
    if bl > 0:
        a = bl + (1 - bl) * a

    # Débruitage de l'ISP (réduction de bruit spatiale) : lisse les aplats, épargne les contours.
    # Les petits capteurs le font tous ; sans lui, les zones planes gardent un grain désordonné irréaliste.
    dn = float(cam.get("denoise", 0.0))
    if dn > 0:
        sm = _gauss(a, float(cam.get("denoise_radius", 1.2)))
        g = np.abs(a - sm).mean(axis=2, keepdims=True)  # écart local : faible en aplat, fort sur un contour
        edge = np.clip(g / float(cam.get("denoise_edge", 0.04)), 0, 1)
        a = a * (1 - dn * (1 - edge)) + sm * dn * (1 - edge)

    # Renforcement de netteté de l'ISP : masque flou -> halos autour des contours
    s = float(cam.get("sharpen", 0.0))
    if s > 0:
        a = np.clip(a + s * (a - _gauss(a, float(cam.get("sharpen_radius", 1.0)))), 0, 1)

    q = cam.get("jpeg_quality")
    if q is not None and q < 100:
        buf = io.BytesIO()
        img = _to_pil(a)
        (img.convert("L") if mono else img).save(buf, "JPEG", quality=int(q))
        buf.seek(0)
        a = _to_np(Image.open(buf).convert("RGB"))

    return np.clip(a, 0, 1)


def apply_camera(a: np.ndarray, cam: dict, rng: np.random.Generator, mono: bool = False,
                 size: tuple[int, int] | None = None, depth: np.ndarray | None = None) -> np.ndarray:
    """Chaîne complète. `a` peut être suréchantillonnée : `size` = résolution finale (w, h)."""
    scale = 1.0 if size is None else a.shape[1] / size[0]
    a = apply_atmosphere(a, cam, rng, depth, scale)
    a = apply_optics(a, cam, rng, scale)
    if size is not None:
        a = downsample(a, size)
    return apply_sensor(a, cam, rng, mono)

