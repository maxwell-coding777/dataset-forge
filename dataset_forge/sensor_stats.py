"""dataset-forge-sensor : comparer le dataset généré aux images du capteur cible.

    uv run dataset-forge-sensor --ref chemin/images_capteur --gen output/street3d/images

Mesures par image (niveaux de gris, 0-255), puis médiane par jeu :
- vignettage      luminance des coins / luminance du centre
- noir, médiane, blanc   percentiles 1 %, 50 %, 99 %
- brûlé           part des pixels saturés (>= 250)
- contraste       écart type
- netteté         gradient moyen (plus faible = plus flou)
- bruit           écart type robuste du laplacien sur les zones planes
- halos           dépassement autour des contours forts (renforcement de netteté de l'ISP)

Le but n'est pas de copier une image, mais que les distributions du dataset
encadrent celles du capteur : la sortie indique pour chaque mesure si la
médiane du capteur tombe dans l'intervalle [p10, p90] du dataset.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".pgm", ".tif", ".tiff")


def image_stats(img: Image.Image) -> dict[str, float]:
    g = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = g.shape
    cy, cx, k = h // 2, w // 2, max(4, min(h, w) // 6)
    center = g[cy - k:cy + k, cx - k:cx + k].mean()
    corners = np.mean([g[:k, :k].mean(), g[:k, -k:].mean(), g[-k:, :k].mean(), g[-k:, -k:].mean()])
    gx, gy = np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0))
    grad = (gx[:-1, :] + gy[:, :-1]) / 2
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    flat = grad[:-1, :-1] < np.percentile(grad, 30)  # zones planes : le laplacien y mesure surtout le bruit
    noise = float(1.4826 * np.median(np.abs(lap[flat] - np.median(lap[flat])))) / np.sqrt(20) if flat.any() else 0.0
    # Halos : autour des contours forts, valeurs qui sortent de l'enveloppe locale (min/max 5x5 lissé)
    edges = grad > np.percentile(grad, 95)
    halo = float(np.mean(np.abs(lap[edges[:-1, :-1]]))) / max(float(np.mean(grad[edges])), 1e-3) if edges.any() else 0.0
    return {
        "vignetting": float(corners / max(center, 1e-3)),
        "black_p1": float(np.percentile(g, 1)),
        "median": float(np.median(g)),
        "white_p99": float(np.percentile(g, 99)),
        "clipped_pct": float((g >= 250).mean() * 100),
        "contrast_std": float(g.std()),
        "sharpness": float(grad.mean()),
        "noise": noise,
        "halo": halo,
    }


def folder_stats(path: Path, limit: int = 2000) -> list[dict]:
    files = sorted(f for f in path.rglob("*") if f.suffix.lower() in EXTS)[:limit]
    return [image_stats(Image.open(f)) for f in files]


def summarize(rows: list[dict]) -> dict[str, tuple[float, float, float]]:
    keys = rows[0].keys() if rows else []
    return {k: tuple(float(np.percentile([r[k] for r in rows], q)) for q in (10, 50, 90)) for k in keys}


def compare(ref: Path, gen: Path) -> str:
    r, g = folder_stats(ref), folder_stats(gen)
    if not r or not g:
        raise SystemExit(f"Aucune image trouvée ({len(r)} capteur, {len(g)} générées)")
    sr, sg = summarize(r), summarize(g)
    lines = [f"Capteur : {len(r)} images  |  Dataset : {len(g)} images", "",
             f"{'mesure':14} {'capteur (méd.)':>15} {'dataset p10':>12} {'p50':>8} {'p90':>8}  couvert",
             "-" * 72]
    for k in sr:
        ref_med = sr[k][1]
        lo, med, hi = sg[k]
        ok = "oui" if lo <= ref_med <= hi else ("trop bas" if ref_med > hi else "trop haut")
        lines.append(f"{k:14} {ref_med:15.3f} {lo:12.3f} {med:8.3f} {hi:8.3f}  {ok if ok == 'oui' else 'dataset ' + ok}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="dataset-forge-sensor", description=__doc__.split("\n")[0])
    p.add_argument("--ref", required=True, help="Dossier d'images du capteur cible")
    p.add_argument("--gen", required=True, help="Dossier d'images générées (ex. output/street3d/images)")
    a = p.parse_args(argv)
    print(compare(Path(a.ref), Path(a.gen)))


if __name__ == "__main__":
    main()
