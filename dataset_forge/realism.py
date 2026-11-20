"""dataset-forge-realism : qu'est-ce qui distingue nos images de celles du capteur ?

    uv run dataset-forge-realism --ref <images capteur> --gen output/bike3d/images -o output/realism

Fonctionne avec très peu d'images réelles (quelques-unes suffisent pour une première indication) :
on compare des MORCEAUX de 32x32 px plutôt que des images entières.

1. Descripteurs interprétables par morceau : luminosité, contraste, détail fin (laplacien),
   contours (force et directions), spectre (part d'énergie par bande de fréquence), texture locale
   (motifs binaires locaux), bruit (écart robuste du laplacien en zone plane), blocs JPEG, lignes.
2. Pour chaque descripteur : AUC réel / synthétique (0,5 = aucune différence) et sens de l'écart.
3. Régression logistique sur tous les descripteurs, validée en laissant de côté UNE image réelle
   entière à la fois (et une partie des images synthétiques) : AUC hors échantillon.
   0,5 = indiscernables ; 1,0 = parfaitement séparables.
4. Cartes : probabilité « synthétique » de chaque morceau, sur les images réelles et générées ;
   galerie des morceaux générés les plus faciles à démasquer.

Les images réelles plus grandes que la résolution du dataset sont réduites (moyenne par blocs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".pgm", ".tif", ".tiff")
P, STRIDE = 32, 16

FEATURES = [
    ("luminosité moyenne", "mean"), ("contraste (écart type)", "std"), ("noirs (p5)", "p5"), ("blancs (p95)", "p95"),
    ("détail fin (|laplacien|)", "lap"), ("bruit (zones planes)", "noise"), ("force des contours", "grad"),
    # ori_h : gradient horizontal = contour VERTICAL ; ori_v : gradient vertical = contour HORIZONTAL
    ("contours : dispersion", "grad_std"), ("contours verticaux", "ori_h"), ("contours horizontaux", "ori_v"),
    ("contours obliques", "ori_d"), ("énergie basses fréquences", "f_low"), ("énergie moyennes fréquences", "f_mid"),
    ("énergie hautes fréquences", "f_high"), ("pente du spectre", "f_slope"), ("texture : uniformité (LBP plat)", "lbp_flat"),
    ("texture : bords / coins (LBP)", "lbp_edge"), ("texture : désordre (LBP non uniforme)", "lbp_noise"),
    ("blocs JPEG 8x8", "block"), ("bruit de lignes", "rows"), ("entropie locale", "entropy"),
]


def load_gray(f: Path, size=None) -> np.ndarray:
    im = Image.open(f).convert("L")
    if size and im.size != size:
        im = im.resize(size, Image.BOX)
    return np.asarray(im, dtype=np.float32) / 255.0


def _lbp(g):
    c = g[1:-1, 1:-1]
    nb = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    bits = np.stack([(n >= c + 0.01) for n in nb], -1).astype(np.int8)
    trans = np.abs(np.diff(np.concatenate([bits, bits[..., :1]], -1), axis=-1)).sum(-1)
    ones = bits.sum(-1)
    uniform = trans <= 2
    return float(np.mean(uniform & ((ones == 0) | (ones == 8)))), float(np.mean(uniform & (ones > 0) & (ones < 8))), \
        float(np.mean(~uniform))


def patch_features(p: np.ndarray) -> np.ndarray:
    gx, gy = np.diff(p, axis=1)[:-1, :], np.diff(p, axis=0)[:, :-1]
    mag = np.hypot(gx, gy)
    ang = np.mod(np.degrees(np.arctan2(gy, gx)), 180)
    w = mag / (mag.sum() + 1e-6)
    ori_h = float(w[(ang < 22.5) | (ang >= 157.5)].sum())  # gradient horizontal = contour vertical, et inversement
    ori_v = float(w[(ang >= 67.5) & (ang < 112.5)].sum())
    lap = 4 * p[1:-1, 1:-1] - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]
    flat = mag[:-1, :-1] <= np.percentile(mag, 40)
    noise = float(1.4826 * np.median(np.abs(lap[flat]))) if flat.any() else 0.0
    f = np.abs(np.fft.fftshift(np.fft.fft2((p - p.mean()) * np.outer(np.hanning(P), np.hanning(P))))) ** 2
    yy, xx = np.mgrid[-P // 2:P // 2, -P // 2:P // 2]
    r = np.hypot(xx, yy)
    tot = f[r > 0].sum() + 1e-9
    bands = [f[(r > 0) & (r <= 4)].sum() / tot, f[(r > 4) & (r <= 9)].sum() / tot, f[r > 9].sum() / tot]
    rb = np.arange(2, 15)
    prof = np.array([f[(r >= k) & (r < k + 1)].mean() + 1e-12 for k in rb])
    slope = float(np.polyfit(np.log(rb), np.log(prof), 1)[0])
    lf, le, ln = _lbp(p)
    q = (p * 255).astype(np.int16)
    edge_cols = [c for c in range(1, P) if c % 8 == 0]
    block = float(np.mean([np.abs(q[:, c] - q[:, c - 1]).mean() for c in edge_cols]) /
                  (np.abs(np.diff(q, axis=1)).mean() + 1e-3))
    rows = float(np.std(p.mean(1) - np.convolve(p.mean(1), np.ones(5) / 5, mode="same")))
    hist = np.histogram(p, bins=16, range=(0, 1))[0] / p.size
    ent = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    return np.array([p.mean(), p.std(), np.percentile(p, 5), np.percentile(p, 95), np.abs(lap).mean(), noise,
                     mag.mean(), mag.std(), ori_h, ori_v, 1 - ori_h - ori_v, *bands, slope, lf, le, ln, block, rows, ent],
                    dtype=np.float64)


def image_patches(g: np.ndarray):
    h, w = g.shape
    for y in range(0, h - P + 1, STRIDE):
        for x in range(0, w - P + 1, STRIDE):
            yield (x, y), g[y:y + P, x:x + P]


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    s = np.concatenate([pos, neg])
    ranks = np.empty(len(s))
    ranks[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _logreg(X, y, l2=1.0, iters=600, lr=0.2, w_pos=1.0):
    w, b = np.zeros(X.shape[1]), 0.0
    sw = np.where(y == 1, w_pos, 1.0)
    for _ in range(iters):
        z = np.clip(X @ w + b, -30, 30)
        pr = 1 / (1 + np.exp(-z))
        g = (pr - y) * sw
        w -= lr * (X.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return w, b


def analyse(ref: Path, gen: Path, out: Path, max_gen: int = 200, seed: int = 0) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    gen_files = sorted(f for f in gen.rglob("*") if f.suffix.lower() in EXTS)[:max_gen]
    size = Image.open(gen_files[0]).size
    ref_files = sorted(f for f in ref.rglob("*") if f.suffix.lower() in EXTS)
    rows = []  # (label 1 = synthétique, groupe, fichier, (x, y), features)
    for k, f in enumerate(ref_files):
        for xy, p in image_patches(load_gray(f, size)):
            rows.append((0, k, f, xy, patch_features(p)))
    rng = np.random.default_rng(seed)
    for i, f in enumerate(gen_files):
        for xy, p in image_patches(load_gray(f, size)):
            rows.append((1, i % len(ref_files), f, xy, patch_features(p)))
    y = np.array([r[0] for r in rows])
    grp = np.array([r[1] for r in rows])
    X = np.stack([r[4] for r in rows])
    # 1. Chaque descripteur seul
    uni = []
    for j, (name, key) in enumerate(FEATURES):
        a = _auc(X[y == 1, j], X[y == 0, j])
        uni.append({"descripteur": name, "auc": round(max(a, 1 - a), 3),
                    "synthétique": "plus élevé" if a > 0.5 else "plus faible",
                    "réel_médiane": float(np.median(X[y == 0, j])), "synth_médiane": float(np.median(X[y == 1, j]))})
    uni.sort(key=lambda d: -d["auc"])
    # 2. Combinaison : validation en laissant de côté une image réelle (et 1/n des images générées)
    score = np.zeros(len(y))
    for k in range(len(ref_files)):
        te = grp == k
        mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-9
        Xt = (X - mu) / sd
        w, b = _logreg(Xt[~te], y[~te], w_pos=(y[~te] == 0).sum() / max((y[~te] == 1).sum(), 1))
        score[te] = 1 / (1 + np.exp(-np.clip(Xt[te] @ w + b, -30, 30)))
    auc = _auc(score[y == 1], score[y == 0])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    w_all, _ = _logreg((X - mu) / sd, y, w_pos=(y == 0).sum() / max((y == 1).sum(), 1))
    weights = sorted(({"descripteur": FEATURES[j][0], "poids": round(float(w_all[j]), 3)} for j in range(len(FEATURES))),
                     key=lambda d: -abs(d["poids"]))
    per_real = [{"image": f.name, "p_synth_moyenne": round(float(score[(y == 0) & (grp == k)].mean()), 3)}
                for k, f in enumerate(ref_files)]
    _maps(rows, score, ref_files, gen_files, size, out)
    rep = {"images_reelles": len(ref_files), "images_generees": len(gen_files), "morceaux_reels": int((y == 0).sum()),
           "morceaux_generes": int((y == 1).sum()), "auc_combine": round(auc, 3), "descripteurs": uni,
           "poids_classifieur": weights, "par_image_reelle": per_real}
    (out / "realism.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    _write_md(rep, out)
    return rep


def _font(size=11):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _maps(rows, score, ref_files, gen_files, size, out: Path, z: int = 3):
    """Carte de probabilité « synthétique » (rouge = facile à démasquer) superposée aux images."""
    W, H = size
    by_file: dict = {}
    for (lab, _, f, xy, _), s in zip(rows, score):
        by_file.setdefault(f, []).append((xy, s))

    def overlay(f):
        g = Image.fromarray((load_gray(f, size) * 255).astype(np.uint8)).convert("RGB").resize((W * z, H * z), Image.NEAREST)
        acc, cnt = np.full((H, W), 0.5), np.zeros((H, W))
        for (x, y), s in by_file[f]:
            if not cnt[y:y + P, x:x + P].any():
                acc[y:y + P, x:x + P] = 0.0
            acc[y:y + P, x:x + P] = np.where(cnt[y:y + P, x:x + P] > 0, acc[y:y + P, x:x + P], 0.0) + s
            cnt[y:y + P, x:x + P] += 1
        acc = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.5)  # bords non couverts : neutre
        cnt = np.ones_like(cnt)
        m = np.asarray(Image.fromarray((acc / cnt * 255).astype(np.uint8)).resize((W * z, H * z), Image.BILINEAR)) / 255
        a = np.asarray(g, dtype=np.float32)
        red = np.stack([np.full_like(m, 255), np.zeros_like(m), np.zeros_like(m)], -1)
        blue = np.stack([np.zeros_like(m), np.full_like(m, 90), np.full_like(m, 255)], -1)
        tint = np.where(m[..., None] > 0.5, red, blue)
        alpha = (np.abs(m - 0.5) * 2 * 0.55)[..., None]
        return Image.fromarray((a * (1 - alpha) + tint * alpha).astype(np.uint8))

    gen_sorted = sorted(gen_files, key=lambda f: -np.mean([s for _, s in by_file[f]]))
    for name, files in (("realism_reel.png", ref_files), ("realism_genere.png", gen_sorted[:8])):
        tiles = [overlay(f) for f in files]
        cols = 4
        sh = Image.new("RGB", (cols * (W * z + 4), ((len(tiles) + cols - 1) // cols) * (H * z + 4)), (255, 255, 255))
        for i, t in enumerate(tiles):
            sh.paste(t, ((i % cols) * (W * z + 4), (i // cols) * (H * z + 4)))
        sh.save(out / name)
    # Morceaux générés les plus démasquables, à côté de morceaux réels typiques
    gen_rows = [(s, r) for r, s in zip(rows, score) if r[0] == 1]
    gen_rows.sort(key=lambda t: -t[0])
    real_rows = [(s, r) for r, s in zip(rows, score) if r[0] == 0]
    real_rows.sort(key=lambda t: t[0])
    k = 16
    sh = Image.new("RGB", (k * (P * 3 + 4), 2 * (P * 3 + 4) + 30), (255, 255, 255))
    d = ImageDraw.Draw(sh)
    for row_i, items in enumerate((gen_rows[:k], real_rows[:k])):
        for i, (s, r) in enumerate(items):
            (x, y), f = r[3], r[2]
            p = Image.fromarray((load_gray(f, size)[y:y + P, x:x + P] * 255).astype(np.uint8)).resize((P * 3, P * 3), Image.NEAREST)
            sh.paste(p.convert("RGB"), (i * (P * 3 + 4), 15 + row_i * (P * 3 + 15)))
    d.text((2, 0), "générés les plus faciles à démasquer", fill=(150, 0, 0), font=_font())
    d.text((2, P * 3 + 17), "réels les plus « réels »", fill=(0, 60, 150), font=_font())
    sh.save(out / "realism_morceaux.png")


def _write_md(rep: dict, out: Path):
    a = rep["auc_combine"]
    verdict = ("indiscernables" if a < 0.6 else "proches" if a < 0.75 else "distinguables" if a < 0.9
               else "très faciles à distinguer")
    lines = ["# Écart réel / synthétique", "",
             f"{rep['images_reelles']} images capteur ({rep['morceaux_reels']} morceaux 32x32) contre "
             f"{rep['images_generees']} images générées ({rep['morceaux_generes']} morceaux).", "",
             f"**AUC combinée (hors échantillon, une image réelle laissée de côté à la fois) : {a}** -> {verdict}.",
             "0,5 = indiscernables ; 1,0 = parfaitement séparables. Avec peu d'images réelles, c'est une indication.", "",
             "## Descripteurs les plus révélateurs", "",
             "| Descripteur | AUC seul | Synthétique | Médiane réel | Médiane généré |", "|---|---|---|---|---|"]
    for d in rep["descripteurs"]:
        lines.append(f"| {d['descripteur']} | {d['auc']} | {d['synthétique']} | {d['réel_médiane']:.4f} | {d['synth_médiane']:.4f} |")
    lines += ["", "## Probabilité « synthétique » moyenne des morceaux de chaque image réelle", ""]
    lines += [f"- {d['image']} : {d['p_synth_moyenne']}" for d in rep["par_image_reelle"]]
    lines += ["", "Cartes : `realism_reel.png`, `realism_genere.png` (rouge = paraît synthétique, bleu = paraît réel) ; "
              "`realism_morceaux.png`."]
    (out / "realism.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(prog="dataset-forge-realism", description=__doc__.split("\n")[0])
    p.add_argument("--ref", required=True, help="Dossier d'images du capteur")
    p.add_argument("--gen", required=True, help="Dossier d'images générées")
    p.add_argument("-o", "--output-dir", default="output/realism")
    p.add_argument("--max-gen", type=int, default=200)
    a = p.parse_args(argv)
    rep = analyse(Path(a.ref), Path(a.gen), Path(a.output_dir), a.max_gen)
    print(f"AUC combinée : {rep['auc_combine']} ({rep['morceaux_reels']} morceaux réels, {rep['morceaux_generes']} générés)")
    for d in rep["descripteurs"][:8]:
        print(f"  {d['auc']:.3f}  {d['descripteur']:40} synthétique {d['synthétique']}")
    print(f"Rapport : {a.output_dir}/realism.md")


if __name__ == "__main__":
    main()
