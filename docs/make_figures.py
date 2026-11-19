"""Regénère les figures du README à partir d'un dataset 3D rendu avec `keep_clean_dir`.

    # copie de configs/street3d.yaml avec, sous render3d :  keep_clean_dir: output/figures/clean
    uv run dataset-forge -c output/figures.yaml -n 24 -o output/figures
    uv run python docs/make_figures.py output/figures

Produit :
- docs/preview3d.png    : images finales (taille réelle x3, pixels visibles) avec les boîtes
- docs/degradation.png  : étapes de la dégradation capteur sur une même image
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_forge.effects import apply_optics, apply_sensor, downsample  # noqa: E402

DOCS = Path(__file__).resolve().parent
COLORS = [(255, 70, 70), (70, 200, 255), (255, 210, 60), (120, 255, 120)]
ZOOM = 3


def _font(size=13):
    """Police TrueType (accents) si disponible, sinon police intégrée de PIL."""
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def load(out: Path):
    recs = [json.loads(line) for line in (out / "manifest.jsonl").open(encoding="utf-8")]
    return recs


def boxes(out: Path, rec):
    lab = out / rec["file"].replace("images/", "labels/").rsplit(".", 1)[0]
    f = Path(str(lab) + ".txt")
    if not f.exists():
        return []
    return [tuple(float(x) for x in ln.split()) for ln in f.read_text().splitlines() if ln.strip()]


def preview(out: Path, recs, n=8, cols=4, name="preview3d.png"):
    recs = sorted(recs, key=lambda r: -len(boxes(out, r)))[:n]
    tiles = []
    for r in recs:
        im = Image.open(out / r["file"]).convert("RGB")
        w, h = im.size
        im = im.resize((w * ZOOM, h * ZOOM), Image.NEAREST)
        d = ImageDraw.Draw(im)
        for c, cx, cy, bw, bh in boxes(out, r):
            x0, y0 = (cx - bw / 2) * w * ZOOM, (cy - bh / 2) * h * ZOOM
            d.rectangle([x0, y0, x0 + bw * w * ZOOM, y0 + bh * h * ZOOM], outline=COLORS[int(c) % 4], width=2)
        tiles.append(im)
    tw, th = tiles[0].size
    sheet = Image.new("RGB", (cols * tw + (cols - 1) * 6, ((len(tiles) + cols - 1) // cols) * (th + 6) - 6), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (tw + 6), (i // cols) * (th + 6)))
    sheet.save(DOCS / name, optimize=True)


def degradation(out: Path, recs, mono: bool):
    clean = out / "clean"
    cands = [r for r in recs if (clean / Path(r["file"]).name).exists()]
    # Image la plus parlante : flou de mouvement et beaucoup d'objets
    # Image la plus parlante : temps clair ou couvert (lisible), flou de mouvement, plusieurs objets
    r = max(cands, key=lambda r: (r["params"].get("weather", "clear") in ("clear", "overcast"),
                                  r["params"].get("moving_objects", 0) > 0, len(boxes(out, r))))
    final = Image.open(out / r["file"]).convert("RGB")
    W, H = final.size
    hi = np.asarray(Image.open(clean / Path(r["file"]).name).convert("RGB"), dtype=np.float32) / 255.0
    cam = r["camera"]
    rng = np.random.default_rng(0)
    step_hi = downsample(hi, (W, H))
    step_opt = downsample(apply_optics(hi, cam, rng, hi.shape[1] / W), (W, H))
    step_sensor = apply_sensor(step_opt, cam, rng, mono)
    mono_img = (lambda a: a.mean(axis=2, keepdims=True).repeat(3, 2)) if mono else (lambda a: a)
    panels = [
        ("1. rendu Cycles suréchantillonné (480×360)", Image.fromarray((hi * 255).astype(np.uint8)).resize((W * ZOOM, H * ZOOM), Image.LANCZOS)),
        ("2. intégration pixels seule", step_hi),
        ("3. + optique : vignettage, flou, bougé", step_opt),
        ("4. + capteur et ISP (image finale)", step_sensor),
    ]
    tiles = []
    for title, a in panels:
        im = a if isinstance(a, Image.Image) else Image.fromarray((np.clip(mono_img(a), 0, 1) * 255).astype(np.uint8))
        im = im.convert("RGB").resize((W * ZOOM, H * ZOOM), Image.NEAREST) if im.size != (W * ZOOM, H * ZOOM) else im
        t = Image.new("RGB", (im.width, im.height + 22), (255, 255, 255))
        t.paste(im, (0, 22))
        ImageDraw.Draw(t).text((4, 3), title, fill=(30, 30, 30), font=_font())
        tiles.append(t)
    tw, th = tiles[0].size
    sheet = Image.new("RGB", (2 * tw + 6, 2 * th + 6), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 2) * (tw + 6), (i // 2) * (th + 6)))
    sheet.save(DOCS / "degradation.png", optimize=True)
    return r["file"]


def weather_gallery(out: Path, recs, name="weather.png"):
    """Une image finale par météo (scene3d.weather), agrandie x3, titrée."""
    order = ["clear", "overcast", "rain", "fog", "dusk"]
    picks = []
    for w in order:
        cands = [r for r in recs if r["params"].get("weather") == w and boxes(out, r)]
        if cands:
            picks.append((w, max(cands, key=lambda r: len(boxes(out, r)))))
    if not picks:
        return
    tiles = []
    for w, r in picks:
        im = Image.open(out / r["file"]).convert("RGB")
        im = im.resize((im.width * ZOOM, im.height * ZOOM), Image.NEAREST)
        t = Image.new("RGB", (im.width, im.height + 22), (255, 255, 255))
        t.paste(im, (0, 22))
        ImageDraw.Draw(t).text((4, 3), w, fill=(30, 30, 30), font=_font())
        tiles.append(t)
    tw, th = tiles[0].size
    sheet = Image.new("RGB", (len(tiles) * (tw + 6) - 6, th), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * (tw + 6), 0))
    sheet.save(DOCS / name, optimize=True)


def rider_closeups(out: Path, recs, name="riders.png", n=8):
    """Gros plans des cyclistes dans le rendu propre (avant dégradation), autour des boîtes."""
    clean = out / "clean"
    crops = []
    for r in recs:
        f = clean / Path(r["file"]).name
        if not f.exists():
            continue
        hi = Image.open(f).convert("RGB")
        fw, fh = Image.open(out / r["file"]).size
        sx, sy = hi.width / fw, hi.height / fh
        for _, cx, cy, bw, bh in boxes(out, r):
            x0, x1 = (cx - bw / 2) * fw * sx, (cx + bw / 2) * fw * sx
            y1 = (cy + bh / 2) * fh * sy
            side = max(x1 - x0, 1) * 1.15
            box = (int(cx * fw * sx - side / 2), int(y1 - side * 1.05), int(cx * fw * sx + side / 2), int(y1 + side * 0.08))
            if box[0] < 0 or box[1] < 0 or box[2] > hi.width or box[3] > hi.height:
                continue
            crops.append((bw * bh, hi.crop(box).resize((240, 240), Image.LANCZOS)))
    crops = [c for _, c in sorted(crops, key=lambda t: -t[0])[:n]]
    if not crops:
        return
    sheet = Image.new("RGB", (len(crops) * 246 - 6, 240), (255, 255, 255))
    for i, c in enumerate(crops):
        sheet.paste(c, (i * 246, 0))
    sheet.save(DOCS / name, optimize=True)


if __name__ == "__main__":
    # make_figures.py <dataset> [nom]  ->  nom absent : preview3d.png + degradation.png ; sinon preview_<nom>.png
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "output/figures")
    recs = load(out)
    mono = Image.open(out / recs[0]["file"]).mode == "L"
    if len(sys.argv) > 2:
        preview(out, recs, name=f"preview_{sys.argv[2]}.png")
        weather_gallery(out, recs)
        if (out / "clean").is_dir():
            print("docs/degradation.png <-", degradation(out, recs, mono))
        print(f"docs/preview_{sys.argv[2]}.png, docs/weather.png, docs/riders.png")
    else:
        preview(out, recs)
        print("docs/preview3d.png ;", "docs/degradation.png <-", degradation(out, recs, mono))
