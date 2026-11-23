"""Évalue un modèle YOLO sur les 8 images capteur annotées à la main (vélo seul).
usage : eval_real.py <poids> <classe vélo> [imgsz] [nom]"""
import sys, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
from ultralytics import YOLO
w, cls = sys.argv[1], int(sys.argv[2]); imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 160
name = sys.argv[4] if len(sys.argv) > 4 else Path(w).stem
m = YOLO(w)
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
rows, tiles, allp = [], [], []
for f in sorted(Path('real/images').glob('*.png'), key=lambda p: int(p.stem)):
    gt = [tuple(map(float, l.split()[1:])) for l in open(f'real/labels/{f.stem}.txt')]
    gt = [((x-w2/2)*160, (y-h2/2)*120, (x+w2/2)*160, (y+h2/2)*120) for x, y, w2, h2 in gt]
    r = m.predict(str(f), imgsz=imgsz, conf=0.01, verbose=False)[0]
    preds = [(b.xyxy[0].tolist(), float(b.conf)) for b in r.boxes if int(b.cls) == cls]
    best = max(((iou(p, gt[0]), c) for p, c in preds), default=(0, 0))
    top = max(preds, key=lambda t: t[1]) if preds else None
    for p, c in preds: allp.append((c, max(iou(p, g) for g in gt) >= 0.5, f.stem))
    rows.append((f.stem, top[1] if top else 0, iou(top[0], gt[0]) if top else 0))
    im = Image.open(f).convert('RGB').resize((320, 240), Image.NEAREST); d = ImageDraw.Draw(im)
    for g in gt: d.rectangle([v*2 for v in g], outline=(0, 255, 0), width=2)
    for p, c in preds:
        if c >= 0.25: d.rectangle([v*2 for v in p], outline=(255, 50, 50), width=2); d.text((p[0]*2+2, p[1]*2+2), f"{c:.2f}", fill=(255, 255, 0))
    d.text((3, 3), f.stem, fill=(255, 255, 0)); tiles.append(im)
# AP50 (8 vélos annotés)
allp.sort(key=lambda t: -t[0]); seen = set(); tp = []
for c, ok, s in allp:
    hit = ok and s not in seen; tp.append(hit)
    if hit: seen.add(s)
tp = np.array(tp, float); ngt = 8
if len(tp):
    rec = np.cumsum(tp) / ngt; prec = np.cumsum(tp) / np.arange(1, len(tp)+1)
    ap = sum(max([p for p, r in zip(prec, rec) if r >= t], default=0) for t in np.linspace(0, 1, 101)) / 101
else: ap = 0
found = sum(1 for _, c, i in rows if c >= 0.25 and i >= 0.5)
print(f"{name}: AP50 = {ap:.3f} | vélos trouvés (conf >= 0,25, IoU >= 0,5) : {found}/8")
for s, c, i in rows: print(f"   image {s} : meilleure conf {c:.2f}, IoU {i:.2f}")
sh = Image.new('RGB', (4*320, 2*240))
for k, t in enumerate(tiles): sh.paste(t, ((k % 4)*320, (k//4)*240))
sh.save(f'eval_{name}.png')
