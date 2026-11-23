"""Entraîne ConvDet sur output/bike2k. usage : train_convdet.py <epochs> <nom> [fine]"""
import os, sys, math, json, time, copy, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision.ops import generalized_box_iou_loss, box_iou
from convdet import ConvDet, ConvDet4, grid_points, decode, STRIDE

torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)
EPOCHS, NAME = int(sys.argv[1]), sys.argv[2]
ROOT = Path(os.environ.get('BIKE_DATA', 'output/bike2k')); REAL = Path(os.environ.get('REAL_DIR', 'real'))
OUT = Path(os.environ.get('RUNS_DIR', 'runs_conv')) / NAME; OUT.mkdir(parents=True, exist_ok=True)
W, H = 160, 120


def load(split):
    ims, boxes = [], []
    for f in sorted((ROOT / 'images' / split).glob('*.png')):
        ims.append(np.asarray(Image.open(f).convert('L'), np.uint8))
        lf = ROOT / 'labels' / split / (f.stem + '.txt'); b = []
        if lf.exists():
            for l in lf.read_text().split('\n'):
                if l.strip():
                    _, x, y, w, h = map(float, l.split()); b.append([(x - w/2)*W, (y - h/2)*H, (x + w/2)*W, (y + h/2)*H])
        boxes.append(torch.tensor(b, dtype=torch.float32).reshape(-1, 4))
    return torch.from_numpy(np.stack(ims)).float().div(255)[:, None], boxes


def load_real():
    ims, boxes = [], []
    for f in sorted((REAL / 'images').glob('*.png'), key=lambda p: int(p.stem)):
        ims.append(np.asarray(Image.open(f).convert('L').resize((W, H)), np.uint8))
        b = [[(x-w/2)*W, (y-h/2)*H, (x+w/2)*W, (y+h/2)*H] for x, y, w, h in
             (map(float, l.split()[1:]) for l in open(REAL / 'labels' / f'{f.stem}.txt') if l.strip())]
        boxes.append(torch.tensor(b))
    return torch.from_numpy(np.stack(ims)).float().div(255)[:, None], boxes


FILL = 114 / 255


def warp(src, A, out_h, out_w):
    """src (1,1,Hs,Ws) ; A (2,3) application directe pixels source -> pixels sortie."""
    M = torch.cat([A, torch.tensor([[0., 0., 1.]])]); Mi = torch.linalg.inv(M)
    ys, xs = torch.meshgrid(torch.arange(out_h) + 0.5, torch.arange(out_w) + 0.5, indexing='ij')
    sx = Mi[0, 0] * xs + Mi[0, 1] * ys + Mi[0, 2]; sy = Mi[1, 0] * xs + Mi[1, 1] * ys + Mi[1, 2]
    hs, ws = src.shape[-2:]
    grid = torch.stack([sx / ws * 2 - 1, sy / hs * 2 - 1], -1)[None]
    return F.grid_sample(src - FILL, grid, mode='bilinear', padding_mode='zeros', align_corners=False) + FILL


def mosaic(xs, bs):
    """Mosaïque 4 images façon Ultralytics : canevas 2x, centre aléatoire, objets à l'échelle native."""
    can = torch.full((1, 1, 2 * H, 2 * W), FILL); out = []
    xc = int(np.random.uniform(0.5 * W, 1.5 * W)); yc = int(np.random.uniform(0.5 * H, 1.5 * H))
    for k, (im, b) in enumerate(zip(xs, bs)):
        if k == 0: x1a, y1a, x2a, y2a = max(xc - W, 0), max(yc - H, 0), xc, yc; x1b, y1b = W - (x2a - x1a), H - (y2a - y1a)
        elif k == 1: x1a, y1a, x2a, y2a = xc, max(yc - H, 0), min(xc + W, 2 * W), yc; x1b, y1b = 0, H - (y2a - y1a)
        elif k == 2: x1a, y1a, x2a, y2a = max(xc - W, 0), yc, xc, min(2 * H, yc + H); x1b, y1b = W - (x2a - x1a), 0
        else: x1a, y1a, x2a, y2a = xc, yc, min(xc + W, 2 * W), min(2 * H, yc + H); x1b, y1b = 0, 0
        can[..., y1a:y2a, x1a:x2a] = im[..., y1b:y1b + (y2a - y1a), x1b:x1b + (x2a - x1a)]
        if len(b):
            nb = b.clone(); nb[:, [0, 2]] += x1a - x1b; nb[:, [1, 3]] += y1a - y1b
            nb[:, [0, 2]] = nb[:, [0, 2]].clamp(x1a, x2a); nb[:, [1, 3]] = nb[:, [1, 3]].clamp(y1a, y2a)
            out.append(torch.cat([nb, (b[:, 2:] - b[:, :2]).prod(1, keepdim=True)], 1))  # + aire d'origine
    return can, (torch.cat(out) if out else torch.zeros(0, 5))


def augment(x, boxes, idx_pool=None, pool=None, use_mosaic=True):
    """Mêmes réglages que l'entraînement YOLOv8n : mosaïque 1.0, scale 0.3, translate 0.1, fliplr 0.5,
    hsv_v 0.3, degrees 0, remplissage gris 114. Boîtes coupées : gardées si >= 60 % visibles, sinon zone ignorée."""
    n = x.shape[0]; xo = torch.empty(n, 1, H, W); out_boxes, ign = [], []
    for i in range(n):
        if use_mosaic:
            others = np.random.randint(0, len(pool[0]), 3)
            src, bb = mosaic([x[i:i+1]] + [pool[0][j:j+1] for j in others], [boxes[i]] + [pool[1][j] for j in others])
            C = (W, H)                                               # centre du canevas 2x -> centre de la sortie
        else:
            src = x[i:i+1]; b = boxes[i]
            bb = torch.cat([b, (b[:, 2:] - b[:, :2]).prod(1, keepdim=True)], 1) if len(b) else torch.zeros(0, 5)
            C = (W / 2, H / 2)
        s = np.random.uniform(0.7, 1.3); tx = np.random.uniform(-0.1, 0.1) * W; ty = np.random.uniform(-0.1, 0.1) * H
        A = torch.tensor([[s, 0, W / 2 - s * C[0] + tx], [0, s, H / 2 - s * C[1] + ty]], dtype=torch.float32)
        if np.random.rand() < 0.5: A = torch.tensor([[-1., 0, W], [0, 1, 0]]) @ torch.cat([A, torch.tensor([[0., 0, 1]])])
        xo[i] = warp(src, A, H, W)[0]
        if len(bb):
            c = torch.stack([bb[:, [0, 2, 0, 2]], bb[:, [1, 1, 3, 3]]], -1)              # 4 coins
            u = A[0, 0] * c[..., 0] + A[0, 1] * c[..., 1] + A[0, 2]; v = A[1, 0] * c[..., 0] + A[1, 1] * c[..., 1] + A[1, 2]
            nb = torch.stack([u.min(1).values, v.min(1).values, u.max(1).values, v.max(1).values], 1)
            nb[:, [0, 2]] = nb[:, [0, 2]].clamp(0, W); nb[:, [1, 3]] = nb[:, [1, 3]].clamp(0, H)
            area = (nb[:, 2] - nb[:, 0]).clamp(min=0) * (nb[:, 3] - nb[:, 1]).clamp(min=0)
            keep = area >= 0.6 * bb[:, 4] * s * s
            out_boxes.append(nb[keep]); ign.append(nb[~keep & (area > 0)])
        else:
            out_boxes.append(torch.zeros(0, 4)); ign.append(torch.zeros(0, 4))
    g = torch.empty(n, 1, 1, 1).uniform_(0.7, 1.3)                 # hsv_v 0.3 (gain de luminosité)
    return (xo * g).clamp(0, 1), out_boxes, ign


def targets(boxes, ign, h, w):
    """Échantillonnage central (FCOS) : cellules dont le point est dans la boîte et à <= 1,5 cellule du centre."""
    px, py = grid_points(h, w); px, py = px.flatten(), py.flatten()
    n = len(boxes); P = px.numel()
    pos = torch.zeros(n, P, dtype=torch.bool); tb = torch.zeros(n, P, 4); negmask = torch.ones(n, P)
    cell = 160 // w; r = (1.5 if cell >= 8 else 2.5) * cell          # rayon d'échantillonnage central
    for i, (b, ig) in enumerate(zip(boxes, ign)):
        for g in ig:
            inside = (px > g[0]) & (px < g[2]) & (py > g[1]) & (py < g[3]); negmask[i, inside] = 0
        if len(b) == 0: continue
        cx = (b[:, 0] + b[:, 2]) / 2; cy = (b[:, 1] + b[:, 3]) / 2
        inside = (px[None] > b[:, 0, None]) & (px[None] < b[:, 2, None]) & (py[None] > b[:, 1, None]) & (py[None] < b[:, 3, None])
        near = ((px[None] - cx[:, None]).abs() <= r) & ((py[None] - cy[:, None]).abs() <= r)
        ok = inside & near
        area = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[:, None].expand_as(ok).clone()
        area[~ok] = 1e9
        a, j = area.min(0)
        p = a < 1e9
        pos[i] = p; tb[i, p] = b[j[p]]
    return px, py, pos, tb, negmask


def loss_fn(out, boxes, ign):
    n, _, h, w = out.shape
    px, py, pos, tb, negmask = targets(boxes, ign, h, w)
    o = out.flatten(2).transpose(1, 2)                          # (n, P, 5)
    logit = o[..., 0]
    npos = max(pos.sum().item(), 1)
    t = torch.zeros_like(logit)
    lreg = out.new_zeros(())
    if pos.any():
        d = o[..., 1:][pos] * STRIDE
        ppx = px[None].expand(n, -1)[pos]; ppy = py[None].expand(n, -1)[pos]
        pb = torch.stack([ppx - d[:, 0], ppy - d[:, 1], ppx + d[:, 2], ppy + d[:, 3]], 1)
        gb = tb[pos]
        giou = generalized_box_iou_loss(pb, gb, reduction='none')
        iou = box_iou(pb.detach(), gb).diagonal().clamp(0, 1)
        t[pos] = iou
        tl = torch.stack([ppx - gb[:, 0], ppy - gb[:, 1], gb[:, 2] - ppx, gb[:, 3] - ppy], 1) / STRIDE
        lreg = (giou.sum() * 2.0 + F.smooth_l1_loss(o[..., 1:][pos], tl, reduction='sum') * 0.2) / npos
    # quality focal loss
    p = logit.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logit, t, reduction='none') * (p - t).abs().pow(2)
    w = torch.where(pos, torch.ones_like(negmask), negmask)
    lcls = (bce * w).sum() / npos
    return lcls + lreg, lcls.item(), lreg.item()


def ap_at(preds, gts, thr):
    allp, ngt = [], sum(len(g) for g in gts)
    for k, ((b, s), g) in enumerate(zip(preds, gts)):
        if len(b) == 0: continue
        if len(g) == 0:
            allp += [(float(v), False) for v in s]; continue
        ious = box_iou(b, g); used = set()
        for idx in s.argsort(descending=True).tolist():
            j = int(ious[idx].argmax()); ok = ious[idx, j] >= thr and j not in used
            if ok: used.add(j)
            allp.append((float(s[idx]), bool(ok)))
    if not allp: return 0.0
    allp.sort(key=lambda t: -t[0]); tp = np.array([a[1] for a in allp], float)
    rec = np.cumsum(tp) / ngt; prec = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    return sum(max([p for p, r in zip(prec, rec) if r >= tt], default=0) for tt in np.linspace(0, 1, 101)) / 101


@torch.no_grad()
def evaluate(model, x, gts, conf=0.001):
    model.eval(); preds = []
    for i in range(0, len(x), 100): preds += decode(model(x[i:i+100]), conf=conf, iou=0.7, max_det=300)
    ap50 = ap_at(preds, gts, 0.5); ap5095 = np.mean([ap_at(preds, gts, t) for t in np.arange(0.5, 0.96, 0.05)])
    return ap50, ap5095, preds


if __name__ == '__main__':
    # Même recette que train2k.py (Ultralytics 8.4, optimizer auto) : 60 époques, batch 32 avec accumulation x2
    # (nbs 64), AdamW lr0 0.002 betas (0.9, 0.999), weight decay 5e-4 hors BN/biais, warmup 3 époques,
    # décroissance linéaire jusqu'à lrf 0.01, EMA (0.9999, tau 2000), clip 10, mosaïque coupée 10 dernières
    # époques, validation à chaque époque, best = 0.1*mAP50 + 0.9*mAP50-95.
    xtr, btr = load('train'); xva, bva = load('val'); xre, bre = load_real()
    model = ConvDet4() if 'fine' in sys.argv[3:] else ConvDet(); ema = copy.deepcopy(model).eval()
    decay, no_decay = [], []
    for mn, mod in model.named_modules():
        for pn, p in mod.named_parameters(recurse=False):
            (decay if pn == 'weight' and isinstance(mod, torch.nn.Conv2d) else no_decay).append(p)
    LR0, LRF, BS, ACC = 0.002, 0.01, 32, 2
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 5e-4}, {'params': no_decay, 'weight_decay': 0.0}],
                            lr=LR0, betas=(0.9, 0.999))
    nb = math.ceil(len(xtr) / BS); nw = max(3 * nb, 100); it = 0; upd = 0
    lf = lambda e: (1 - e / EPOCHS) * (1 - LRF) + LRF
    best = -1; log = open(OUT / 'log.txt', 'w')
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(len(xtr)); t0 = time.time(); tl = [0, 0]
        use_mosaic = ep < EPOCHS - 10
        opt.zero_grad()
        for k in range(0, len(xtr), BS):
            idx = perm[k:k+BS]
            x, b, ig = augment(xtr[idx], [btr[i] for i in idx], pool=(xtr, btr), use_mosaic=use_mosaic)
            for gp in opt.param_groups: gp['lr'] = LR0 * lf(ep) * (min(1.0, it / nw) if it <= nw else 1.0)
            out = model(x); loss, lc, lr_ = loss_fn(out, b, ig)
            loss.backward(); it += 1
            tl[0] += lc; tl[1] += lr_
            if it % ACC == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10); opt.step(); opt.zero_grad(); upd += 1
                dec = 0.9999 * (1 - math.exp(-upd / 2000))
                with torch.no_grad():
                    for pe, pm in zip(ema.state_dict().values(), model.state_dict().values()):
                        if pe.dtype.is_floating_point: pe.mul_(dec).add_(pm.detach(), alpha=1 - dec)
                        else: pe.copy_(pm)
        a50, a5095, _ = evaluate(ema, xva, bva); r50, _, _ = evaluate(ema, xre, bre, conf=0.01)
        fit = 0.1 * a50 + 0.9 * a5095
        msg = (f"ep {ep+1}/{EPOCHS} cls {tl[0]/nb:.3f} reg {tl[1]/nb:.3f} {time.time()-t0:.0f}s"
               f" | val mAP50 {a50:.3f} mAP50-95 {a5095:.3f} | réel AP50 {r50:.3f}")
        if fit > best: best = fit; torch.save(ema.state_dict(), OUT / 'best.pt'); msg += ' *'
        torch.save(ema.state_dict(), OUT / 'last.pt')
        print(msg, flush=True); log.write(msg + '\n'); log.flush()
