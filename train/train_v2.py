"""Entraîne ConvDetV2 (grille 4 px, tête GFL : QFL + DFL + GIoU). usage : train_v2.py <epochs> <nom>
Même recette que train2k.py / train_convdet.py (Ultralytics 8.4 : AdamW 0.002, batch 32 x2, warmup 3, lrf 0.01,
EMA, mosaïque coupée les 10 dernières époques, augmentations identiques)."""
import sys, math, time, copy, numpy as np, torch, torch.nn.functional as F
from torchvision.ops import generalized_box_iou_loss, box_iou
from train_convdet import load, load_real, augment, ap_at, OUT, EPOCHS
from convdet_v2 import ConvDetV2, grid_points, decode, dist_from_logits, STRIDE, REG_MAX

torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)


def targets(boxes, ign, h, w):
    """Échantillonnage central : point dans la boîte et à <= 2,5 cellules (10 px) du centre ; plus petite boîte prioritaire."""
    px, py = grid_points(h, w); px, py = px.flatten(), py.flatten()
    n, P = len(boxes), px.numel()
    pos = torch.zeros(n, P, dtype=torch.bool); tb = torch.zeros(n, P, 4); negmask = torch.ones(n, P)
    r = 2.5 * STRIDE
    for i, (b, ig) in enumerate(zip(boxes, ign)):
        for g in ig:
            negmask[i, (px > g[0]) & (px < g[2]) & (py > g[1]) & (py < g[3])] = 0
        if len(b) == 0: continue
        cx = (b[:, 0] + b[:, 2]) / 2; cy = (b[:, 1] + b[:, 3]) / 2
        ok = ((px[None] > b[:, 0, None]) & (px[None] < b[:, 2, None]) & (py[None] > b[:, 1, None]) & (py[None] < b[:, 3, None])
              & ((px[None] - cx[:, None]).abs() <= r) & ((py[None] - cy[:, None]).abs() <= r))
        area = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[:, None].expand_as(ok).clone(); area[~ok] = 1e9
        a, j = area.min(0); p = a < 1e9
        pos[i] = p; tb[i, p] = b[j[p]]
    return px, py, pos, tb, negmask


def loss_fn(out, boxes, ign):
    n, _, h, w = out.shape
    px, py, pos, tb, negmask = targets(boxes, ign, h, w)
    o = out.flatten(2).transpose(1, 2)                                   # (n, P, 65)
    logit = o[..., 0]; npos = max(pos.sum().item(), 1)
    t = torch.zeros_like(logit); lreg = out.new_zeros(())
    if pos.any():
        reg = o[..., 1:][pos].reshape(-1, 4, REG_MAX)
        d = dist_from_logits(reg)
        ppx = px[None].expand(n, -1)[pos]; ppy = py[None].expand(n, -1)[pos]; gb = tb[pos]
        pb = torch.stack([ppx - d[:, 0], ppy - d[:, 1], ppx + d[:, 2], ppy + d[:, 3]], 1)
        iou = box_iou(pb.detach(), gb).diagonal().clamp(0, 1)
        t[pos] = iou
        wq = logit.detach().sigmoid()[pos]                               # pondération GFL par la qualité prédite
        giou = generalized_box_iou_loss(pb, gb, reduction='none')
        td = (torch.stack([ppx - gb[:, 0], ppy - gb[:, 1], gb[:, 2] - ppx, gb[:, 3] - ppy], 1) / STRIDE).clamp(0, REG_MAX - 1.01)
        tl = td.floor().long(); wr = td - tl
        lp = F.log_softmax(reg, -1)
        dfl = -(lp.gather(-1, tl[..., None])[..., 0] * (1 - wr) + lp.gather(-1, (tl + 1)[..., None])[..., 0] * wr).mean(-1)
        lreg = ((giou * 2.0 + dfl * 0.5) * wq.clamp(min=0.1)).sum() / max(wq.clamp(min=0.1).sum().item(), 1e-6)
    p = logit.sigmoid()
    bce = F.binary_cross_entropy_with_logits(logit, t, reduction='none') * (p - t).abs().pow(2)
    lcls = (bce * torch.where(pos, torch.ones_like(negmask), negmask)).sum() / npos
    return lcls + lreg, lcls.item(), lreg.item()


@torch.no_grad()
def evaluate(model, x, gts, conf=0.001):
    model.eval(); preds = []
    for i in range(0, len(x), 100): preds += decode(model(x[i:i+100]), conf=conf, iou=0.7, max_det=300)
    return ap_at(preds, gts, 0.5), np.mean([ap_at(preds, gts, t) for t in np.arange(0.5, 0.96, 0.05)]), preds


if __name__ == '__main__':
    xtr, btr = load('train'); xva, bva = load('val'); xre, bre = load_real()
    model = ConvDetV2(); ema = copy.deepcopy(model).eval()
    decay, no_decay = [], []
    for mod in model.modules():
        for pn, p in mod.named_parameters(recurse=False):
            (decay if pn == 'weight' and isinstance(mod, torch.nn.Conv2d) else no_decay).append(p)
    LR0, LRF, BS, ACC = 0.002, 0.01, 32, 2
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 5e-4}, {'params': no_decay, 'weight_decay': 0.0}], lr=LR0, betas=(0.9, 0.999))
    nb = math.ceil(len(xtr) / BS); nw = max(3 * nb, 100); it = 0; upd = 0
    lf = lambda e: (1 - e / EPOCHS) * (1 - LRF) + LRF
    best = -1; log = open(OUT / 'log.txt', 'w')
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(len(xtr)); t0 = time.time(); tl = [0, 0]
        use_mosaic = ep < EPOCHS - 10; opt.zero_grad()
        for k in range(0, len(xtr), BS):
            idx = perm[k:k+BS]
            x, b, ig = augment(xtr[idx], [btr[i] for i in idx], pool=(xtr, btr), use_mosaic=use_mosaic)
            for gp in opt.param_groups: gp['lr'] = LR0 * lf(ep) * (min(1.0, it / nw) if it <= nw else 1.0)
            loss, lc, lr_ = loss_fn(model(x), b, ig); loss.backward(); it += 1; tl[0] += lc; tl[1] += lr_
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
