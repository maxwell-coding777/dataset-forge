"""Distillation YOLOv8n QQVGA (professeur, gelé) -> ConvDet v2 (élève). usage : train_kd.py <epochs> <nom> [professeur.pt]

Même recette que train_v2.py (données, augmentations, optimiseur, EMA, 100 époques), plus trois pertes de distillation
calculées sur les mêmes images augmentées vues par le professeur :
  * scores (dark knowledge) : la présence de l'élève suit aussi le score dense du professeur, max(P2, P3 agrandi),
    aligné sur la grille 30x40 (QFL, même normalisation que la perte de détection) ;
  * localisation (LD, Zheng et al., CVPR 2022) : le niveau P2 du professeur a exactement les mêmes points
    (4j+2, 4i+2) et les mêmes 16 cases de 4 px que la tête DFL de l'élève ; KL(professeur || élève) à température T,
    pondérée par le score du professeur ;
  * imitation de caractéristiques (FitNet / Li et al. 2017) : les caractéristiques 30x40 de l'élève, passées par une
    conv 1x1 d'adaptation (entraînement seulement, jetée à l'export), imitent les caractéristiques P2 du professeur,
    avec plus de poids dans les boîtes des vélos.
Le modèle exporté reste ConvDetV2 : mêmes couches, même graphe, mêmes FLOPs.
"""
import sys, math, time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from train_convdet import load, load_real, augment, OUT, EPOCHS
from train_v2 import loss_fn, evaluate, REG_MAX
from convdet_v2 import ConvDetV2

torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)
TEACHER = sys.argv[3] if len(sys.argv) > 3 else 'models/yolov8n_qqvga160_B.pt'
L_CLS, L_LD, L_FEAT, TEMP = 1.0, 0.5, 1.0, 2.0
H, W = 120, 160


class Teacher:
    def __init__(self, path):
        from ultralytics import YOLO
        self.m = YOLO(path).model.float().eval()
        for p in self.m.parameters(): p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, x):
        """x (N,1,120,160) -> score max(P2,P3) (N,30,40), score P2 (N,30,40), dist logits P2 (N,4,16,30,40), feats P2 (N,32,30,40)."""
        n = x.shape[0]
        inp = torch.full((n, 3, 128, 160), 114 / 255); inp[:, :, :H] = x       # bas complété : grilles alignées
        y, d = self.m(inp)
        s = y[:, 4]                                                            # scores après sigmoïde, (N, 1680)
        s2 = s[:, :1280].reshape(n, 32, 40)
        s3 = s[:, 1280:1600].reshape(n, 1, 16, 20)
        s3 = F.interpolate(s3, scale_factor=2, mode='nearest')[:, 0]
        score = torch.maximum(s2, s3)[:, :30]
        reg = d['boxes'][:, :, :1280].reshape(n, 4, REG_MAX, 32, 40)[..., :30, :]
        feat = d['feats'][0][..., :30, :]
        return score, s2[:, :30], reg, feat


def kd_losses(out, feat_s, adapter, tscore, tscore2, treg, tfeat, boxes, npos):
    n = out.shape[0]
    logit = out[:, 0]; p = logit.sigmoid()
    # 1) scores : QFL vers le score du professeur
    lcls = (F.binary_cross_entropy_with_logits(logit, tscore, reduction='none') * (p - tscore).abs().pow(2)).sum() / npos
    # 2) LD sur les cellules où le niveau P2 du professeur voit quelque chose
    w = tscore2 * (tscore2 > 0.05)
    sreg = out[:, 1:].reshape(n, 4, REG_MAX, 30, 40)
    kl = F.kl_div(F.log_softmax(sreg / TEMP, 2), F.softmax(treg / TEMP, 2), reduction='none').sum(2).mean(1) * TEMP ** 2
    lld = (kl * w).sum() / w.sum().clamp(min=1e-6)
    # 3) imitation des caractéristiques, normalisées par canal, poids 1 dans les boîtes, 0,2 ailleurs
    fs = adapter(feat_s)
    norm = lambda f: (f - f.mean((2, 3), keepdim=True)) / (f.std((2, 3), keepdim=True) + 1e-4)
    mask = torch.full((n, 1, 30, 40), 0.2)
    for i, b in enumerate(boxes):
        for g in b:
            x1, y1, x2, y2 = (g / 4).tolist()
            mask[i, 0, int(y1):int(math.ceil(y2)), int(x1):int(math.ceil(x2))] = 1.0
    lfeat = (((norm(fs) - norm(tfeat)) ** 2) * mask).sum() / (mask.sum() * fs.shape[1])
    return lcls, lld, lfeat


if __name__ == '__main__':
    xtr, btr = load('train'); xva, bva = load('val'); xre, bre = load_real()
    teacher = Teacher(TEACHER)
    model = ConvDetV2(); ema = copy.deepcopy(model).eval()
    adapter = nn.Conv2d(model.head[0].cin, 32, 1)                              # entraînement seulement
    decay, no_decay = [], []
    for mod in list(model.modules()) + [adapter]:
        for pn, p in mod.named_parameters(recurse=False):
            (decay if pn == 'weight' and isinstance(mod, nn.Conv2d) else no_decay).append(p)
    LR0, LRF, BS, ACC = 0.002, 0.01, 32, 2
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 5e-4}, {'params': no_decay, 'weight_decay': 0.0}], lr=LR0, betas=(0.9, 0.999))
    nb = math.ceil(len(xtr) / BS); nw = max(3 * nb, 100); it = 0; upd = 0
    lf = lambda e: (1 - e / EPOCHS) * (1 - LRF) + LRF
    best = -1; log = open(OUT / 'log.txt', 'w')
    for ep in range(EPOCHS):
        model.train(); adapter.train(); perm = torch.randperm(len(xtr)); t0 = time.time(); tl = np.zeros(5)
        use_mosaic = ep < EPOCHS - 10; opt.zero_grad()
        for k in range(0, len(xtr), BS):
            idx = perm[k:k+BS]
            x, b, ig = augment(xtr[idx], [btr[i] for i in idx], pool=(xtr, btr), use_mosaic=use_mosaic)
            for gp in opt.param_groups: gp['lr'] = LR0 * lf(ep) * (min(1.0, it / nw) if it <= nw else 1.0)
            tscore, tscore2, treg, tfeat = teacher(x)
            feat = model.body(model.stem(x)); out = model.head(feat)
            ltask, lc, lr_ = loss_fn(out, b, ig)
            npos = max(sum(len(bb) for bb in b) * 25, 1)                     # ~ nb de cellules positives (5x5 par vélo)
            kc, kl, kf = kd_losses(out, feat, adapter, tscore, tscore2, treg, tfeat, b, npos)
            loss = ltask + L_CLS * kc + L_LD * kl + L_FEAT * kf
            loss.backward(); it += 1; tl += [lc, lr_, kc.item(), kl.item(), kf.item()]
            if it % ACC == 0:
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(adapter.parameters()), 10)
                opt.step(); opt.zero_grad(); upd += 1
                dec = 0.9999 * (1 - math.exp(-upd / 2000))
                with torch.no_grad():
                    for pe, pm in zip(ema.state_dict().values(), model.state_dict().values()):
                        if pe.dtype.is_floating_point: pe.mul_(dec).add_(pm.detach(), alpha=1 - dec)
                        else: pe.copy_(pm)
        a50, a5095, _ = evaluate(ema, xva, bva); r50, _, _ = evaluate(ema, xre, bre, conf=0.01)
        fit = 0.1 * a50 + 0.9 * a5095; tl /= nb
        msg = (f"ep {ep+1}/{EPOCHS} cls {tl[0]:.3f} reg {tl[1]:.3f} kd_cls {tl[2]:.3f} kd_ld {tl[3]:.3f} kd_feat {tl[4]:.3f}"
               f" {time.time()-t0:.0f}s | val mAP50 {a50:.3f} mAP50-95 {a5095:.3f} | réel AP50 {r50:.3f}")
        if fit > best: best = fit; torch.save(ema.state_dict(), OUT / 'best.pt'); msg += ' *'
        torch.save(ema.state_dict(), OUT / 'last.pt')
        print(msg, flush=True); log.write(msg + '\n'); log.flush()
