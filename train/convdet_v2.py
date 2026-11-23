"""ConvDet v2 : détecteur tinyML de vélos, QQVGA 160x120 gris, grille fine (4 px).

Couches à l'inférence : Conv2d, Conv2d depthwise, ReLU, Add uniquement.
Idées reprises de l'état de l'art tinyML / détection légère :
  * Re-paramétrisation structurelle (RepVGG, MobileOne) : à l'entraînement chaque conv a plusieurs
    branches linéaires (kxk + 1x1 + identité BN, et branches kxk sur-paramétrées) ; à l'export elles
    sont fusionnées en UNE conv + biais. Gain de précision gratuit à l'inférence.
  * Sous-échantillonnage précoce (MCUNet, XiNet) : 120x160 -> 30x40 en trois couches bon marché,
    tout le calcul utile tourne à basse résolution (mémoire d'activations faible).
  * Blocs résiduels inversés avec projection linéaire (MobileNetV2, PhiNet), dw 5x5 empilés pour un
    champ récepteur ~180 px sans upsample ni concat (interdits).
  * Tête GFL (NanoDet, PicoDet, YOLOv8) : présence entraînée en Quality Focal Loss (le score prédit
    la qualité de la boîte) et distances en distribution discrète (DFL, 16 cases de 4 px), qui améliore
    nettement la précision des boîtes.

Sortie : (N, 65, 30, 40), une cellule tous les 4 px, point (i, j) : x = 4j+2, y = 4i+2.
  canal 0 : logit de présence (score = sigmoid ; seuil 0,25 <=> logit > -1,0986)
  canaux 1..64 : 4 côtés (gauche, haut, droite, bas) x 16 logits ; distance = 4 px x somme_k k*softmax_k
  Le décodage (softmax sur 16 valeurs, uniquement pour les cellules au-dessus du seuil, puis NMS) se fait hors du réseau.
"""
import torch, torch.nn as nn, torch.nn.functional as F

STRIDE = 4
REG_MAX = 16          # cases 0..15, en unités de 4 px -> distance max 60 px du point au bord


def _fuse_bn(w, bn):
    std = torch.sqrt(bn.running_var + bn.eps)
    return w * (bn.weight / std).reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * bn.weight / std


class RepConv(nn.Module):
    """Conv kxk re-paramétrable : n branches kxk+BN, une branche 1x1+BN (si k>1), identité BN si possible."""
    def __init__(self, cin, cout, k=3, s=1, groups=1, act=True, n_k=1):
        super().__init__()
        self.cin, self.cout, self.k, self.s, self.groups = cin, cout, k, s, groups
        mk = lambda kk: nn.Sequential(nn.Conv2d(cin, cout, kk, s, kk // 2, groups=groups, bias=False), nn.BatchNorm2d(cout))
        self.kxk = nn.ModuleList([mk(k) for _ in range(n_k)])
        self.k1 = mk(1) if k > 1 else None
        self.idb = nn.BatchNorm2d(cout) if (cin == cout and s == 1) else None
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()
        self.fused = None

    def forward(self, x):
        if self.fused is not None: return self.act(self.fused(x))
        y = sum(b(x) for b in self.kxk)
        if self.k1 is not None: y = y + self.k1(x)
        if self.idb is not None: y = y + self.idb(x)
        return self.act(y)

    @torch.no_grad()
    def reparam(self):
        W = 0; B = 0
        for b in self.kxk:
            w, bb = _fuse_bn(b[0].weight, b[1]); W = W + w; B = B + bb
        if self.k1 is not None:
            w, bb = _fuse_bn(self.k1[0].weight, self.k1[1]); p = self.k // 2
            W = W + F.pad(w, [p, p, p, p]); B = B + bb
        if self.idb is not None:
            cpg = self.cin // self.groups
            idk = torch.zeros(self.cout, cpg, self.k, self.k)
            for c in range(self.cout): idk[c, c % cpg, self.k // 2, self.k // 2] = 1
            w, bb = _fuse_bn(idk, self.idb); W = W + w; B = B + bb
        c = nn.Conv2d(self.cin, self.cout, self.k, self.s, self.k // 2, groups=self.groups, bias=True)
        c.weight.data, c.bias.data = W, B
        self.fused = c
        del self.kxk; self.kxk = nn.ModuleList(); self.k1 = None; self.idb = None


class IR(nn.Module):
    """Bloc résiduel inversé re-paramétrable : pw expand + relu, dw kxk + relu, pw projection linéaire, add."""
    def __init__(self, c, e=2, k=5):
        super().__init__()
        h = c * e
        self.f = nn.Sequential(RepConv(c, h, 1), RepConv(h, h, k, groups=h), RepConv(h, c, 1, act=False))
    def forward(self, x):
        return x + self.f(x)


class ConvDetV2(nn.Module):
    stride = STRIDE
    def __init__(self, c=(16, 32, 56), n_blocks=8, k=5, e=2):
        super().__init__()
        c0, c1, c2 = c
        self.stem = nn.Sequential(
            RepConv(1, c0, 3, 2),                                 # 60x80
            RepConv(c0, c0, 3, 2, groups=c0), RepConv(c0, c1, 1),  # 30x40 (dw s2 + pw)
            RepConv(c1, c2, 1))
        self.body = nn.Sequential(*[IR(c2, e, k) for _ in range(n_blocks)])
        self.head = nn.Sequential(RepConv(c2, c2, 3, groups=c2), RepConv(c2, c2 * 2, 1),
                                  nn.Conv2d(c2 * 2, 1 + 4 * REG_MAX, 1))
        with torch.no_grad():
            self.head[-1].bias.zero_(); self.head[-1].bias[0] = -4.6      # prior p ~ 0,01

    def forward(self, x):                                                # x : (N,1,120,160) dans [0,1]
        return self.head(self.body(self.stem(x)))

    def reparam(self):
        for m in self.modules():
            if isinstance(m, RepConv) and m.fused is not None: continue
        for m in list(self.modules()):
            if isinstance(m, RepConv): m.reparam()
        return self


def grid_points(h, w, device=None):
    ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    return xs.float() * STRIDE + STRIDE / 2, ys.float() * STRIDE + STRIDE / 2


def dist_from_logits(reg):
    """reg (..., 4, REG_MAX) -> distances en px."""
    return (reg.softmax(-1) * torch.arange(REG_MAX, dtype=reg.dtype, device=reg.device)).sum(-1) * STRIDE


def decode(out, conf=0.01, iou=0.5, max_det=20):
    from torchvision.ops import nms
    n, _, h, w = out.shape
    px, py = grid_points(h, w, out.device); px, py = px.flatten(), py.flatten()
    res = []
    for o in out:
        o = o.flatten(1).T                                              # (P, 65)
        s = o[:, 0].sigmoid(); k = s > conf
        d = dist_from_logits(o[k, 1:].reshape(-1, 4, REG_MAX))
        b = torch.stack([px[k] - d[:, 0], py[k] - d[:, 1], px[k] + d[:, 2], py[k] + d[:, 3]], -1)
        s = s[k]; keep = nms(b, s, iou)[:max_det]
        res.append((b[keep], s[keep]))
    return res


if __name__ == '__main__':
    m = ConvDetV2().eval()
    x = torch.rand(2, 1, 120, 160)
    for mm in m.modules():                                               # stats BN non triviales pour tester la fusion
        if isinstance(mm, nn.BatchNorm2d):
            mm.running_mean.uniform_(-0.1, 0.1); mm.running_var.uniform_(0.5, 1.5); mm.weight.data.uniform_(0.5, 1.5); mm.bias.data.uniform_(-0.1, 0.1)
    y0 = m(x); m.reparam(); y1 = m(x)
    print(tuple(y1.shape), 'écart fusion', (y0 - y1).abs().max().item(), 'params', sum(p.numel() for p in m.parameters()))
    macs = [0]
    def hook(mod, i, o): macs[0] += o.numel() * mod.in_channels // mod.groups * mod.kernel_size[0] * mod.kernel_size[1]
    for mm in m.modules():
        if isinstance(mm, nn.Conv2d): mm.register_forward_hook(hook)
    m(torch.zeros(1, 1, 120, 160)); print('GFLOPs', 2 * macs[0] / 1e9)
