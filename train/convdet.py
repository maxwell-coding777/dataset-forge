"""Détecteur de vélos purement convolutionnel pour QQVGA (160x120, niveaux de gris).

Couches utilisées : Conv2d, Conv2d depthwise, ReLU, MaxPool, Add (et BatchNorm à
l'entraînement seulement, fusionné dans les convolutions à l'export).
Pas de concat, d'upsample, de sigmoïde ni d'exp dans le réseau : il sort des valeurs
brutes, le décodage (seuil sur logit, boîte = point ± distances, NMS) se fait à côté.

Sortie : ConvDet (N, 5, 15, 20), une cellule tous les 8 px ;
         ConvDet4 (N, 5, 30, 40), une cellule tous les 4 px, point (i, j) : x = 4j+2, y = 4i+2.
  canal 0 : logit de présence (score = sigmoid ; seuil 0,25 <=> logit > -1,0986)
  canaux 1-4 : distances gauche, haut, droite, bas du point de la cellule aux bords
               de la boîte, en unités de 8 px. Point de la cellule (i, j) : x = 8j+4, y = 8i+4.
"""
import torch, torch.nn as nn, torch.nn.functional as F

STRIDE = 8


def cbr(cin, cout, k=1, s=1, groups=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    if act: layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class IR(nn.Module):
    """Bloc résiduel inversé : pw expand + relu, dw kxk + relu, pw projection, add."""
    def __init__(self, c, e=2, k=5):
        super().__init__()
        h = c * e
        self.f = nn.Sequential(cbr(c, h), cbr(h, h, k, groups=h), cbr(h, c, act=False))
    def forward(self, x):
        return x + self.f(x)


class Down(nn.Module):
    """dw 3x3 stride 2 + pw (séparable)."""
    def __init__(self, cin, cout):
        super().__init__()
        self.f = nn.Sequential(cbr(cin, cin, 3, 2, groups=cin), cbr(cin, cout))
    def forward(self, x):
        return self.f(x)


class ConvDet(nn.Module):
    stride = 8
    def __init__(self, w=(16, 32, 96), n_mid=2, n_deep=6):
        super().__init__()
        c0, c1, c2 = w
        self.stem = nn.Sequential(cbr(1, c0, 3, 1), nn.MaxPool2d(2))        # 60x80, stride 2
        self.s4 = nn.Sequential(Down(c0, c1), *[IR(c1, 2, 3) for _ in range(n_mid)])   # 30x40
        self.s8 = nn.Sequential(Down(c1, c2), *[IR(c2, 2, 5) for _ in range(n_deep)])  # 15x20
        self.head = nn.Sequential(cbr(c2, c2, 3, groups=c2), cbr(c2, c2), nn.Conv2d(c2, 5, 1))
        self._init_head()
    def _init_head(self):
        nn.init.constant_(self.head[-1].bias, 0.0)
        with torch.no_grad(): self.head[-1].bias[0] = -4.6                 # prior p ~ 0,01
    def forward(self, x):                                                  # x : (N,1,120,160) dans [0,1]
        return self.head(self.s8(self.s4(self.stem(x))))


class ConvDet4(ConvDet):
    """Grille fine : sortie (N,5,30,40), une cellule tous les 4 px. Pas d'upsample possible avec les couches
    permises, donc tout l'étage profond tourne à 30x40 ; le champ récepteur (~160 px) vient des dw 5x5 empilés."""
    stride = 4
    def __init__(self, w=(16, 32, 48), n_mid=1, n_deep=8):
        nn.Module.__init__(self)
        c0, c1, c2 = w
        self.stem = nn.Sequential(cbr(1, c0, 3, 1), nn.MaxPool2d(2))                        # 60x80
        self.s4 = nn.Sequential(Down(c0, c1), *[IR(c1, 2, 3) for _ in range(n_mid)])        # 30x40
        self.s8 = nn.Sequential(cbr(c1, c2), *[IR(c2, 2, 5) for _ in range(n_deep)])        # 30x40 (nom gardé)
        self.head = nn.Sequential(cbr(c2, c2, 3, groups=c2), cbr(c2, c2), nn.Conv2d(c2, 5, 1))
        self._init_head()


def grid_points(h, w, device=None, stride=None):
    stride = stride or 160 // w
    ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    return xs.float() * stride + stride / 2, ys.float() * stride + stride / 2


def decode(out, conf=0.01, iou=0.5, max_det=20):
    """out : (N,5,H,W) brut -> liste de (boîtes xyxy en px, scores)."""
    from torchvision.ops import nms
    n, _, h, w = out.shape
    px, py = grid_points(h, w, out.device)
    res = []
    for o in out:
        s = o[0].sigmoid().flatten()
        d = o[1:].clamp(min=0) * STRIDE
        b = torch.stack([px - d[0], py - d[1], px + d[2], py + d[3]], -1).reshape(-1, 4)
        k = s > conf; b, s = b[k], s[k]
        keep = nms(b, s, iou)[:max_det]
        res.append((b[keep], s[keep]))
    return res


def fuse(model):
    """Fusionne chaque BatchNorm dans la convolution qui le précède (pour l'export)."""
    def fold(seq):
        mods = list(seq.children()); out = []; i = 0
        while i < len(mods):
            m = mods[i]
            if isinstance(m, nn.Conv2d) and i + 1 < len(mods) and isinstance(mods[i + 1], nn.BatchNorm2d):
                bn = mods[i + 1]
                c = nn.Conv2d(m.in_channels, m.out_channels, m.kernel_size, m.stride, m.padding, groups=m.groups, bias=True)
                sc = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                c.weight.data = m.weight.data * sc[:, None, None, None]
                b0 = m.bias.data if m.bias is not None else torch.zeros_like(bn.running_mean)
                c.bias.data = (b0 - bn.running_mean) * sc + bn.bias
                out.append(c); i += 2
            else:
                out.append(m); i += 1
        return out
    def walk(mod):
        for name, ch in mod.named_children():
            if isinstance(ch, nn.Sequential):
                walk(ch)
                setattr(mod, name, nn.Sequential(*fold(ch)))
            else:
                walk(ch)
    walk(model)
    return model


if __name__ == '__main__':
    m = ConvDet().eval()
    y = m(torch.zeros(1, 1, 120, 160)); print(y.shape, sum(p.numel() for p in m.parameters()))
