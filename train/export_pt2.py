import sys, torch  # usage : export_pt2.py <best.pt> <sortie.pt2>
from ultralytics import YOLO
m = YOLO(sys.argv[1]).model.float().eval().fuse()
for p in m.parameters(): p.requires_grad_(False)
det = m.model[-1]; det.export = True; det.format = 'pt2'
x = torch.rand(1, 3, 160, 160)
with torch.no_grad():
    ref = m(x); ref = ref[0] if isinstance(ref, (list, tuple)) else ref
    ep = torch.export.export(m, (x,))
torch.export.save(ep, sys.argv[2])
ep2 = torch.export.load(sys.argv[2])
y = ep2.module()(x); y = y[0] if isinstance(y, (list, tuple)) else y
print('out', tuple(y.shape), 'max diff', (y - ref).abs().max().item())
