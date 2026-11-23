"""Comparaison fine sur les 8 images réelles : AP50, mAP50-95, IoU de la meilleure détection, confiance.
usage : compare_real.py <poids> [<poids> ...]   (ConvDet v1/v2 : .pt d'un state_dict ; YOLO : .pt Ultralytics)"""
import sys, numpy as np, torch
from pathlib import Path
paths = sys.argv[1:]
sys.argv = [sys.argv[0], '1', '_cmp']
import train_convdet as T
from torchvision.ops import box_iou

x, gts = T.load_real()


def preds_for(w):
    name = Path(w).name
    if name.startswith('convdet'):
        import convdet, convdet_v2
        v2 = 'v2' in name
        m = convdet_v2.ConvDetV2() if v2 else convdet.ConvDet()
        m.load_state_dict(torch.load(w)); m.eval()
        with torch.no_grad(): return (convdet_v2 if v2 else convdet).decode(m(x), conf=0.001, iou=0.7, max_det=300)
    from ultralytics import YOLO
    m = YOLO(w); out = []
    for im in x:
        a = np.stack([(im[0].numpy() * 255).astype(np.uint8)] * 3, -1)
        r = m.predict(a, imgsz=160, conf=0.001, iou=0.7, max_det=300, verbose=False)[0]
        out.append((r.boxes.xyxy.float(), r.boxes.conf.float()))
    return out


print(f"{'modèle':28s} AP50   mAP50-95  IoU moyen (min)  conf moyenne   IoU par image")
for w in paths:
    p = preds_for(w)
    ap50 = T.ap_at(p, gts, 0.5); ap = np.mean([T.ap_at(p, gts, t) for t in np.arange(0.5, 0.96, 0.05)])
    ious, confs = [], []
    for (b, s), g in zip(p, gts):
        i = int(s.argmax()); ious.append(float(box_iou(b[i:i+1], g).max())); confs.append(float(s[i]))
    print(f"{Path(w).name:28s} {ap50:.3f}  {ap:.3f}     {np.mean(ious):.3f} ({min(ious):.2f})    {np.mean(confs):.2f}          "
          + ' '.join(f'{v:.2f}' for v in ious))
