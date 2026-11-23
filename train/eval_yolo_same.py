"""Évalue un YOLO avec le code de métrique de train_convdet (val bike2k + 8 réelles)."""
import sys, torch, numpy as np
sys.argv = [sys.argv[0], '1', '_tmp'] + sys.argv[1:]
from ultralytics import YOLO
import train_convdet as T
w = sys.argv[3]; m = YOLO(w)
def run(x, gts, conf):
    preds = []
    for im in x:
        a = (im[0].numpy() * 255).astype(np.uint8); a = np.stack([a] * 3, -1)
        r = m.predict(a, imgsz=160, conf=conf, iou=0.7, max_det=300, verbose=False)[0]
        preds.append((r.boxes.xyxy.float(), r.boxes.conf.float()))
    return T.ap_at(preds, gts, 0.5), np.mean([T.ap_at(preds, gts, t) for t in np.arange(0.5, 0.96, 0.05)])
xva, bva = T.load('val'); xre, bre = T.load_real()
print(w, 'val mAP50 %.3f mAP50-95 %.3f' % run(xva, bva, 0.001), '| réel AP50 %.3f' % run(xre, bre, 0.01)[0])
