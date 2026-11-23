"""Entraîne une variante sur output/bike2k. usage : train2k.py <A|B|C> <epochs> <nom>"""
import sys, torch
from ultralytics import YOLO
var, epochs, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
torch.set_num_threads(4)
cfg = {'A': ('yolov8n.yaml', 160), 'B': ('train/yolov8n-qqvga.yaml', 160), 'C': ('yolov8n.yaml', 320)}[var]
m = YOLO(cfg[0]).load('yolov8n.pt')
m.train(data='output/bike2k/data.yaml', imgsz=cfg[1], epochs=epochs, batch=32, device='cpu',
        workers=1, project='runs', name=name, exist_ok=True, mosaic=1.0, close_mosaic=10,
        fliplr=0.5, hsv_h=0, hsv_s=0, hsv_v=0.3, degrees=0, scale=0.3, translate=0.1, plots=False, patience=100)
