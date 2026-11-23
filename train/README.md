# Entraînement et benchmark des détecteurs de vélos (QQVGA 160×120)

Scripts lancés depuis la racine du dépôt, sur le dataset `output/bike2k` (généré avec `configs/bike3d.yaml`).
Les 8 images capteur annotées sont attendues dans `real/` (`real/images/<n>.png`, `real/labels/<n>.txt`, format YOLO),
non versionnées ; chemin modifiable avec `REAL_DIR`.

## Modèles (`models/`)

| Fichier | Modèle | Entrée | Params | GFLOPs | Val mAP50 / mAP50-95 | 8 réelles AP50 (trouvés) |
|---|---|---|---|---|---|---|
| `yolov8n_160_A.pt` | YOLOv8n | 160 | 3,0 M | 0,55 | 0,995 / 0,86 | 0,87 (7/8) |
| `yolov8n_qqvga160_B.pt` / `.pt2` | YOLOv8n sans P5 (`yolov8n-qqvga.yaml`) | 160 | 0,98 M | 0,66 | 0,997 / 0,857 | 1,00 (8/8) |
| `yolov8n_320_C.pt` | YOLOv8n | 320 | 3,0 M | 2,21 | 0,995 / 0,89 | 1,00 (8/8) |
| `convdet_v1.pt` / `.pt2` | ConvDet v1, conv pur, grille 8 px, 60 ép. | 1×120×160 | 0,28 M | 0,19 | 0,985 / 0,742 | 1,00 (8/8) |
| `convdet_v2.pt` / `.pt2` | ConvDet v2, conv pur, grille 4 px, rep + GFL, 100 ép. | 1×120×160 | 0,14 M | 0,34 | 0,988 / 0,826 | 1,00 (8/8) |
| `convdet_v2_kd.pt` / `.pt2` | ConvDet v2 distillé depuis YOLOv8n QQVGA (`train_kd.py`), 100 ép. | 1×120×160 | 0,14 M | 0,34 | 0,985 / 0,825 | 1,00 (8/8) |

Sur les 8 images réelles (`compare_real.py`), mAP50-95 / IoU moyen : ConvDet v2 0,637 / 0,800, ConvDet v2 distillé
0,728 / 0,824, YOLOv8n QQVGA 0,615 / 0,805 (indicatif : 8 images, dont 2 identiques).

Mêmes données et même recette (60 époques, 100 pour ConvDet v2, AdamW 0,002, batch 32×2, mosaïque coupée les 10 dernières époques,
mêmes augmentations). Les YOLO partent des poids COCO, ConvDet de zéro.

## ConvDet (conv, dw-conv, relu, maxpool, add uniquement)

- `convdet.py` : v1, sortie `(N, 5, 15, 20)` : logit de présence + distances l, t, r, b en unités de 8 px depuis
  le point (8j+4, 8i+4). Décodage (seuil sur logit, boîte, NMS) hors réseau.
- `convdet_v2.py` : v2, grille 4 px, branches re-paramétrables (RepVGG/MobileOne) fusionnées à l'export,
  tête GFL (QFL + DFL 16 cases de 4 px). Sortie `(N, 65, 30, 40)`.
- `train_convdet.py <epochs> <nom>` (v1), `train_v2.py <epochs> <nom>` (v2), `train_kd.py <epochs> <nom> [prof.pt]` (v2 distillé :
  scores denses, LD sur P2, imitation des caractéristiques P2 du professeur).
- `compare_real.py <poids> ...` : comparaison fine sur les 8 images réelles (AP50, mAP50-95, IoU par image).
- `export_convdet.py <best.pt|init> <sortie.pt2>` (v1) / `export_v2.py <best.pt|init> <sortie.pt2>` (v2, fusion des branches) : export `torch.export`.
- `eval_conv_real.py <poids> [figure.png]` : AP50 et détections sur les 8 images réelles (v1 ou v2, selon le nom du fichier).

## YOLO

- `train2k.py <A|B|C> <epochs> <nom>` (Ultralytics 8.4), `export_pt2.py <best.pt> <sortie.pt2>`.
- `eval_real.py <poids> <classe> [imgsz] [nom]` : AP50 sur les 8 images réelles.
- `eval_yolo_same.py <poids>` : évalue un YOLO avec le code de métrique de ConvDet (comparaison à l'identique).
