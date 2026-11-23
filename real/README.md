# Images capteur annotées

8 images réelles de la caméra cible (160×120, niveaux de gris), utilisées pour tester les détecteurs entraînés
sur le dataset synthétique. Boîte = vélo seul.

- `images/<n>.png`, `labels/<n>.txt` (format YOLO, classe 0 = vélo), `boxes_px.json` (mêmes boîtes en pixels xyxy).
- Attention : les images 1 et 6 sont identiques, et ces images ont aussi servi à calibrer le rendu.
