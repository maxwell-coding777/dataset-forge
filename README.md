# dataset-forge

Moteur de génération d'images synthétiques **basse résolution** (QQVGA 160×120, QVGA 320×240) pour entraîner des réseaux convolutionnels à la **détection d'objets**.

![Aperçu](docs/preview.png)

## Fonctionnalités

- **Arrière-plans procéduraux** : extérieur (ciel, horizon, sol), intérieur (mur, sol), textures organiques
- **Objets** : formes ombrées procédurales, ou **vraies découpes PNG** (`assets/objects/<classe>/*.png`)
- **Effets caméra réalistes** : exposition et balance des blancs, ombres portées, vignettage, flou, flou de bougé, bruit de capteur, compression JPEG
- **Annotations exactes** calculées à partir des pixels visibles, découpées aux bords de l'image
- **Export YOLO + COCO**, séparation train/val, `data.yaml` prêt pour Ultralytics
- **Reproductible** grâce à une graine (`seed`)

## Installation

```bash
pip install -r requirements.txt
# ou : pip install -e .
```

## Utilisation

```bash
python -m dataset_forge -c configs/default.yaml
python -m dataset_forge -r QQVGA -n 5000 -o output/qqvga
```

Résultat :

```
output/
├── images/{train,val}/000000.png
├── labels/{train,val}/000000.txt   # YOLO : classe cx cy w h (normalisés)
├── annotations_{train,val}.json    # COCO
├── data.yaml                       # pour Ultralytics YOLO
└── preview/                        # 16 aperçus agrandis avec les boîtes
```

Entraînement rapide avec YOLO :

```bash
yolo detect train data=output/data.yaml imgsz=320 model=yolov8n.yaml
```

## Utiliser de vrais objets (recommandé pour le réalisme)

Place des images PNG détourées (avec transparence) dans `assets/objects/<nom_de_classe>/`, puis indique les noms de classes dans `classes:` (fichier `configs/default.yaml`). Pour une classe sans découpe, le moteur utilise une forme procédurale.

## Tests

```bash
pytest
```
