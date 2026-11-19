# dataset-forge

Moteur de génération d'images synthétiques **basse résolution** (QQVGA 160×120, QVGA 320×240) pour entraîner des réseaux convolutionnels à la **détection d'objets**.

![Aperçu](docs/preview.png)

## Conçu pour l'entraînement ML

Le dataset est **planifié avant d'être rendu**, et chaque paramètre suit une distribution déclarée dans `configs/default.yaml`.

| Objectif | Mécanisme |
|---|---|
| Distributions maîtrisées | Les paramètres d'image (scène, caméra, nombre d'objets) sont tirés par **hypercube latin** : chaque paramètre est stratifié, ce qui fait coller les histogrammes à la cible, même sur un petit dataset |
| Équilibre des objets | Équilibrage par **quotas** sur la grille *classe × taille × position* : chaque objet va dans la cellule la plus en retard |
| Pas de redondance | Empreinte perceptuelle (dHash 256 bits) : les quasi-doublons sont rejetés puis régénérés |
| Diversité | Fonds, objets et effets sont procéduraux, le recouvrement des objets est limité (`max_iou`), et un score de diversité figure dans le rapport |
| Validation représentative | Le split train/val est entrelacé sur le plan, donc la validation couvre tout l'espace des paramètres |
| Traçabilité | `manifest.jsonl` contient les paramètres exacts de chaque image, ce qui permet d'analyser les erreurs du modèle selon le flou, la taille, etc. |
| Vérification | `report.md` / `report.json` donnent les histogrammes, les scores d'équilibre (1.0 = parfait) et la redondance |
| Reproductibilité | Une même graine produit le même dataset, au bit près |

Autres fonctionnalités : résolutions QQVGA (160×120) et QVGA (320×240), images **couleur ou niveaux de gris** (`color_mode`), effets caméra réalistes, export **YOLO + COCO**, `data.yaml` prêt pour Ultralytics.

## Installation (uv)

```bash
uv sync
```

## Utilisation

```bash
uv run dataset-forge -c configs/default.yaml
uv run dataset-forge -c configs/default.yaml -r QQVGA -m grayscale -n 5000 -o output/qqvga_gray
```

Résultat :

```
output/
├── images/{train,val}/000000.png
├── labels/{train,val}/000000.txt   # YOLO : classe cx cy w h (normalisés)
├── annotations_{train,val}.json    # COCO
├── data.yaml                       # pour Ultralytics YOLO
├── manifest.jsonl                  # paramètres de chaque image
├── report.md / report.json         # rapport qualité
└── preview/                        # 16 aperçus agrandis avec les boîtes
```

## Utiliser de vrais objets (recommandé pour le réalisme)

Place des images PNG détourées (avec transparence) dans `assets/objects/<nom_de_classe>/`, puis indique les noms de classes dans `classes:` (fichier `configs/default.yaml`). Pour une classe sans découpe, le moteur utilise une forme procédurale.

## Tests

```bash
uv run pytest
```
