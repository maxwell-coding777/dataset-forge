# dataset-forge

Brique réutilisable pour générer des datasets d'images **réalistes en basse résolution** (QQVGA 160×120, QVGA 320×240), **optimisés pour l'entraînement** de réseaux convolutionnels de **détection d'objets**.

Deux moteurs de rendu partagent la même planification ML :

| Moteur | Usage | Rendu |
|---|---|---|
| `3d` | cas réels : piétons, vélos, voitures en vue 3/4 haute | Blender Cycles (CPU ou GPU) |
| `2d` | tests rapides, formes simples | procédural 2D |

![Aperçu 3D](docs/preview3d.png)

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

## Moteur 3D

```bash
uv sync --extra 3d                                    # installe Blender (bpy)
uv run dataset-forge -c configs/street3d.yaml         # 24 images d'aperçu
uv run dataset-forge -c configs/street3d.yaml -n 5000 -m grayscale -r QQVGA -o output/street_gray
```

- **Scène de rue procédurale** : chaussée de 1 à 4 voies, pistes cyclables (rouges, vertes ou en enrobé), trottoirs, bordures, marquages, passages piétons, bâtiments, arbres, poteaux et panneaux. Le décor sert de vrais négatifs.
- **Caméra** : hauteur, plongée, angle avec la route (3/4), focale et roulis, chacun suivant une distribution déclarée.
- **Lumière** : ciel physique (hauteur et direction du soleil, temps couvert) ou **HDRI** réels.
- **Objets** : voitures (berline, citadine, SUV, utilitaire), vélos avec ou sans cycliste, piétons (marche ou à l'arrêt), placés dans les zones plausibles (`class_zones`).
- **Annotations exactes** : boîtes 2D par projection 3D, **visibilité** (occlusion calculée par lancer de rayons) et **troncature**. Un objet trop masqué ou trop petit est marqué `ignore` dans COCO et retiré du YOLO, pour ne pas apprendre de faux négatifs.
- **Équilibre** : quotas classe × position dans l'image. En plongée, la position fixe la distance, donc équilibrer les positions équilibre aussi les tailles.

Durée : ~5 s par image en 320×240 sur CPU (16 échantillons + débruitage).

### Réalisme : vrais assets

Le moteur prend automatiquement les vrais assets s'ils sont présents, sinon il utilise les modèles procéduraux :

```
assets/
├── 3d/person/*.glb     # modèles 3D (.glb, .gltf, .blend), normalisés automatiquement
├── 3d/bicycle/*.glb    #   (posés au sol, orientés, mis à l'échelle réelle)
├── 3d/car/*.glb
└── hdri/*.hdr          # environnements HDRI (éclairage + reflets)
```

```bash
uv run python -m dataset_forge.fetch --hdri 20      # HDRI CC0 depuis Poly Haven
```

Sources libres conseillées : Poly Haven (HDRI, textures, modèles CC0), Sketchfab (filtrer CC0/CC-BY), Quaternius, Kenney, ainsi que MakeHuman/MPFB pour générer des humains variés.

### Ajouter une classe

```python
from dataset_forge.render3d.objects3d import register_object, Built

@register_object("scooter", footprint=0.8)
def build_scooter(rng, ctx=None) -> Built:
    ...  # objet au sol (z = 0), orienté vers +X
```

Une autre solution : déposer des modèles dans `assets/3d/scooter/` et ajouter `scooter` à `classes`.

## Utiliser de vrais objets en 2D

Place des images PNG détourées (avec transparence) dans `assets/2d/<nom_de_classe>/`, puis indique les noms de classes dans `classes:` (fichier `configs/default.yaml`). Pour une classe sans découpe, le moteur utilise une forme procédurale.

## Tests

```bash
uv run pytest
```
