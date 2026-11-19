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

Le moteur sert de **base** : le réalisme vient d'assets qui existent déjà, comme des modèles de véhicules réels, des textures photoscannées et des HDRI. Le procédural sert de repli et de complément.

```bash
uv sync --extra 3d --extra assets
uv run dataset-forge-assets fetch -c configs/assets.yaml     # télécharge depuis toutes les sources
uv run dataset-forge-assets validate                          # contrôle qualité + vignettes
uv run dataset-forge-assets review                            # planche assets/review.png
uv run dataset-forge-assets list                              # état du catalogue
```

| Source | Contenu | Licence |
|---|---|---|
| `url` | n'importe quel fichier (GitHub raw, archive .zip) | déclarée dans la config |
| `polyhaven` | HDRI, textures PBR photoscannées, modèles | CC0 |
| `ambientcg` | plus de 2 000 matériaux PBR | CC0 |
| `objaverse` | ~800k modèles 3D issus de Sketchfab, triés par catégories LVIS (car, bicycle, person...) | CC-BY / CC0 par objet |
| `sketchfab` | modèles téléchargeables, dont des scans de personnes : plusieurs requêtes par classe, filtres par mots-clés, tri par pertinence (token `SKETCHFAB_API_TOKEN`, ou network secret du proxy) | par modèle |

- **Catalogue** (`assets/catalog.json`) : origine, auteur et licence de chaque asset. Seules les licences permissives passent la validation. Seul le catalogue est versionné : sur un clone neuf, `fetch` retélécharge les fichiers manquants (les assets rejetés ne sont pas retéléchargés), et le rendu ignore un asset dont le fichier est absent.
- **Validation** : import, nombre de triangles, proportions plausibles pour la classe (écarte les jouets, maquettes et mauvaises catégories), détection des matériaux de carrosserie, vignette de revue. Les glTF compressés Draco sont décompressés automatiquement.
- **Rendu** : modèles réels mis à l'échelle réelle, carrosseries **recolorées** pour multiplier la diversité, textures photo plaquées à leur taille physique (avec usure procédurale par-dessus), HDRI à exposition normalisée.
- **Licences** : chaque image liste ses assets dans `manifest.jsonl`, et `ATTRIBUTION.md` est généré avec les crédits CC-BY.
- **Dosage** dans le preset : `real_asset_ratio`, `texture_probability`, `hdri_probability`.

Il reste possible de déposer des fichiers à la main : `assets/3d/<classe>/*.glb`, `assets/hdri/*.hdr`.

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
