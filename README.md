# dataset-forge

Brique réutilisable pour générer des datasets d'images **réalistes en basse résolution** (QQVGA 160×120, QVGA 320×240), **optimisés pour l'entraînement** de réseaux convolutionnels de **détection d'objets** qui tourneront sur une **petite caméra bas coût**.

Le point dur n'est pas de faire une belle image : c'est de reproduire **ce que voit le capteur cible**. Ce capteur a une optique molle, un fort vignettage, du flou de mouvement, du bruit, et un traitement interne (ISP) qui écrase les ombres et brûle les hautes lumières. Un modèle entraîné sur des rendus propres s'effondre sur ces images. La dégradation est donc simulée étape par étape, dans l'ordre physique, puis **mesurée** et comparée aux images du vrai capteur.

Deux moteurs de rendu partagent la même planification ML :

| Moteur | Usage | Rendu |
|---|---|---|
| `3d` | cas réels : piétons, vélos, voitures ; preset vélo dédié | Blender Cycles (CPU ou GPU) |
| `2d` | tests rapides, formes simples | procédural 2D |

![Aperçu : images finales QQVGA niveaux de gris, agrandies x3](docs/preview_bike.png)

*Images finales du preset vélo `bike3d` (160×120, niveaux de gris), agrandies ×3 sans lissage pour montrer les vrais pixels.*

## Dégradation capteur (QQVGA / QVGA)

![Étapes de la dégradation](docs/degradation.png)

La scène est rendue à une résolution **suréchantillonnée** (`render3d.supersample`, ×3 par défaut). L'optique est appliquée à cette résolution. L'image est ensuite **intégrée sur les pixels du capteur** (moyenne par blocs), au lieu d'être rendue directement en 160×120, ce qui donnerait une image trop propre et trop nette. Puis viennent le capteur et l'ISP, à la résolution finale.

| Étape | Effet | Paramètre (`camera:`) |
|---|---|---|
| Optique | vignettage (*lens shading*) : coins à 20-60 % du centre | `vignette`, `vignette_power` |
| | flou optique, mise au point approximative | `blur_sigma` (px de l'image finale) |
| | bougé de la caméra | `motion_px`, `motion_angle` |
| Scène | **flou de mouvement des objets** : temps de pose × vitesse par classe, calculé par Cycles | `scene3d.shutter_ms`, `scene3d_options.object_speed` |
| Pixels | intégration sur la surface du pixel (réduction par moyenne) | `render3d.supersample` |
| Capteur | auto-exposition pondérée au centre | `ae_target` |
| | conversion monochrome **avant** le bruit (capteur N&B) | `color_mode: grayscale` |
| | bruit photonique (∝ √signal), bruit de lecture, bruit de lignes (CMOS) | `noise`, `read_noise`, `row_noise` |
| | saturation : hautes lumières brûlées | — |
| ISP | courbe de tons : ombres écrasées, contraste | `gamma`, `contrast` |
| | débruitage : aplats lissés, contours conservés | `denoise`, `denoise_radius`, `denoise_edge` |
| | noir relevé (piédestal) | `black_level` |
| | renforcement de netteté, avec halos autour des contours | `sharpen`, `sharpen_radius` |
| | compression | `jpeg_quality` |

Chaque valeur est tirée par image selon la distribution déclarée dans la config, puis enregistrée dans `manifest.jsonl`. On peut ainsi analyser les erreurs du modèle selon le flou, le bruit ou le vignettage.

### Calibrer sur le capteur cible

```bash
uv run dataset-forge-sensor --ref chemin/images_capteur --gen output/street3d/images
```

L'outil mesure sur les deux jeux le vignettage, le niveau de noir, la médiane, les blancs et la part brûlée, le contraste, la netteté, le bruit et les halos. Pour chaque mesure, il indique si la valeur du capteur tombe dans l'intervalle [p10, p90] du dataset. Le but n'est pas de copier une image, mais que les distributions du dataset **encadrent** le capteur. On élargit ou on décale les plages de `camera:` jusqu'à ce que toutes les mesures soient couvertes.

### Mesurer l'écart réel / synthétique (`dataset-forge-realism`)

```bash
uv run dataset-forge-realism --ref chemin/images_capteur --gen output/bike3d/images -o output/realism
```

Le test fonctionne avec quelques images capteur seulement : il compare des **morceaux de 32×32 px** et non des images entières. Sur chaque morceau, il calcule une vingtaine de descripteurs interprétables :
- luminosité et contraste ;
- détail fin ;
- contours (force et directions) ;
- spectre de fréquences ;
- texture locale (motifs binaires locaux) ;
- bruit en zone plane ;
- blocs JPEG et bruit de lignes.

Il donne ensuite :
- pour **chaque descripteur**, à quel point il sépare le réel du synthétique, et dans quel sens ;
- un **classifieur** qui combine ces descripteurs, validé en mettant de côté une image réelle entière à chaque fois. Son AUC vaut 0,5 si le réel et le synthétique sont indiscernables, et 1,0 s'ils sont parfaitement séparables ;
- des **cartes** qui montrent les zones qui paraissent synthétiques, et une galerie des morceaux générés les plus faciles à démasquer.

![Cartes réel / synthétique](docs/realism_reel.png)

*Images capteur : en bleu les zones jugées réelles, en rouge celles prises pour du synthétique.*

Sur les 8 images de calibration, le test a guidé deux séries de corrections.

| Étape | AUC |
|---|---|
| Départ | 0,88 |
| Chaîne capteur : moins de bruit, **débruitage d'ISP** (`camera.denoise`), netteté peu accentuée, moins de compression | 0,78 |
| **Sol réaliste** (`scene3d_options.ground`) : usure sur tous les sols (taches, grain, fissures, humidité), feuilles et gravillons en 3D, ombres de feuillage | 0,74 |

Les réglages de la chaîne capteur sont testés en ré-appliquant la dégradation aux rendus propres, sans re-rendre. Un flou plus faible ou une netteté plus forte **creusent** l'écart, jusqu'à 0,94 : la netteté apparente des images capteur vient de leur contenu (tapis de feuilles très contrasté), pas de l'optique. Avec 8 images prises dans peu de lieux, les écarts de ±0,03 relèvent du bruit de mesure. Une vidéo du capteur, dont on extrait des centaines d'images, rendrait la mesure plus fine.

### Taille minimale des objets annotés

À 160×120, un piéton de 6 px de haut est illisible. L'annoter en ferait du bruit, et le laisser dans l'image sans l'annoter apprendrait au modèle qu'un piéton est du fond (YOLO n'a pas de notion d'« ignore »). Donc :

- **`render3d.min_object_px`** (12 px par défaut) : avant de placer un objet, sa taille apparente est projetée depuis la caméra (hauteur et longueur typiques de la classe). Un objet qui serait plus petit **n'est pas placé**.
- **`render3d.min_box_px`** (8 px) : un objet devenu trop petit à cause d'une occlusion ou d'une troncature reste dans l'image, mais il est marqué `ignore` dans COCO et retiré du YOLO.

Le seuil est en pixels, car la reconnaissance dépend du nombre de pixels de l'objet. En QVGA, des objets deux fois plus loin restent donc admis.

## Preset vélo : `configs/bike3d.yaml`

Dataset de **détection de vélos sur pistes cyclables**, en ville ou en parc, calé sur le jeu de calibration du capteur cible (QQVGA, niveaux de gris, grand angle).


```bash
uv run dataset-forge -c configs/bike3d.yaml                          # 24 images d'aperçu
uv run dataset-forge -c configs/bike3d.yaml -n 10000 -o output/bike_qqvga
uv run dataset-forge-sensor --ref <images capteur> --gen output/bike_qqvga/images
```

| Règle | Mise en œuvre | Paramètre |
|---|---|---|
| Une seule classe, la boîte couvre **le vélo seul** | le cycliste n'est pas annoté, il masque une partie du vélo | `classes: [bicycle]` |
| **Toujours un cycliste** sur le vélo | vélos procéduraux et vrais modèles : selle et guidon repérés dans le maillage | `rider_probability: 1.0` |
| Taille **min / max** des vélos | proportion de l'image = max(largeur / W, hauteur / H) ; le placement vise une tranche de taille (quotas), puis l'objet est vérifié après rendu | `render3d.object_size.bicycle: [0.25, 0.6]`, `size_bins` |
| Surface minimale (reconnaissable en QQVGA) | aire de la boîte ≥ 6 % de l'image (~1 150 px², ex. 47 × 25) ; vélos du jeu de calibration : 6 à 14 % | `render3d.min_box_area.bicycle: 0.06` |
| Peu d'images vides | si la caméra tirée ne permet aucun vélo valide, nouvelle prise de vue ; 10 % d'images sans vélo gardées comme négatifs | `render3d.empty_image_ratio`, `empty_retries` |
| **Vu de côté**, les deux roues visibles | angle entre la visée et la perpendiculaire au vélo ≤ 25° ; chaque roue (tiers avant / arrière) visible à 50 % au moins | `render3d.view_angle`, `min_wheel_visibility` |
| Jamais de vélo visible non annoté | un vélo hors critères (taille, surface, angle, roues, occlusion) est **retiré de l'image** (pas seulement marqué `ignore`) | `render3d.drop_ignored` |
| Points de vue du capteur | plongée au-dessus de la piste (2,2-4 m, 30-50°) ou caméra basse (0,7-1,8 m, 8-28°), en travers de la piste (70-90°) | `scene3d.camera_setup`, `scene3d_options.camera_setups` |
| Ville ou parc | rue avec piste cyclable, ou allée de parc (sol de feuilles mortes, sous-bois) | `scene3d.environment` |
| Objectif grand angle | distorsion en barillet, appliquée à l'image **et aux boîtes** | `camera.distortion` |
| Scènes vivantes | 1 à 3 vélos, qui se croisent sur les pistes à double sens ; flou de mouvement | `objects_per_image`, `two_way_probability`, `shutter_ms` |
| Contexte **non annoté** | piétons (dont certains traversent la piste), voitures en fond, **trottinettes** avec conducteur, **scooters et motos garés** (vrais modèles : deux roues, mais pas des vélos) | `scene3d_options.distractors`, `configs/assets_negatives.yaml` |
| Détails et arrière-plans | herbe en relief (brins) sur les accotements et sols de parc, herbes folles le long des bordures et au pied des murs, buissons irréguliers, façades détaillées (encadrements, portes, balcons, auvents, gouttières, climatiseurs), regards, bacs, bornes, déchets, marquages vélo, haies, barrières, mobilier urbain réel. Créés seulement dans la zone vue, et regroupés en un maillage par matériau (coût de rendu maîtrisé). Jamais de vélo garé : il serait visible sans être annoté | `scene3d_options.dressing` |
| **Météo** | `clear` (ombres dures), `overcast` (lumière diffuse), `rain` (sol mouillé, flaques, traînées de pluie, voile), `fog` (brouillard selon la profondeur réelle), `dusk` (soleil rasant, scène sombre) ; ciel HDRI choisi par tags, gain capteur plus fort quand il fait sombre | `scene3d.weather`, `scene3d_options.weather_effects` |
| Vélos variés | ~70 vrais modèles (ville, hollandais, électrique, pliant, cargo, route, VTT, vintage) + vélos procéduraux de 5 types (ville à cadre ouvert, commuter, route, VTT, cargo) avec garde-boue, porte-bagages, sacoche, panier ; cyclistes plus ou moins penchés, casques, sacs à dos | `real_asset_ratio`, `configs/assets_bike.yaml` |
| Cyclistes en groupe | en file ou côte à côte, même voie et même sens | `group_probability` |
| **Sol réaliste** | couche d'usure sur tous les sols (taches à trois échelles, grain, fissures, humidité), feuilles et gravillons en 3D en plaques, ombres de feuillage par temps ensoleillé | `scene3d_options.ground` |
| Sols photographiques | textures d'allées (gravier) et de sols de parc (feuilles, terre), en plus des routes, trottoirs et façades | rôles `path`, `ground` |
| **Cyclistes réalistes** | vrais scans de personnes riggés (squelettes Renderpeople ou Mixamo) posés sur le vélo par un **calcul analytique** : chaque membre est résolu en deux segments (genou vers l'avant, coude vers le bas et l'arrière), et chaque os est orienté en espace monde vers l'articulation suivante, indépendamment des axes propres au squelette. Bassin sur la selle, pieds sur les pédales, mains au guidon, buste penché selon le vélo, regard vers l'avant. Contrôle qualité : la pose est rejetée si un pied ou une main manque sa cible, si la taille debout sort de 1,45-2,1 m, ou si un genou est mal placé. Dans ce cas, cycliste procédural | `render3d.real_rider_ratio` (0,85) |

**Météo** : une image finale par météo (clear, overcast, rain, fog, dusk).

![Météo](docs/weather.png)

**Cyclistes** : vrais scans posés sur des vélos réels et procéduraux, rendus avant dégradation.

![Cyclistes](docs/riders.png)

## Produire à grande échelle et entraîner

### Rendu parallèle par lots (`dataset-forge-parallel`)

```bash
uv run dataset-forge-parallel -c configs/bike3d.yaml -n 10000 -j 4 -o output/bike_qqvga
```

Le dataset est découpé en lots de 250 images (`--shard-size`). Chaque lot est un dataset complet et reproductible, avec sa propre graine, son plan stratifié et ses quotas. Les lots sont rendus en parallèle, `-j` à la fois, et chaque processus reçoit sa part des cœurs (`render3d.threads`). La fusion renumérote les images, regroupe YOLO, COCO, le manifeste et les crédits, puis refait le rapport qualité et la mesure de redondance **sur l'ensemble**, y compris entre lots.

**Reprise** : relancer la même commande. Les lots terminés sont gardés, un lot interrompu est refait. `--merge-only` fusionne sans rendre.

### Temps de rendu

Mesure sur CPU, preset `bike3d` (image 160×120 rendue en 480×360) : **~16 s par image**, contre 39 s avant optimisation. Le temps de chaque étape est enregistré pour chaque image dans le manifeste (`params.timing_s` : scène, Cycles, post-traitement).

- **Rien d'invisible.** Le décor n'est construit que sur la portion de rue vue par la caméra. Juste avant le rendu, tout objet hors champ et trop loin pour projeter une ombre dans l'image est supprimé (`render3d.cull`). Une scène passe d'environ 6,8 millions à moins de 0,4 million de polygones.
- **Pas de rendu inutile.** Une image sans objet qui sera rejetée est abandonnée avant Cycles.
- **Modèles allégés**, générés une fois avec `uv run dataset-forge-assets lod` : budget de triangles par classe, squelette conservé, textures 512 px, pièces fusionnées. Ils sont utilisés automatiquement (`render3d.use_lod`).
- **Cycles réglé pour la basse résolution** : 2 rebonds, pas de caustiques, échantillonnage adaptatif à 0,03, herbe en rubans, textures plafonnées.

### Rendu GPU

`render3d.device: auto` (preset `bike3d`) utilise le premier backend disponible parmi OptiX, CUDA, HIP, Metal et oneAPI, sinon le CPU. Valeurs possibles : `cpu`, `gpu`, `auto`.

### Augmentation d'entraînement calée sur le capteur (`dataset-forge-augment`)

Le rendu fixe une dégradation par image. L'augmentation en ajoute à chaque époque, sans re-rendre. Les amplitudes sont une fraction (`--strength`, 0,5 par défaut) des plages de `camera:` : flou, bougé, bruit, gamma, contraste, vignettage, distorsion, JPEG. S'y ajoutent un miroir horizontal (vélos de profil dans les deux sens) et un léger recadrage. Les boîtes YOLO suivent les transformations géométriques. Une boîte réduite sous `min_box_area` n'est plus comptée, et le niveau de gris est conservé.

```bash
uv sync --extra train
uv run dataset-forge-augment -c configs/bike3d.yaml --data output/bike_qqvga --preview aug.png        # planche
uv run dataset-forge-augment -c configs/bike3d.yaml --data output/bike_qqvga --copies 2 -o output/bike_aug
```

![Augmentation](docs/augment.png)

*Colonne 1 : image rendue. Colonnes suivantes : tirages augmentés, avec les boîtes recalculées.*

Pour l'utiliser en ligne, dans sa propre boucle d'entraînement :

```python
from dataset_forge.augment import sensor_augmentations
aug = sensor_augmentations("configs/bike3d.yaml")
out = aug(image=img, bboxes=yolo_boxes, class_labels=labels)
```

### Audit avant l'entraînement (`dataset-forge-audit`)

```bash
uv run dataset-forge-audit --data output/bike_qqvga -c configs/bike3d.yaml
```

À grande échelle, on ne regarde pas toutes les images. L'audit signale les images douteuses dans `audit.md` : boîte hors des bornes de taille ou de surface, deux boîtes qui se chevauchent (IoU > 0,5), objet très masqué, image sans contraste, noire ou blanche. Il produit aussi deux planches : `audit_random.png`, un tirage aléatoire pour la revue visuelle, et `audit_flagged.png`, les cas signalés avec leur raison.

### Inspirations

Ces outils reprennent des idées éprouvées par d'autres projets :

- **Kubric** : rendu distribué en lots reproductibles.
- **BlenderProc** : choix du périphérique de rendu.
- **Albumentations** : augmentation qui conserve les boîtes.

La calibration sur le vrai capteur (`dataset-forge-sensor`) reste l'étape à ne pas sauter.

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

Autres fonctionnalités : résolutions QQVGA (160×120) et QVGA (320×240), images **couleur ou niveaux de gris** (`color_mode`), dégradation capteur calibrable, export **YOLO + COCO**, `data.yaml` prêt pour Ultralytics.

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
uv run dataset-forge -c configs/street3d.yaml         # 24 images : QQVGA, niveaux de gris, capteur cible
uv run dataset-forge -c configs/street3d.yaml -n 5000 -o output/street_qqvga
uv run dataset-forge -c configs/street3d.yaml -n 5000 -r QVGA -m rgb -o output/street_qvga_rgb
```

![Aperçu du preset rue](docs/preview3d.png)

*Preset rue `street3d` (piétons, vélos, voitures), pour comparaison.*

- **Scène de rue procédurale** : chaussée de 1 à 4 voies, pistes cyclables (rouges, vertes ou en enrobé), trottoirs, bordures, marquages, passages piétons, bâtiments. **Mobilier urbain** réel ou procédural (arbres, lampadaires, panneaux, bancs, poubelles, bornes, armoires électriques...), placé au bord de la chaussée ou côté bâtiments. Le décor sert de vrais négatifs, et les objets annotés l'évitent.
- **Caméra** : hauteur, plongée, angle avec la route (3/4), focale et roulis, chacun suivant une distribution déclarée.
- **Lumière** : ciel physique (hauteur et direction du soleil, temps couvert) ou **HDRI** réels.
- **Objets** : voitures (berline, citadine, SUV, utilitaire), vélos avec ou sans cycliste, piétons (marche ou à l'arrêt), placés dans les zones plausibles (`class_zones`).
- **Annotations exactes** : boîtes 2D par projection 3D, **visibilité** (occlusion calculée par lancer de rayons) et **troncature**. Aucun objet n'est placé sous la taille minimale (`min_object_px`). Un objet trop masqué ou tronqué est marqué `ignore` dans COCO et retiré du YOLO.
- **Équilibre** : quotas classe × position dans l'image. En plongée, la position fixe la distance, donc équilibrer les positions équilibre aussi les tailles.

Durée : ~10 à 15 s par image sur CPU (rendu 480×360 suréchantillonné pour une image QQVGA, 16 échantillons + débruitage, vrais assets).

### Réalisme : vrais assets

Le moteur sert de **base** : le réalisme vient d'assets qui existent déjà, comme des modèles de véhicules réels, des textures photoscannées et des HDRI. Le procédural sert de repli et de complément.

```bash
uv sync --extra 3d --extra assets
uv run dataset-forge-assets fetch -c configs/assets.yaml     # télécharge depuis toutes les sources
uv run dataset-forge-assets fetch -c configs/assets_bike.yaml  # + vélos, textures de sols, HDRI par météo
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
- **Dosage** dans le preset : `real_asset_ratio`, `real_prop_ratio`, `texture_probability`, `hdri_probability`.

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
