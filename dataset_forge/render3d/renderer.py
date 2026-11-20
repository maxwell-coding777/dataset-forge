"""Rendu 3D d'un ImagePlan avec Blender (Cycles) + annotations exactes.

Annotations par objet :
- boîte 2D : projection de tous les sommets, découpée au cadre de l'image
- visibility : part des points (dans le cadre) non masqués par un autre objet (lancer de rayons)
- truncation : part des points hors du cadre
"""
from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from PIL import Image

from ..effects import apply_camera, distort_points
from ..engine import BBox, Sample
from ..sampling import ImagePlan, ObjectPlan
from . import bl
from .assets import AssetLibrary3D
from .objects3d import OBJECTS
from .scene3d import (build_props, build_street, clear_camera_surroundings, pixel_to_ground, resolve_camera_setup,
                      setup_camera, setup_world)

DEFAULT_ZONES = {
    "car": {"road": 1.0},
    "bicycle": {"bike_lane": 0.8, "road": 0.1, "sidewalk": 0.1},
    "person": {"sidewalk": 0.75, "bike_lane": 0.05, "road": 0.1, "verge": 0.1},
}


def _descendants(o) -> list:
    return bl.descendants(o, include_root=False)


# Météo : modifie la lumière, le sol, le ciel (tags des HDRI) et le capteur de façon cohérente.
# Chaque entrée : plages tirées par image ; `gain` = gain capteur (plus de bruit quand il fait sombre).
WEATHER = {
    "clear":    {"overcast": (0.0, 0.25), "hdri_tags": ("clear", "partly cloudy", "pure skies", "midday")},
    "overcast": {"overcast": (0.65, 0.95), "hdri_tags": ("overcast", "low contrast"), "hdri_probability": 0.4,
                 "wet": (0.0, 0.3), "gain": 1.2},
    "rain":     {"overcast": (0.85, 1.0), "hdri_tags": ("overcast",), "hdri_probability": 0.2, "wet": (0.6, 1.0),
                 "rain": (0.3, 1.0), "fog_visibility": (80.0, 200.0), "exposure_ev": (-0.9, -0.2), "gain": 1.6},
    "fog":      {"overcast": (0.6, 0.95), "hdri_tags": ("overcast", "low contrast"), "hdri_probability": 0.2,
                 "wet": (0.0, 0.4), "fog_visibility": (10.0, 45.0), "gain": 1.3},
    "dusk":     {"sun_elevation": (1.0, 8.0), "overcast": (0.0, 0.5), "hdri_tags": ("sunrise-sunset", "sunrise", "sunset"),
                 "exposure_ev": (-1.4, -0.4), "gain": 2.2, "ae_scale": 0.75},
}


def legibility(arr: np.ndarray, pts: np.ndarray, size: float = 0.0) -> float:
    """Contraste local médian aux pixels du vélo : |image - fond local flouté| (intensité 0-1).

    `pts` : points visibles du vélo en pixels de l'image finale. Mesure ce qu'un détecteur voit vraiment :
    un vélo noyé dans le brouillard, le flou ou un contre-jour donne une valeur proche du bruit.
    """
    if len(pts) == 0:
        return 0.0
    sigma = max(2.5, 0.06 * size)  # voisinage à l'échelle du vélo : tubes épais d'un grand vélo
    g = arr.mean(axis=2, keepdims=True) if arr.ndim == 3 else arr[..., None]
    from ..effects import _gauss
    d = np.abs(g - _gauss(g, sigma))[..., 0]
    h, w = d.shape
    ij = np.unique(np.stack([np.clip(pts[:, 1].astype(int), 0, h - 1), np.clip(pts[:, 0].astype(int), 0, w - 1)], 1), axis=0)
    return float(np.median(d[ij[:, 0], ij[:, 1]]))


def apply_weather(plan: ImagePlan, overrides: dict | None = None) -> dict:
    """Applique `scene3d.weather` au plan (paramètres de scène et du capteur), valeurs tracées dans le manifeste.

    Renvoie l'entrée météo utilisée (vide si pas de météo déclarée)."""
    p, cam = plan.params, plan.camera
    name = p.get("weather")
    spec = {**WEATHER.get(name, {}), **((overrides or {}).get(name, {}))} if name else {}
    if not spec:
        return {}
    r = np.random.default_rng(plan.seed + 3)

    def draw(key):
        lo, hi = spec[key]
        return float(r.uniform(lo, hi))

    for key in ("overcast", "sun_elevation", "exposure_ev", "wet"):
        if key in spec:
            p[key] = draw(key)
    for key in ("rain", "fog_visibility"):
        if key in spec:
            cam[key] = draw(key)
    if "fog_visibility" in spec:
        cam["fog_level"] = float(r.uniform(0.55, 0.8))
    g = float(spec.get("gain", 1.0))
    for key in ("noise", "read_noise", "row_noise"):
        if key in cam:
            cam[key] = float(cam[key]) * g
    if "ae_scale" in spec and "ae_target" in cam:
        cam["ae_target"] = float(cam["ae_target"]) * spec["ae_scale"]
    return spec


# Vitesse des objets pendant la pose : (probabilité d'être en mouvement, vitesse min, max en m/s)
DEFAULT_SPEEDS = {"person": (0.7, 0.8, 2.0), "bicycle": (0.75, 2.5, 7.0), "car": (0.6, 2.0, 14.0),
                  "scooter": (0.85, 2.0, 6.0)}


# Dimensions typiques (hauteur, longueur en m) pour estimer la taille apparente avant de placer un objet
APPROX_DIMS = {"moped": (1.15, 1.75), "person": (1.72, 0.5), "bicycle": (1.05, 1.75), "car": (1.5, 4.4), "motorcycle": (1.2, 2.1),
               "bus": (3.2, 12.0), "truck": (3.0, 8.0), "scooter": (1.1, 1.1)}


class Renderer3D:
    skip_if_empty = False  # positionné par le moteur : True quand une image sans objet sera de toute façon rejetée
    reject_illegible = False  # positionné par le moteur : True quand une autre prise de vue reste possible

    def __init__(self, cfg):
        self.cfg = cfg
        for c in cfg.classes:
            if c not in OBJECTS and not AssetLibrary3D(cfg.assets_dir, [c]).has(c):
                raise ValueError(f"Classe 3D inconnue : {c}. Classes procédurales : {list(OBJECTS)}, "
                                 f"ou ajoute des modèles dans {cfg.assets_dir}/3d/{c}/")
        distr = [c for c in cfg.scene3d_options.get("distractors", {}) if c not in cfg.classes]
        self.assets = AssetLibrary3D(cfg.assets_dir, list(cfg.classes) + distr)
        self.assets.use_lod = bool(cfg.render3d.get("use_lod", True))
        self.assets.vary_people = bool(cfg.render3d.get("vary_people", True))
        if self.assets.missing:
            print(f"  ! {len(self.assets.missing)} modèle(s) catalogué(s) sans fichier local, ignoré(s) : "
                  "lancer `dataset-forge-assets fetch` pour les récupérer")
        self.tmp = Path(tempfile.mkdtemp(prefix="forge3d_"))

    # ------------------------------------------------------------------
    def _setup_render(self, p):
        sc = bpy.context.scene
        r = self.cfg.render3d
        sc.render.engine = "CYCLES"
        sc.cycles.device = self._gpu_device(r.get("device", "cpu"))
        sc.cycles.samples = int(r.get("samples", 16))
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.use_denoising = bool(r.get("denoise", True))
        sc.cycles.max_bounces = int(r.get("max_bounces", 4))
        # Réglages adaptés à une image finale de 160x120 (rendue en 480x360 puis moyennée par blocs 3x3) :
        # les rebonds multiples, les caustiques et la précision de l'échantillonnage adaptatif ne se voient pas.
        sc.cycles.diffuse_bounces = int(r.get("diffuse_bounces", 2))
        sc.cycles.glossy_bounces = int(r.get("glossy_bounces", 2))
        sc.cycles.transmission_bounces = 2
        sc.cycles.volume_bounces = 0
        sc.cycles.transparent_max_bounces = 8  # écran de feuillage (ombres), cheveux
        sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
        sc.cycles.blur_glossy = 1.0  # filtre les reflets bruités : converge plus vite
        sc.cycles.adaptive_threshold = float(r.get("adaptive_threshold", 0.03))
        sc.cycles.adaptive_min_samples = 0
        if hasattr(sc, "cycles_curves"):
            sc.cycles_curves.shape = "RIBBONS"  # herbe : rubans plats, bien plus rapides que des tubes
        sc.render.use_simplify = True  # textures plafonnées : un pixel couvre plusieurs texels de toute façon
        sc.cycles.texture_limit_render = str(r.get("texture_limit", 1024))
        if r.get("threads"):  # rendu parallèle : chaque processus prend sa part des cœurs
            sc.render.threads_mode, sc.render.threads = "FIXED", int(r["threads"])
        sc.render.resolution_percentage = 100
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGB"
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.exposure = float(p.get("exposure_ev", 0.0))

    @staticmethod
    def _depth_grid(cam, gw: int = 48, gh: int = 36) -> np.ndarray:
        """Profondeur grossière (m) par lancer de rayons depuis la caméra : inf = ciel. Sert au brouillard."""
        sc = bpy.context.scene
        dg = bpy.context.evaluated_depsgraph_get()
        tr, br, bl_, tl = (cam.matrix_world @ v for v in cam.data.view_frame(scene=sc))
        o = cam.matrix_world.translation
        d = np.full((gh, gw), np.inf, np.float32)
        for j in range(gh):
            v = (j + 0.5) / gh
            left, right = tl.lerp(bl_, v), tr.lerp(br, v)
            for i in range(gw):
                ray = (left.lerp(right, (i + 0.5) / gw) - o).normalized()
                hit, loc, *_ = sc.ray_cast(dg, o, ray, distance=1e4)
                if hit:
                    d[j, i] = (loc - o).length
        return d

    _gpu_backend: str | None = None
    _gpu_checked = False

    def _gpu_device(self, want: str) -> str:
        """`render3d.device` : cpu | gpu | auto. Premier backend disponible : OptiX, CUDA, HIP, Metal, oneAPI.

        Les préférences sont réinitialisées avec la scène : le backend trouvé est réappliqué à chaque image.
        """
        want = str(want).lower()
        if want == "cpu":
            return "CPU"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        backends = [Renderer3D._gpu_backend] if Renderer3D._gpu_checked else ["OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"]
        for b in backends:
            if b is None:
                break
            try:
                prefs.compute_device_type = b
                prefs.get_devices()
            except (TypeError, ValueError, RuntimeError):
                continue
            devs = [d for d in prefs.devices if d.type == b]
            if devs:
                for d in prefs.devices:
                    d.use = d.type == b
                if not Renderer3D._gpu_checked:
                    print(f"  rendu GPU : {b} ({', '.join(d.name for d in devs)})")
                Renderer3D._gpu_backend, Renderer3D._gpu_checked = b, True
                return "GPU"
        if not Renderer3D._gpu_checked and want == "gpu":
            print("  ! render3d.device = gpu, mais aucun GPU compatible : rendu CPU")
        Renderer3D._gpu_backend, Renderer3D._gpu_checked = None, True
        return "CPU"

    def _place(self, op: ObjectPlan, cls: str, cam, zones, placed, rng, zone_w: dict | None = None,
               distractor: bool = False):
        """Position au sol : on vise la cellule planifiée, puis on contraint à une zone autorisée.

        `distractor` : objet de contexte non annoté (piéton, voiture, trottinette) : ni taille minimale
        ni bornes de taille, et pas de repli sur la chaussée si ses zones n'existent pas dans la scène.
        """
        allowed = zone_w or self.cfg.class_zones.get(cls, DEFAULT_ZONES.get(cls, {"road": 1, "sidewalk": 1}))
        avail = {z: w for z, w in allowed.items() if any(zz.name == z for zz in zones)}
        if not avail:
            if distractor:
                return None, None
            avail = {"road": 1.0}
        foot = OBJECTS[cls].footprint if cls in OBJECTS else 1.0
        gx, gy = self.cfg.position_grid
        max_d = self.cfg.render3d.get("max_distance", 70)
        # Taille admise (proportion de l'image) : plage de la classe, resserrée sur la tranche planifiée
        size_rng = None if distractor else self.cfg.render3d.get("object_size", {}).get(cls)
        bins = self.cfg.size_bins
        band = None
        if size_rng:
            mn, mx = size_rng
            sb = min(op.size_bin, len(bins) - 2)
            band = (max(mn, bins[sb]), min(mx, bins[sb + 1]))
            if band[0] >= band[1]:
                band = (mn, mx)
        for attempt in range(80):
            if band and attempt == 50:
                band = tuple(size_rng)  # la tranche est introuvable depuis cette caméra : toute la plage
            if attempt < 25:
                u = (op.cell[0] + rng.random()) / gx
                v = (op.cell[1] + rng.random()) / gy
            else:  # la cellule ne contient pas de sol exploitable : n'importe où
                u, v = rng.random(), rng.uniform(0.2, 1.0)
            g = pixel_to_ground(cam, u, v)
            if g is None or (g - cam.matrix_world.translation).length > max_d or abs(g.x) > 90:
                continue
            zname = bl.pick(rng, avail)
            cands = [z for z in zones if z.name == zname]
            z = min(cands, key=lambda z: min(abs(g.y - z.y0), abs(g.y - z.y1)))
            margin = min(foot * 0.5, (z.y1 - z.y0) / 2)
            y = float(np.clip(g.y, z.y0 + margin, z.y1 - margin)) if z.y1 - z.y0 > 2 * margin else (z.y0 + z.y1) / 2
            pos = Vector((g.x, y, z.z))
            # Le mobilier n'occupe que trottoirs et accotements : inutile de l'éviter sur la chaussée
            on_side = z.name in ("sidewalk", "verge", "curb")
            px, frac, inside, area = self._apparent_size(cls, pos, cam)
            if band and not inside:
                continue  # taille contrainte : l'objet doit tenir dans le cadre (troncature < 10 %)
            if distractor and (pos - cam.matrix_world.translation).length < self.cfg.render3d.get("distractor_min_distance", 3.0):
                continue  # un distracteur collé à l'objectif masquerait toute l'image
            if not distractor and px < self.cfg.render3d.get("min_object_px", 0):
                continue  # trop loin : illisible à cette résolution, et non annotable sans faux négatif
            if band and not band[0] <= frac <= band[1]:
                continue
            if not self._view_ok(cls, pos, cam, area):
                continue
            if all((pos - q).length > foot + f for q, f, *prop in placed if on_side or not prop):
                return pos, z
        if band:  # dernier recours : points tirés directement sur les zones admises, filtrés par taille et cadre
            cands = [zz for zz in zones if zz.name in avail]
            c0 = cam.matrix_world.translation
            for _ in range(300):
                z = cands[rng.integers(len(cands))]
                margin = min(foot * 0.5, (z.y1 - z.y0) / 2)
                pos = Vector((float(c0.x + rng.uniform(-25, 25)), float(rng.uniform(z.y0 + margin, z.y1 - margin)), z.z))
                px, frac, inside, area = self._apparent_size(cls, pos, cam)
                if not inside or px < self.cfg.render3d.get("min_object_px", 0) or not size_rng[0] <= frac <= size_rng[1]:
                    continue
                if not self._view_ok(cls, pos, cam, area):
                    continue
                on_side = z.name in ("sidewalk", "verge", "curb")
                if all((pos - q).length > foot + f for q, f, *prop in placed if on_side or not prop):
                    return pos, z
        return None, None

    def _follow(self, cls: str, last, cam, placed, rng):
        """Position derrière ou devant l'objet précédent, sur la même voie et dans le même sens (groupe)."""
        _, p0, zone, yaw = last
        size_rng = self.cfg.render3d.get("object_size", {}).get(cls)
        foot = OBJECTS[cls].footprint if cls in OBJECTS else 1.0
        d = Vector((math.cos(yaw), math.sin(yaw), 0.0))
        for _ in range(12):
            gap = float(rng.uniform(2.2, 4.5)) * (1 if rng.random() < 0.5 else -1)
            lateral = float(rng.uniform(-0.35, 0.35))  # côte à côte possible sur une piste large
            pos = p0 + d * gap + Vector((-d.y, d.x, 0.0)) * lateral
            if not zone.y0 + 0.3 <= pos.y <= zone.y1 - 0.3:
                continue
            px, frac, inside, area = self._apparent_size(cls, pos, cam)
            if size_rng and (not inside or not size_rng[0] <= frac <= size_rng[1]):
                continue
            if px < self.cfg.render3d.get("min_object_px", 0) or not self._view_ok(cls, pos, cam, area):
                continue
            if all((pos - q).length > foot + f for q, f, *prop in placed if not prop):
                return pos, zone, yaw
        return None, None, None

    def _size_driven_camera(self, plan: ImagePlan, p: dict):
        """Distance caméra -> voie déduite de la taille visée du premier objet (vue de profil).

        La taille apparente d'un objet vu de profil dépend surtout de sa distance à la caméra :
        on tire la taille cible dans la tranche planifiée (et au-dessus de la surface minimale), on en
        déduit la distance, puis la plongée qui vise la voie à cette distance depuis la hauteur tirée.
        """
        cfg = self.cfg
        if not cfg.scene3d_options.get("size_driven_camera") or not plan.objects:
            return
        op = plan.objects[0]
        cls = cfg.classes[op.class_id]
        size_rng = cfg.render3d.get("object_size", {}).get(cls)
        if not size_rng:
            return
        W, H = cfg.size
        h_obj, length = APPROX_DIMS.get(cls, (1.5, 1.5))
        bins = cfg.size_bins
        sb = min(op.size_bin, len(bins) - 2)
        lo, hi = max(size_rng[0], bins[sb]), min(size_rng[1], bins[sb + 1])
        # Surface ≈ t² · (h/L) · (W/H) pour un objet vu de profil dont la largeur domine
        area_min = cfg.render3d.get("min_box_area", {}).get(cls, 0.0)
        lo = max(lo, math.sqrt(area_min * length / (h_obj * W / H)) * 1.05)
        rng = np.random.default_rng(plan.seed + 7)
        t = float(rng.uniform(lo, max(lo, hi)))
        focal = float(p.get("focal_mm", 20.0))
        k = float(plan.camera.get("distortion", 0.0))
        dist = length * focal / (36.0 * t) * (1 + 0.6 * k)  # la distorsion grossit le centre de l'image
        height = float(p.get("camera_height", 2.0))
        dist = max(dist, height * 1.08)
        pitch = math.degrees(math.asin(height / dist))
        # Plafond : au-delà de la plongée max du mode (+5°), l'objet serait vu de dessus. On garde la plongée
        # plafonnée (objet plus petit que visé) ; si aucune taille admise n'est atteignable, l'image est retirée.
        setup = cfg.scene3d_options.get("camera_setups", {}).get(p.get("camera_setup"), {})
        cap = float(setup["pitch"][1]) + 5.0 if "pitch" in setup else 70.0
        p["camera_pitch"] = float(min(cap, pitch))
        p["target_size"] = round(t, 3)

    def _apparent_size(self, cls: str, pos, cam) -> tuple[float, float]:
        """Taille apparente estimée d'un objet posé en `pos` : (px, proportion de l'image, dans le cadre).

        px = plus grande dimension de la boîte ; proportion = max(largeur / W, hauteur / H) ;
        dans le cadre = la boîte déborde de moins de 10 % de sa taille.
        """
        h, length = APPROX_DIMS.get(cls, (1.5, 1.5))
        W, H = self.cfg.size
        sc = bpy.context.scene
        pts = [pos, pos + Vector((0, 0, h)), pos + Vector((length / 2, 0, h / 2)), pos - Vector((length / 2, 0, h / 2))]
        uv = [world_to_camera_view(sc, cam, q) for q in pts]
        if any(c.z <= 0 for c in uv):
            return 0.0, 0.0, False, 0.0
        dx, dy = max(c.x for c in uv) - min(c.x for c in uv), max(c.y for c in uv) - min(c.y for c in uv)
        m = 0.1 * max(dx, dy)
        inside = all(-m <= c.x <= 1 + m and -m <= c.y <= 1 + m for c in uv)
        return max(dx * W, dy * H), max(dx, dy), inside, dx * dy

    def _view_ok(self, cls: str, pos, cam, area: float) -> bool:
        """Contraintes de prise de vue au placement : vu de côté (objet orienté selon l'axe X de la voie)
        et surface estimée de la boîte (proportion de l'aire de l'image)."""
        r3 = self.cfg.render3d
        if area < r3.get("min_box_area", {}).get(cls, 0.0):
            return False
        side_max = r3.get("view_angle", {}).get(cls)
        elev_max = r3.get("max_elevation", {}).get(cls)
        if elev_max is not None and self._elevation(pos, cam) > elev_max:
            return False  # vu trop d'en haut : on ne voit plus le profil (roues écrasées en ellipses)
        # Marge : le lacet réel varie de quelques degrés autour de l'axe de la voie
        return side_max is None or self._side_deviation(0.0, pos, cam) <= 0.8 * side_max

    @staticmethod
    def _elevation(pos, cam, h: float = 0.5) -> float:
        """Angle (degrés) sous l'horizontale de la ligne de visée vers l'objet (centre à `h` m du sol)."""
        ray = cam.matrix_world.translation - pos
        return math.degrees(math.atan2(ray.z - h, math.hypot(ray.x, ray.y)))

    @staticmethod
    def _side_deviation(heading: float, pos, cam) -> float:
        """Écart (degrés) à une vue de profil parfaite : 0 = ligne de visée perpendiculaire à l'axe de l'objet."""
        ray = pos - cam.matrix_world.translation
        a = math.atan2(ray.y, ray.x) - heading
        return abs(90.0 - math.degrees(math.acos(min(1.0, abs(math.cos(a))))))

    @staticmethod
    def _animate(root, speed: float, shutter: float) -> int:
        """Déplacement pendant la pose (flou de mouvement Cycles) : images clés 0 et 2, pose = image 1 ± 0,5."""
        if speed <= 0:
            return 0
        yaw = root.rotation_euler[2]
        d = Vector((math.cos(yaw), math.sin(yaw), 0.0)) * speed * shutter
        pos = root.location.copy()
        prefs = bpy.context.preferences.edit
        old, prefs.keyframe_new_interpolation_type = prefs.keyframe_new_interpolation_type, "LINEAR"
        for frame, q in ((0, pos - d), (2, pos + d)):
            root.location = q
            root.keyframe_insert("location", frame=frame)
        prefs.keyframe_new_interpolation_type = old
        root.location = pos
        return 1

    def _annotate(self, parts: list, cam, depsgraph, W: int, H: int, root=None):
        """Boîte, visibilité, troncature ; avec `root` (vélo) : visibilité de chaque roue en plus.

        Roues = tiers avant et arrière du vélo, sous 75 % de sa hauteur (repère local de `root`,
        vélo orienté selon X). Un point hors cadre compte comme non visible.
        """
        sc = bpy.context.scene
        names = {o.name for o in parts}
        pts = []
        for o in parts:
            ev = o.evaluated_get(depsgraph)
            m = ev.to_mesh()
            mw = ev.matrix_world
            pts.extend(mw @ v.co for v in m.vertices)
            ev.to_mesh_clear()
        if not pts:
            return None
        rng = np.random.default_rng(len(pts))
        sel = pts if len(pts) <= 600 else [pts[i] for i in rng.choice(len(pts), 600, replace=False)]
        origin = cam.matrix_world.translation
        xs, ys, inframe, visible = [], [], 0, 0
        vx, vy = [], []  # points du vélo vus par la caméra (lisibilité dans l'image finale)
        wheel = None
        if root is not None:
            inv = root.matrix_world.inverted()
            loc_pts = [inv @ q for q in sel]
            lx = [q.x for q in loc_pts]
            lo_x, hi_x, top = min(lx), max(lx), max(q.z for q in loc_pts)
            span = hi_x - lo_x
            wheel = [0 if q.z > 0.75 * top else (1 if q.x < lo_x + 0.35 * span else (2 if q.x > hi_x - 0.35 * span else 0))
                     for q in loc_pts]
            wtot, wvis = [0, 0, 0], [0, 0, 0]
            for wi in wheel:
                wtot[wi] += 1
        for p in pts:
            c = world_to_camera_view(sc, cam, p)
            if c.z > 0:
                xs.append(c.x * W)
                ys.append((1 - c.y) * H)
        for i, p in enumerate(sel):
            c = world_to_camera_view(sc, cam, p)
            if c.z <= 0 or not (0 <= c.x <= 1 and 0 <= c.y <= 1):
                continue
            inframe += 1
            d = p - origin
            hit, loc, _, _, obj, _ = sc.ray_cast(depsgraph, origin, d.normalized(), distance=d.length + 0.05)
            if not hit or obj.name in names or (loc - origin).length >= d.length - 0.03:
                visible += 1
                vx.append(c.x * W)
                vy.append((1 - c.y) * H)
                if wheel is not None:
                    wvis[wheel[i]] += 1
        if not xs or inframe == 0:
            return None
        if self._distortion > 0:  # même distorsion que l'image (effects.distort_image)
            xs, ys = (list(v) for v in distort_points(np.array(xs), np.array(ys), (W, H), self._distortion))
            if vx:
                vx, vy = (list(v) for v in distort_points(np.array(vx), np.array(vy), (W, H), self._distortion))
        x0, x1 = max(0.0, min(xs)), min(float(W), max(xs))
        y0, y1 = max(0.0, min(ys)), min(float(H), max(ys))
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None
        wheels = min(wvis[1] / max(wtot[1], 1), wvis[2] / max(wtot[2], 1)) if wheel is not None else None
        self._last_visible_pts = np.array([vx, vy]).T if vx else np.zeros((0, 2))
        return (x0, y0, x1, y1), visible / inframe, 1 - inframe / len(sel), wheels

    # ------------------------------------------------------------------
    def render(self, plan: ImagePlan) -> Sample:
        cfg = self.cfg
        W, H = cfg.size
        p = plan.params
        rng = np.random.default_rng(plan.seed)
        t_start = time.perf_counter()
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self._distortion = float(plan.camera.get("distortion", 0.0))
        self._setup_render(p)
        used: list[str] = []
        lib = self.assets
        wx = apply_weather(plan, cfg.scene3d_options.get("weather_effects"))
        hdris = lib.hdris()
        if wx.get("hdri_tags") is not None:  # ciel cohérent avec la météo (tags Poly Haven)
            hdris = [e for e in hdris if any(t in e.tags for t in wx["hdri_tags"])]
        hdri_assets = [(e, lib.catalog.abspath(e)) for e in hdris]
        hid = setup_world(p, rng, None if wx.get("hdri_tags") is not None else cfg.render3d.get("hdri_dir"),
                          hdri_assets, wx.get("hdri_probability", cfg.render3d.get("hdri_probability", 0.7)))
        if hid:
            used.append(hid)
        tex_cache: dict = {}

        def tex(role):
            """Une texture du catalogue par rôle et par image (cohérence de la rue)."""
            if role not in tex_cache:
                cands = lib.textures(role)
                use = cands and rng.random() < cfg.render3d.get("texture_probability", 0.85)
                e = cands[rng.integers(len(cands))] if use else None
                tex_cache[role] = lib.texture_maps(e) if e else None
                if e:
                    used.append(e.id)
            return tex_cache[role]

        zones = build_street(p, rng, tex)
        lib.new_scene()
        prop_ratio = cfg.render3d.get("real_prop_ratio", 0.8)

        def real_prop(role, pos, toward):
            """Décor réel du catalogue (sinon None : repli procédural)."""
            if not lib.has_prop(role) or rng.random() >= prop_ratio:
                return None
            r = lib.place_prop(role, rng, pos, toward)
            if r is None:
                return None
            _, aid, radius = r
            if aid not in used:
                used.append(aid)
            return radius

        # Caméra placée AVANT le décor : on ne meuble que la portion de rue vue (+ marge pour les ombres)
        resolve_camera_setup(p, cfg.scene3d_options.get("camera_setups"))
        self._size_driven_camera(plan, p)
        cam = setup_camera(p, rng, zones, (W, H))
        from .dressing import view_window
        footprints = build_props(p, rng, zones, tex, real_prop, x_range=view_window(cam, zones, reach=80.0))
        dress_opts = cfg.scene3d_options.get("dressing")
        if dress_opts:  # habillage (herbe, buissons, façades, détails), dans la zone vue seulement
            from . import scene3d as _s3
            from .dressing import dress
            p["dressing"] = dress(p, rng, zones, cam, list(_s3.BUILDINGS), dress_opts)
        ground_opts = cfg.scene3d_options.get("ground")
        if ground_opts:  # sol : usure, feuilles et gravillons en 3D, ombres de feuillage
            from .ground import ground_detail
            p["ground"] = ground_detail(p, rng, zones, cam, ground_opts)
        clear_camera_surroundings(cam)
        # Suréchantillonnage : l'optique est simulée à haute résolution, puis l'image est
        # intégrée sur les pixels du capteur (effects.downsample) ; les boîtes restent en pixels cibles.
        ss = max(1, int(cfg.render3d.get("supersample", 1)))
        bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = W * ss, H * ss
        shutter = float(p.get("shutter_ms", 0.0)) / 1000.0
        gxp, gyp = cfg.position_grid
        speeds = cfg.scene3d_options.get("object_speed", DEFAULT_SPEEDS)
        moving = 0

        # labeled : (classe, racine, parties, ObjectPlan) ; placed : emprises au sol, mobilier compris
        placed, labeled = [(q, r, "prop") for q, r in footprints], []
        opts = cfg.scene3d_options
        ctx = {"rider_probability": opts.get("rider_probability", 0.6)}
        rr = float(cfg.render3d.get("real_rider_ratio", 0.0))
        if rr > 0:  # cyclistes réalistes (scans riggés posés par IK), sinon procéduraux
            def rider_fn(root, meta, _rr=rr):
                h = lib.rider(root, meta, rng, ratio=_rr)
                if h is not None:
                    used.append(lib.last_rider)
                return h
            ctx["rider_fn"] = rider_fn
        two_way = float(opts.get("two_way_probability", 0.0))  # pistes à double sens : vélos qui se croisent
        moving_ref = [0]

        def spawn(cls, pos, zone, yaw=None):
            """Construit, oriente et anime un objet ; renvoie (racine, parties des sous-objets annotés)."""
            ratio = cfg.render3d.get("real_person_ratio" if cls == "person" else "real_asset_ratio",
                                     cfg.render3d.get("real_asset_ratio", 0.85))
            real = self.assets.has(cls) and (cls not in OBJECTS or rng.random() < ratio)
            if real:
                built, aid = self.assets.build(cls, rng, ctx)
                if built.meta.get("rider_failed") and cls in OBJECTS:
                    # Vélo réel sans scan de cycliste valide : on le remplace par un vélo procédural
                    # (le cycliste procédural ne s'adapte bien qu'à la géométrie qu'il connaît)
                    for o in [built.root, *_descendants(built.root)]:
                        bpy.data.objects.remove(o, do_unlink=True)
                    built = OBJECTS[cls].build(rng, ctx)
                else:
                    used.append(aid)
            else:
                built = OBJECTS[cls].build(rng, ctx)
            root = built.root
            root.location = pos
            jitter = 3.0 if cfg.render3d.get("view_angle", {}).get(cls) is not None else 6.0  # vue de profil : écart réduit
            if yaw is not None:  # imposé (cyclistes en groupe : même sens que le précédent)
                yaw = yaw + math.radians(rng.normal(0, jitter))
            elif zone.direction and cls != "person":
                d = zone.direction * (-1 if rng.random() < two_way and zone.name == "bike_lane" else 1)
                yaw = (0.0 if d > 0 else math.pi) + math.radians(rng.normal(0, jitter))
            elif cls != "person" and zone.name in ("bike_lane", "road"):  # voie sans sens : suit l'axe
                yaw = (0.0 if rng.random() < 0.5 else math.pi) + math.radians(rng.normal(0, jitter))
            elif cls == "person" and zone.name == "bike_lane" and rng.random() < 0.6:  # piéton qui traverse
                yaw = (math.pi / 2 if rng.random() < 0.5 else -math.pi / 2) + math.radians(rng.normal(0, 15))
            else:
                yaw = float(rng.uniform(0, 2 * math.pi))
            root.rotation_euler[2] += yaw
            spd = speeds.get(cls)
            if shutter > 0 and spd and rng.random() < spd[0]:
                v = float(rng.uniform(spd[1], spd[2]))
                if cls in cfg.classes:
                    # Objet annoté : vitesse bornée pour que la traînée reste sous `max_object_motion_px`
                    # (px de l'image finale) ; un vélo filé au point d'être méconnaissable n'est pas annotable.
                    cap = float(cfg.render3d.get("max_object_motion_px", 1.5))
                    fpx = W / (2 * math.tan(cam.data.angle_x / 2))
                    dist = max((pos - cam.matrix_world.translation).length, 0.5)
                    v = min(v, cap * dist / (shutter * fpx))
                moving_ref[0] += self._animate(root, v, shutter)
            placed.append((pos, OBJECTS[cls].footprint if cls in OBJECTS else 1.0))
            return built

        group_p = float(opts.get("group_probability", 0.0))
        last = None  # (classe, position, zone, cap) du dernier objet annoté : cyclistes en file
        for op in plan.objects:
            cls = cfg.classes[op.class_id]
            pos = zone = yaw0 = None
            if last and last[0] == cls and rng.random() < group_p:
                pos, zone, yaw0 = self._follow(cls, last, cam, placed, rng)
            if pos is None:
                pos, zone = self._place(op, cls, cam, zones, placed, rng)
            if pos is None:
                continue
            built = spawn(cls, pos, zone, yaw0)
            last = (cls, pos, zone, built.root.rotation_euler[2])
            root = built.root
            extra_parts = set()
            for ecls, eroot in built.extra:
                eparts = bl.meshes_under(eroot)
                extra_parts.update(o.name for o in eparts)
                if ecls in cfg.classes:
                    labeled.append((ecls, eparts, ObjectPlan(cfg.classes.index(ecls), 0, op.cell, 1.0, op.cx, op.cy),
                                    eroot))
            parts = [o for o in bl.meshes_under(root) if o.name not in extra_parts]
            labeled.append((cls, parts, op, root))

        # Brouillard : visibilité au moins `fog_min_ratio` x la distance du vélo annoté le plus lointain
        # (contraste restant >= e^(-1/ratio)) ; le vélo reste lisible, l'arrière-plan peut se noyer.
        vis = float(plan.camera.get("fog_visibility", 0.0))
        if vis > 0 and labeled:
            dmax = max((r.location - cam.matrix_world.translation).length for _, _, _, r in labeled)
            need = float(cfg.render3d.get("fog_min_ratio", 3.0)) * dmax
            if vis < need:
                plan.camera["fog_visibility"] = round(need, 2)
                p["fog_raised_from"] = round(vis, 2)

        # Distracteurs : contexte NON annoté (piétons, voitures, trottinettes...), placés après les objets annotés
        n_distr = 0
        for dcls, spec in opts.get("distractors", {}).items():
            if dcls in cfg.classes or dcls not in OBJECTS and not self.assets.has(dcls):
                continue
            lo, hi = spec.get("count", [0, 1])
            for _ in range(int(rng.integers(lo, hi + 1))):
                cell = (int(rng.integers(gxp)), int(rng.integers(gyp)))
                dop = ObjectPlan(-1, 0, cell, 1.0, (cell[0] + rng.random()) / gxp, (cell[1] + rng.random()) / gyp)
                pos, zone = self._place(dop, dcls, cam, zones, placed, rng, zone_w=spec.get("zones"), distractor=True)
                if pos is not None:
                    spawn(dcls, pos, zone)
                    n_distr += 1
        p["distractors"] = n_distr
        moving = moving_ref[0]

        sc = bpy.context.scene
        sc.render.use_motion_blur = moving > 0
        sc.render.motion_blur_shutter = 1.0  # trajectoires clés à t ∓ pose : 1 image = temps de pose
        sc.frame_set(1)  # annotations à mi-pose
        p["moving_objects"] = moving
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        boxes, rendered, ignored = [], [], 0
        leg_pts = {}  # indice de boîte -> points visibles du vélo (pixels de l'image finale)
        gx, gy = cfg.position_grid
        min_vis, min_px = cfg.render3d.get("min_visibility", 0.15), cfg.render3d.get("min_box_px", 4)
        drop = cfg.render3d.get("drop_ignored", True)
        for cls, parts, op, oroot in labeled:
            side_max = cfg.render3d.get("view_angle", {}).get(cls)
            ann = self._annotate(parts, cam, depsgraph, W, H, root=oroot if side_max is not None else None)
            if ann is None:
                continue
            (x0, y0, x1, y1), vis, trunc, wheels = ann
            bw, bh = x1 - x0, y1 - y0
            frac = max(bw / W, bh / H)  # proportion de l'image (taille comptée)
            size_rng = cfg.render3d.get("object_size", {}).get(cls)
            ok = (vis >= min_vis and bw >= min_px and bh >= min_px
                  and (not size_rng or size_rng[0] <= frac <= size_rng[1] * 1.05)
                  and bw * bh / (W * H) >= cfg.render3d.get("min_box_area", {}).get(cls, 0.0))
            if ok and side_max is not None:  # vu de côté, les deux roues visibles
                heading = oroot.rotation_euler[2]
                elev_max = cfg.render3d.get("max_elevation", {}).get(cls)
                ok = (self._side_deviation(heading, oroot.location, cam) <= side_max
                      and (elev_max is None or self._elevation(oroot.location, cam) <= elev_max)
                      and wheels >= cfg.render3d.get("min_wheel_visibility", 0.5))
            bx = BBox(cfg.classes.index(cls), int(round(x0)), int(round(y0)), max(1, int(round(bw))),
                      max(1, int(round(bh))), visibility=round(vis, 3), truncation=round(trunc, 3), ignore=not ok)
            ignored += not ok
            if not ok and drop:
                # Objet trop petit, trop masqué ou trop tronqué pour être compté : retiré de l'image plutôt
                # que laissé visible sans annotation (faux négatif pour YOLO, qui ne connaît pas « ignore »).
                for o in [oroot, *bl.meshes_under(oroot)]:
                    o.hide_render = True
                continue
            boxes.append(bx)
            if ok:
                leg_pts[len(boxes) - 1] = self._last_visible_pts
                cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
                size = frac
                sb = int(np.clip(np.searchsorted(cfg.size_bins, size) - 1, 0, len(cfg.size_bins) - 2))
                rendered.append(ObjectPlan(bx.class_id, sb, (min(int(cx * gx), gx - 1), min(int(cy * gy), gy - 1)),
                                           round(size, 4), round(cx, 4), round(cy, 4)))

        # Image condamnée (aucun objet valide alors que le moteur va retirer une prise de vue) : pas de rendu
        if self.skip_if_empty and not boxes:
            plan.params["assets"] = sorted(set(used))
            return Sample(None, boxes, plan, rendered)
        if cfg.render3d.get("cull", True):  # supprime ce qui ne peut pas apparaître dans l'image
            from .cull import cull_invisible
            protect = {o.name for _, parts, _, root in labeled for o in [root, *parts]}
            p["culled"] = cull_invisible(cam, pixel_to_ground, protect)
        out = self.tmp / f"{plan.index:06d}.png"
        bpy.context.scene.render.filepath = str(out)
        t_scene = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        t_render = time.perf_counter()
        keep = cfg.render3d.get("keep_clean_dir")  # rendu avant dégradation (figures, débogage)
        if keep:
            Path(keep).mkdir(parents=True, exist_ok=True)
            Image.open(out).save(Path(keep) / out.name)
        arr = np.asarray(Image.open(out).convert("RGB"), dtype=np.float32) / 255.0
        depth = self._depth_grid(cam) if plan.camera.get("fog_visibility", 0) > 0 else None
        arr = apply_camera(arr, plan.camera, rng, mono=cfg.color_mode == "grayscale", size=(W, H), depth=depth)
        # Lisibilité : contraste du vélo avec son voisinage immédiat, mesuré sur ses propres pixels dans
        # l'image dégradée. Brouillard, contre-jour, flou de bougé : un vélo annoté mais invisible apprend au
        # modèle à voir des vélos là où il n'y a rien. Image rejetée (nouvelle prise de vue) sous le seuil.
        min_leg = cfg.render3d.get("min_legibility")
        legs = {i: legibility(arr, pts, size=max(boxes[i].w, boxes[i].h)) for i, pts in leg_pts.items()}
        p["legibility"] = [round(v, 4) for v in legs.values()]
        bad = [i for i, v in legs.items() if min_leg is not None and v < min_leg]
        if bad:
            if self.reject_illegible:
                p["rejected"] = "illegible"
                plan.params["assets"] = sorted(set(used))
                return Sample(None, boxes, plan, rendered)
            # Dernière prise de vue possible : on garde l'image ET la boîte (un vélo même peu visible
            # ne doit jamais apparaître sans annotation : le modèle serait pénalisé pour l'avoir trouvé).
            p["illegible_kept"] = len(bad)
        img = Image.fromarray((arr * 255).astype(np.uint8), "RGB")
        if cfg.color_mode == "grayscale":
            img = img.convert("L")
        plan.params["assets"] = sorted(set(used))
        p["timing_s"] = {"scene": round(t_scene - t_start, 2), "cycles": round(t_render - t_scene, 2),
                         "post": round(time.perf_counter() - t_render, 2)}
        return Sample(img, boxes, plan, rendered)
