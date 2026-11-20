"""Rendu : transforme un ImagePlan en image + boîtes englobantes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from .backgrounds import render_background
from .config import ForgeConfig
from .dedup import DuplicateFilter
from .effects import apply_camera
from .objects import AssetLibrary, make_object
from .sampling import DatasetPlanner, ImagePlan


@dataclass
class BBox:
    class_id: int
    x: int  # coin haut-gauche, en pixels
    y: int
    w: int
    h: int
    visibility: float | None = None  # part visible (non masquée), moteur 3D
    truncation: float | None = None  # part hors du cadre
    ignore: bool = False  # objet présent mais trop petit/masqué : à ignorer à l'évaluation


@dataclass
class Sample:
    image: Image.Image
    boxes: list[BBox]
    plan: ImagePlan
    rendered: list  # ObjectPlan effectivement rendus (pour les quotas)


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


class Renderer:
    def __init__(self, cfg: ForgeConfig):
        self.cfg = cfg
        self.assets = AssetLibrary(cfg.assets_dir, cfg.classes)

    def _shadow(self, canvas, obj, x, y, rng):
        shadow = Image.new("RGBA", obj.size, (0, 0, 0, 0))
        k = rng.uniform(0.3, 0.55)
        shadow.putalpha(obj.getchannel("A").point(lambda v: int(v * k)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(max(1, obj.width // 12)))
        dx = int(obj.width * rng.uniform(-0.15, 0.15))
        dy = int(obj.height * rng.uniform(0.03, 0.12))
        canvas.alpha_composite(shadow, (max(x + dx, 0), max(y + dy, 0)),
                               source=(max(-(x + dx), 0), max(-(y + dy), 0)))

    def render(self, plan: ImagePlan) -> Sample:
        cfg, (w, h) = self.cfg, self.cfg.size
        rng = np.random.default_rng(plan.seed)
        bg = render_background(plan.scene, rng, w, h)
        canvas = Image.fromarray((bg * 255).astype(np.uint8), "RGB").convert("RGBA")
        cast_shadows = bool(plan.camera.get("shadow", False))

        boxes: list[BBox] = []
        rendered = []
        placed: list[tuple] = []
        # Les grands objets d'abord : ils passent en arrière-plan
        for op in sorted(plan.objects, key=lambda o: -o.scale):
            obj = make_object(cfg.classes[op.class_id], max(4, int(h * op.scale)), rng, self.assets)
            bb = obj.getchannel("A").point(lambda v: 255 if v > 64 else 0).getbbox()
            if not bb:
                continue
            x = int(op.cx * w - obj.width / 2)
            y = int(op.cy * h - obj.height / 2)
            box = (max(x + bb[0], 0), max(y + bb[1], 0), min(x + bb[2], w), min(y + bb[3], h))
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            if any(_iou(box, p) > cfg.max_iou for p in placed):
                continue  # chevauchement trop fort : on ignore l'objet plutôt que de créer une occlusion non maîtrisée
            if cast_shadows:
                self._shadow(canvas, obj, x, y, rng)
            canvas.alpha_composite(obj, (max(x, 0), max(y, 0)), source=(max(-x, 0), max(-y, 0)))
            placed.append(box)
            boxes.append(BBox(op.class_id, box[0], box[1], box[2] - box[0], box[3] - box[1]))
            rendered.append(op)

        arr = np.asarray(canvas.convert("RGB"), dtype=np.float32) / 255.0
        arr = apply_camera(arr, plan.camera, rng, mono=cfg.color_mode == "grayscale")
        img = Image.fromarray((arr * 255).astype(np.uint8), "RGB")
        if cfg.color_mode == "grayscale":
            img = img.convert("L")  # luminance ITU-R 601, 1 canal
        return Sample(img, boxes, plan, rendered)


class DatasetEngine:
    """Planification + rendu + filtre anti-doublons."""

    def __init__(self, config: ForgeConfig):
        self.cfg = config.validate()
        if config.engine == "3d":
            from .render3d.renderer import Renderer3D  # nécessite : uv sync --extra 3d
            from .sampling import Planner3D
            self.planner, self.renderer = Planner3D(config), Renderer3D(config)
        else:
            self.planner, self.renderer = DatasetPlanner(config), Renderer(config)
        d = config.dedup
        self.dedup = DuplicateFilter(d["min_distance"]) if d.get("enabled", True) else None

    def _redraw_camera(self, plan, attempt: int):
        """Nouvelle prise de vue pour la même image : positions tirées à nouveau dans les plages du mode,
        puis, après deux échecs, un autre mode de caméra (ex. vue basse si la plongée ne permet aucun objet)."""
        rng = np.random.default_rng(plan.seed + 1000 * attempt)
        for k in ("camera_height_u", "camera_pitch_u", "camera_yaw_u", "focal_u"):
            if k in plan.params:
                plan.params[k] = float(rng.random())
        spec = self.cfg.scene3d.get("camera_setup")
        if attempt >= 2 and spec and spec.get("type") == "categorical":
            names = list(spec["values"])
            plan.params["camera_setup"] = names[int(rng.integers(len(names)))]
        plan.params["camera_retries"] = attempt

    def generate(self):
        retries = self.cfg.dedup.get("max_retries", 0)
        # 3D : une image sans objet annoté n'est gardée que dans une part voulue des cas (empty_image_ratio) ;
        # sinon on retire une prise de vue (la caméra tirée ne permettait aucun objet valide).
        r3 = self.cfg.render3d if self.cfg.engine == "3d" else {}
        empty_ratio = r3.get("empty_image_ratio")
        empty_tries = int(r3.get("empty_retries", 4)) if empty_ratio is not None else 0
        erng = np.random.default_rng(self.cfg.seed + 101)
        for i in range(self.cfg.num_images):
            allow_empty = empty_ratio is None or erng.random() < empty_ratio
            for e in range(empty_tries + 1):
                # Si une image vide sera rejetée, le rendu 3D s'arrête avant Cycles (gain de temps)
                if hasattr(self.renderer, "skip_if_empty"):
                    self.renderer.skip_if_empty = not allow_empty and e < empty_tries
                if hasattr(self.renderer, "reject_illegible"):
                    self.renderer.reject_illegible = e < empty_tries
                for attempt in range(retries + 1):
                    plan = self.planner.plan(i)
                    if e > 0:
                        self._redraw_camera(plan, e)
                    sample = self.renderer.render(plan)
                    if sample.image is None:  # abandonnée (vide ou vélo illisible) : prise de vue suivante
                        break
                    if self.dedup is None or self.dedup.accept(sample.image) or attempt == retries:
                        break
                if sample.image is not None and (allow_empty or sample.boxes or e == empty_tries):
                    break
            # Les quotas ne comptent que les objets réellement rendus
            plan.objects = sample.rendered
            self.planner.commit(plan)
            yield sample
