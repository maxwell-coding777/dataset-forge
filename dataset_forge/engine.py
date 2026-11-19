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

    def generate(self):
        retries = self.cfg.dedup.get("max_retries", 0)
        for i in range(self.cfg.num_images):
            for attempt in range(retries + 1):
                plan = self.planner.plan(i)
                sample = self.renderer.render(plan)
                if self.dedup is None or self.dedup.accept(sample.image) or attempt == retries:
                    break
            # Les quotas ne comptent que les objets réellement rendus
            plan.objects = sample.rendered
            self.planner.commit(plan)
            yield sample
