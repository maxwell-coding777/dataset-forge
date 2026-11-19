"""Moteur principal : compose les scènes et produit images + annotations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from .backgrounds import random_background
from .config import ForgeConfig
from .effects import apply_camera_effects
from .objects import AssetLibrary, make_object


@dataclass
class BBox:
    class_id: int
    x: int  # coin haut-gauche, en pixels
    y: int
    w: int
    h: int


@dataclass
class Sample:
    image: Image.Image
    boxes: list[BBox]


class DatasetEngine:
    def __init__(self, config: ForgeConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.assets = AssetLibrary(config.assets_dir, config.classes)

    def _paste_shadow(self, canvas: Image.Image, obj: Image.Image, x: int, y: int):
        alpha = obj.getchannel("A")
        shadow = Image.new("RGBA", obj.size, (0, 0, 0, 0))
        shadow.putalpha(alpha.point(lambda v: int(v * self.rng.uniform(0.3, 0.55))))
        shadow = shadow.filter(ImageFilter.GaussianBlur(max(1, obj.width // 12)))
        dx = int(obj.width * self.rng.uniform(-0.15, 0.15))
        dy = int(obj.height * self.rng.uniform(0.03, 0.12))
        canvas.alpha_composite(shadow, (x + dx, y + dy))

    def generate_one(self) -> Sample:
        w, h = self.cfg.size
        rng = self.rng
        bg = random_background(rng, w, h)
        canvas = Image.fromarray((bg * 255).astype(np.uint8), "RGB").convert("RGBA")

        boxes: list[BBox] = []
        n = int(rng.integers(self.cfg.objects_per_image[0], self.cfg.objects_per_image[1] + 1))
        for _ in range(n):
            cid = int(rng.integers(len(self.cfg.classes)))
            size = int(h * rng.uniform(*self.cfg.object_scale))
            obj = make_object(self.cfg.classes[cid], size, rng, self.assets)
            # Position : l'objet peut dépasser légèrement du bord (cas réaliste)
            x = int(rng.integers(-obj.width // 4, w - obj.width * 3 // 4 + 1))
            y = int(rng.integers(-obj.height // 4, h - obj.height * 3 // 4 + 1))
            if rng.random() < self.cfg.effects.get("shadow", 0):
                self._paste_shadow(canvas, obj, x, y)
            canvas.alpha_composite(obj, (max(x, 0), max(y, 0)),
                                   source=(max(-x, 0), max(-y, 0)))
            # Boîte englobante réelle (pixels visibles), découpée aux bords de l'image
            bb = obj.getchannel("A").point(lambda v: 255 if v > 64 else 0).getbbox()
            if not bb:
                continue
            x0, y0 = max(x + bb[0], 0), max(y + bb[1], 0)
            x1, y1 = min(x + bb[2], w), min(y + bb[3], h)
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                boxes.append(BBox(cid, x0, y0, x1 - x0, y1 - y0))

        arr = np.asarray(canvas.convert("RGB"), dtype=np.float32) / 255.0
        arr = apply_camera_effects(arr, rng, self.cfg.effects)
        img = Image.fromarray((arr * 255).astype(np.uint8), "RGB")
        return Sample(img, boxes)

    def generate(self):
        for _ in range(self.cfg.num_images):
            yield self.generate_one()
