"""Chargement de vrais modèles 3D (.glb / .gltf / .blend) depuis assets/3d/<classe>/.

Les modèles sont normalisés automatiquement : posés au sol, centrés, orientés
(plus grande dimension horizontale sur l'axe X) et mis à l'échelle réelle de la
classe. Un modèle trouvé pour une classe remplace le modèle procédural.
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from . import bl
from .objects3d import Built

# Dimension de référence (m) : (axe, min, max). axe = "x" longueur, "z" hauteur
REAL_SIZE = {
    "person": ("z", 1.5, 1.95),
    "bicycle": ("x", 1.6, 1.85),
    "car": ("x", 3.8, 5.0),
    "motorcycle": ("x", 1.9, 2.3),
    "bus": ("x", 10.0, 13.0),
    "truck": ("x", 6.0, 10.0),
    "scooter": ("x", 1.0, 1.2),
}
EXTS = (".glb", ".gltf", ".blend")


class AssetLibrary3D:
    def __init__(self, root: str | None, classes: list[str]):
        self.items: dict[str, list[Path]] = {}
        base = Path(root) / "3d" if root else None
        if base and base.is_dir():
            for c in classes:
                files = sorted(f for f in (base / c).glob("*") if f.suffix.lower() in EXTS)
                if files:
                    self.items[c] = files

    def has(self, cls: str) -> bool:
        return cls in self.items

    def build(self, cls: str, rng) -> Built:
        path = self.items[cls][rng.integers(len(self.items[cls]))]
        before = set(bpy.data.objects)
        if path.suffix.lower() == ".blend":
            with bpy.data.libraries.load(str(path)) as (src, dst):
                dst.objects = src.objects
            for o in dst.objects:
                if o is not None:
                    bpy.context.scene.collection.objects.link(o)
        else:
            bpy.ops.import_scene.gltf(filepath=str(path))
        new = [o for o in bpy.data.objects if o not in before]
        root = bl.empty(cls)
        for o in new:
            if o.parent is None:
                o.parent = root
        bpy.context.view_layer.update()
        meshes = [o for o in new if o.type == "MESH"]
        pts = np.array([tuple(o.matrix_world @ v.co) for o in meshes for v in o.data.vertices])
        lo, hi = pts.min(0), pts.max(0)
        ext = hi - lo
        if ext[1] > ext[0]:  # orienter la longueur selon X
            root.rotation_euler[2] = np.pi / 2
            ext[0], ext[1] = ext[1], ext[0]
        axis, a, b = REAL_SIZE.get(cls, ("z", 1.0, 1.0))
        cur = ext[0] if axis == "x" else ext[2]
        k = float(rng.uniform(a, b)) / max(cur, 1e-6)
        root.scale = (k, k, k)
        center = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]))
        for o in root.children:
            o.location -= center
        return Built(root)
