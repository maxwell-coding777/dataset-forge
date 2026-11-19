"""Utilisation des assets du catalogue dans le rendu 3D.

- Modèles : import, normalisation (centre, sol, orientation, échelle réelle),
  recoloration de la carrosserie pour multiplier la diversité.
- HDRI : éclairage et arrière-plan photographiques.
- Textures PBR : sols et murs selon leur rôle (road, sidewalk, wall...).
Le procédural sert de repli quand le catalogue ne couvre pas un besoin.
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..assets.catalog import AssetEntry, Catalog
from ..assets.validate import import_model
from . import bl
from .objects3d import CAR_PAINT, Built

# Dimension de référence (m) : (axe, min, max) — "x" longueur, "z" hauteur
REAL_SIZE = {
    "person": ("z", 1.5, 1.95),
    "bicycle": ("x", 1.6, 1.85),
    "car": ("x", 3.8, 5.0),
    "motorcycle": ("x", 1.9, 2.3),
    "bus": ("x", 10.0, 13.0),
    "truck": ("x", 6.0, 10.0),
    "scooter": ("x", 1.0, 1.2),
}
EXTS = (".glb", ".gltf", ".blend", ".fbx", ".obj")


class AssetLibrary3D:
    def __init__(self, root: str | None, classes: list[str]):
        self.catalog = Catalog(root) if root and Path(root).is_dir() else None
        self.models: dict[str, list[AssetEntry]] = {}
        self.missing: set[str] = set()
        if self.catalog:
            for c in classes:
                found = self._present(self.catalog.query("model", cls=c))
                # Fichiers déposés à la main dans assets/3d/<classe>/ (sans passer par le catalogue)
                manual = Path(root) / "3d" / c
                if manual.is_dir():
                    for f in sorted(manual.glob("*")):
                        if f.suffix.lower() in EXTS:
                            found.append(AssetEntry(f"local_{f.stem}", "model", str(f.relative_to(root)),
                                                    "local", "local", cls=c, status="ok"))
                if found:
                    self.models[c] = found

    def _present(self, entries: list[AssetEntry]) -> list[AssetEntry]:
        """Écarte les assets catalogués dont le fichier est absent (clone neuf : seul catalog.json est versionné)."""
        out = []
        for e in entries:
            if self.catalog.abspath(e).exists():
                out.append(e)
            elif e.id not in self.missing:
                self.missing.add(e.id)
        return out

    def has(self, cls: str) -> bool:
        return bool(self.models.get(cls))

    # ------------------------------------------------------------------
    def build(self, cls: str, rng) -> tuple[Built, str]:
        e = self.models[cls][rng.integers(len(self.models[cls]))]
        objs = import_model(self.catalog.abspath(e))
        root = bl.empty(cls)
        for o in objs:
            if o.parent is None:
                o.parent = root
        bpy.context.view_layer.update()
        st = e.stats
        if "lo" in st:
            lo, hi, rot90 = Vector(st["lo"]), Vector(st["hi"]), st.get("rot90", False)
        else:  # asset local non validé : on mesure maintenant
            from ..assets.validate import mesh_stats
            ms = mesh_stats(objs)
            lo, hi = Vector(ms["lo"]), Vector(ms["hi"])
            rot90 = (hi - lo).y > (hi - lo).x
        c = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
        for o in root.children:
            o.matrix_world = Matrix.Translation(-c) @ o.matrix_world
        ext = hi - lo
        length, height = max(ext.x, ext.y), ext.z
        axis, a, b = REAL_SIZE.get(cls, ("z", 1.0, 1.0))
        k = float(rng.uniform(a, b)) / max(length if axis == "x" else height, 1e-6)
        # Racine intermédiaire : orientation + échelle, puis la racine "classe" reçoit position/lacet
        inner = bl.empty(f"{cls}_norm")
        for o in list(root.children):
            o.parent = inner
            o.matrix_parent_inverse = Matrix.Identity(4)
        inner.parent = root
        inner.scale = (k, k, k)
        inner.rotation_euler[2] = (math.pi / 2 if rot90 else 0.0) + (math.pi if rng.random() < 0.5 else 0.0)
        self._recolor(objs, st.get("paint_materials", []), cls, rng)
        return Built(root), e.id

    @staticmethod
    def _recolor(objs, names: list[str], cls: str, rng):
        """Change la couleur de carrosserie (copie du matériau, l'original reste intact)."""
        if cls != "car" or not names or rng.random() < 0.15:
            return
        col = bl.pick(rng, CAR_PAINT)
        col = tuple(float(np.clip(x * rng.uniform(0.92, 1.08), 0, 1)) for x in col)
        done = {}
        for o in objs:
            for s in getattr(o, "material_slots", []):
                m = s.material
                if m is None or m.name not in names:
                    continue
                if m.name not in done:
                    nm = m.copy()
                    b = next((n for n in nm.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                    if b is not None and not b.inputs["Base Color"].is_linked:
                        b.inputs["Base Color"].default_value = (*col, 1.0)
                    done[m.name] = nm
                s.material = done[m.name]

    # ------------------------------------------------------------------
    def hdris(self, include_night: bool = False) -> list[AssetEntry]:
        if not self.catalog:
            return []
        return self._present(self.catalog.query("hdri", exclude_tags=() if include_night else ("night", "indoor")))

    def textures(self, role: str) -> list[AssetEntry]:
        return self._present(self.catalog.query("texture", role=role)) if self.catalog else []

    def texture_maps(self, e: AssetEntry) -> dict:
        d = self.catalog.abspath(e)
        maps = {}
        for key in ("albedo", "normal", "roughness"):
            f = next(iter(sorted(d.glob(f"{key}.*"))), None)
            if f is not None:
                maps[key] = str(f)
        maps["size_m"] = float(e.stats.get("size_m", 2.0))
        return maps
