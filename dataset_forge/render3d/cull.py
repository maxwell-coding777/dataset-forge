"""Suppression de ce qui ne peut pas apparaître dans l'image, juste avant le rendu Cycles.

Cycles construit sa structure d'accélération (BVH) avec TOUTE la géométrie de la scène : un arbre
scanné hors champ coûte autant qu'un arbre visible. On garde un objet s'il peut contribuer à l'image :
- sa boîte englobante tombe dans le champ de la caméra (avec une marge), ou
- il est assez proche de la portion de sol vue pour y projeter une ombre (`shadow_reach`).
Les sols, le plan lointain et les objets annotés ne sont jamais supprimés.
Appelé APRÈS le calcul des annotations : les boîtes et la visibilité n'en dépendent pas.
"""
from __future__ import annotations

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

KEEP = {"road", "bike_lane", "curb", "sidewalk", "verge", "plane", "grass_emitter", "canopy_shadow"}


def _roots():
    for o in bpy.context.scene.objects:
        if o.parent is None:
            yield o


def _hierarchy(o):
    out, stack = [], [o]
    while stack:
        q = stack.pop()
        out.append(q)
        stack.extend(q.children)
    return out


def visible_ground(cam, pixel_to_ground, n: int = 9) -> np.ndarray:
    """Points du sol vus (grille de rayons à travers l'image) ; sert à juger la portée des ombres."""
    pts = []
    for u in np.linspace(0, 1, n):
        for v in np.linspace(0, 1, n):
            g = pixel_to_ground(cam, float(u), float(v))
            if g is not None and (g - cam.matrix_world.translation).length < 150:
                pts.append((g.x, g.y))
    return np.array(pts) if pts else np.zeros((0, 2))


def cull_invisible(cam, pixel_to_ground, protect: set, margin: float = 0.25, shadow_reach: float = 14.0) -> int:
    sc = bpy.context.scene
    ground = visible_ground(cam, pixel_to_ground)
    removed = 0
    for root in list(_roots()):
        if root.type == "CAMERA" or root.name.split(".")[0] in KEEP or root.name in protect:
            continue
        objs = _hierarchy(root)
        if any(o.name in protect for o in objs):
            continue
        corners = [o.matrix_world @ Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box]
        if not corners:
            continue
        uv = [world_to_camera_view(sc, cam, c) for c in corners]
        front = [c for c in uv if c.z > 0]
        in_view = bool(front) and not (max(c.x for c in front) < -margin or min(c.x for c in front) > 1 + margin
                                       or max(c.y for c in front) < -margin or min(c.y for c in front) > 1 + margin)
        if in_view:
            continue
        if len(ground):
            a = np.array([(c.x, c.y) for c in corners])
            lo, hi = a.min(0), a.max(0)
            dx = np.maximum(0, np.maximum(lo[0] - ground[:, 0], ground[:, 0] - hi[0]))
            dy = np.maximum(0, np.maximum(lo[1] - ground[:, 1], ground[:, 1] - hi[1]))
            if float(np.min(np.hypot(dx, dy))) < shadow_reach:
                continue  # hors champ mais assez proche pour projeter une ombre dans l'image
        for o in reversed(objs):
            bpy.data.objects.remove(o, do_unlink=True)
        removed += 1
    # Données orphelines (maillages, matériaux, images d'assets supprimés) : allège aussi la synchro Cycles
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for d in list(coll):
            if d.users == 0:
                coll.remove(d)
    return removed
