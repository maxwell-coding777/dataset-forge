"""Versions allégées (LOD) des modèles, pour un rendu basse résolution.

Un scan de 400 000 triangles avec des textures 4K n'apporte rien à une image de 160x120 (rendue en
480x360) : il ralentit l'import, la préparation de la scène et la construction du BVH de Cycles.
Pour chaque modèle validé : décimation jusqu'au budget de sa classe (squelette et poids conservés),
textures réduites à `max_texture` px, export en `model_lod.glb` à côté de l'original (intact).
Le chemin est noté dans le catalogue (`stats.lod`) ; le rendu l'utilise s'il existe.

    uv run dataset-forge-assets lod             # tous les modèles validés (une fois)
    uv run dataset-forge-assets lod --force     # recalculer
"""
from __future__ import annotations

from pathlib import Path

from .catalog import Catalog

# Budget de triangles par classe (le scan reste reconnaissable bien en dessous à 160x120)
BUDGET = {"person": 30_000, "bicycle": 40_000, "car": 40_000, "moped": 25_000, "motorcycle": 30_000,
          "prop": 25_000}
PROP_BUDGET = {"tree": 60_000}


def make_lod(path: Path, out: Path, budget: int, max_texture: int = 512) -> tuple[int, int]:
    import bpy

    from .validate import import_model
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objs = import_model(path)
    meshes = [o for o in objs if o.type == "MESH"]
    before = sum(len(o.data.polygons) for o in meshes)
    tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes)
    if tris > budget:
        ratio = budget / tris
        for o in meshes:
            if len(o.data.polygons) < 200:
                continue
            bpy.context.view_layer.objects.active = o
            m = o.modifiers.new("lod", "DECIMATE")
            m.decimate_type, m.ratio = "COLLAPSE", max(0.01, ratio)
            m.use_collapse_triangulate = True
            # Les modificateurs d'armature doivent rester APRÈS la décimation : on la place en tête et on l'applique
            o.modifiers.move(o.modifiers.find("lod"), 0)
            with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
                bpy.ops.object.modifier_apply(modifier="lod")
    _join_parts(bpy)
    for img in bpy.data.images:
        if img.size[0] > max_texture or img.size[1] > max_texture:
            k = max_texture / max(img.size)
            img.scale(max(1, int(img.size[0] * k)), max(1, int(img.size[1] * k)))
            img.pack()
    after = sum(len(o.data.polygons) for o in bpy.context.scene.objects if o.type == "MESH")
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", export_animations=False,
                              export_apply=False, export_skins=True, export_image_format="JPEG",
                              export_jpeg_quality=85, export_cameras=False, export_lights=False)
    return before, after


def _join_parts(bpy):
    """Fusionne les pièces d'un modèle : un maillage par squelette (ou un seul sans squelette).
    Certains modèles comptent des centaines de petites pièces ; leur import coûte bien plus que leur géométrie."""
    groups: dict = {}
    for o in bpy.context.scene.objects:
        if o.type != "MESH" or not len(o.data.polygons):
            continue
        arm = next((m.object for m in o.modifiers if m.type == "ARMATURE" and m.object), None)
        groups.setdefault(arm.name if arm else "", []).append(o)
    for objs in groups.values():
        if len(objs) < 2:
            continue
        with bpy.context.temp_override(active_object=objs[0], object=objs[0], selected_objects=objs,
                                       selected_editable_objects=objs):
            bpy.ops.object.join()


def build_all(cat: Catalog, force: bool = False, log=print):
    done = 0
    for e in sorted(cat.entries.values(), key=lambda e: e.id):
        rider_scan = e.cls == "person" and (e.status == "ok" or "emprise" in e.reason or "triangles" in e.reason)
        if e.kind != "model" or not (e.status == "ok" or rider_scan):
            continue
        src = cat.abspath(e)
        if not src.exists():
            continue
        out = src.with_name("model_lod.glb")
        if out.exists() and not force and e.stats.get("lod"):
            continue
        budget = PROP_BUDGET.get(e.role, BUDGET["prop"]) if e.cls == "prop" else BUDGET.get(e.cls, 30_000)
        try:
            before, after = make_lod(src, out, budget)
        except Exception as ex:  # modèle problématique : on garde l'original
            log(f"  ! {e.id} : {type(ex).__name__}: {ex}"[:160])
            continue
        e.stats["lod"] = str(out.relative_to(cat.root))
        log(f"  {e.id} [{e.cls}{':' + e.role if e.role else ''}] {before} -> {after} polygones")
        done += 1
        if done % 10 == 0:
            cat.save()
    cat.save()
    return done
