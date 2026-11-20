"""Contrôle qualité des assets importés (nécessite Blender : uv sync --extra 3d).

Pour chaque modèle :
- import, comptage des triangles, boîte englobante
- orientation : la plus grande dimension horizontale est ramenée sur X
- proportions plausibles pour la classe (rejette les mauvaises catégories,
  jouets, maquettes, scènes entières...)
- détection des matériaux de carrosserie, recolorables pour plus de diversité
- vignette de revue (vue 3/4 haute), comme dans le dataset
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .catalog import PERMISSIVE, Catalog

# Proportions plausibles : (L/W, L/H) pour les véhicules ; H / max(L, W) pour les personnes
RATIOS = {
    "car": {"lw": (1.6, 3.6), "lh": (1.7, 4.8)},
    "bicycle": {"lw": (2.2, 12.0), "lh": (1.1, 2.8)},
    "motorcycle": {"lw": (1.8, 8.0), "lh": (1.2, 2.8)},
    "bus": {"lw": (3.0, 7.0), "lh": (2.5, 6.0)},
    "truck": {"lw": (2.0, 5.0), "lh": (1.5, 4.5)},
    "person": {"h_over": (1.6, 8.0)},
}
PAINT_HINTS = ("paint", "body", "carpaint", "car_paint", "exterior", "chassis", "shell", "metal_body", "coque")
MAX_TRIS, MIN_TRIS = 1_500_000, 150
# Décor (cls "prop") : un arbre scanné est lourd, mais il est instancié (maillage partagé) dans la scène
PROP_MAX_TRIS = {"tree": 2_500_000}
PROP_MIN_TRIS = 12  # un potelet ou un panneau peut être très simple
REQUIRE_TEXTURE = {"person"}  # une personne sans texture = mannequin blanc : irréaliste


def import_model(path: Path):
    """Importe un modèle dans la scène courante ; renvoie les objets créés."""
    import bpy
    before = set(bpy.data.objects)
    from .gltf_fix import is_draco, undraco
    if is_draco(path):  # bpy (PyPI) n'a pas Draco : on décompresse une fois, à côté du fichier
        fixed = path.with_name(path.stem + ".nodraco.glb")
        if not fixed.exists():
            undraco(path, fixed)
        path = fixed
    ext = path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    elif ext == ".blend":
        with bpy.data.libraries.load(str(path)) as (src, dst):
            dst.objects = src.objects
        for o in dst.objects:
            if o is not None:
                bpy.context.scene.collection.objects.link(o)
    else:
        raise ValueError(f"Format non géré : {ext}")
    new = [o for o in bpy.data.objects if o not in before]
    # On retire caméras et lumières embarquées dans le fichier, puis socles et décors
    for o in [o for o in new if o.type in ("CAMERA", "LIGHT")]:
        bpy.data.objects.remove(o, do_unlink=True)
    new = [o for o in bpy.data.objects if o not in before]
    if path.name != "model_lod.glb":  # version allégée : socles et décors déjà retirés à sa création
        strip_backdrops(new)
    return [o for o in bpy.data.objects if o not in before]


def _bbox(o):
    from mathutils import Vector
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    lo = np.array([min(p[i] for p in pts) for i in range(3)])
    hi = np.array([max(p[i] for p in pts) for i in range(3)])
    return lo, hi


def strip_backdrops(objs) -> list[str]:
    """Supprime socles, sols de présentation et décors englobants (studio, dôme, palmiers...).

    - décor englobant : un maillage bien plus grand que tout le reste
    - socle / sol : un maillage plat, tout en bas, au moins aussi large que l'objet
    """
    import bpy
    bpy.context.view_layer.update()
    meshes = [o for o in objs if o.type == "MESH"]
    if len(meshes) < 2:
        return []
    boxes = {o.name: _bbox(o) for o in meshes}
    sizes = {n: float(np.max(hi - lo)) for n, (lo, hi) in boxes.items()}
    removed = []
    med = float(np.median(list(sizes.values())))
    polys = {o.name: len(o.data.polygons) for o in meshes}
    total = max(sum(polys.values()), 1)
    for o in meshes:
        # Le maillage qui porte l'essentiel de la géométrie est l'objet lui-même, pas un décor
        # (ex. scan de personne accompagné d'une petite icosphère parasite).
        if polys[o.name] > 0.5 * total:
            continue
        lo, hi = boxes[o.name]
        others = [boxes[n] for n in boxes if n != o.name and n not in removed]
        if not others:
            break
        olo = np.min([b[0] for b in others], axis=0)
        ohi = np.max([b[1] for b in others], axis=0)
        oext = ohi - olo
        ext = hi - lo
        enclosing = np.all(ext > 2.5 * oext) or sizes[o.name] > 12 * med and np.all(ext[:2] > 1.8 * oext[:2])
        flat_base = (ext[2] < 0.06 * max(ext[0], ext[1]) and hi[2] <= olo[2] + 0.08 * oext[2]
                     and ext[0] >= 0.9 * oext[0] and ext[1] >= 0.9 * oext[1])
        if enclosing or flat_base:
            removed.append(o.name)
    for n in removed:
        bpy.data.objects.remove(bpy.data.objects[n], do_unlink=True)
    return removed


def is_textured(objs) -> bool:
    for o in objs:
        for s in getattr(o, "material_slots", []):
            m = s.material
            if m and m.node_tree and any(n.type == "TEX_IMAGE" and n.image for n in m.node_tree.nodes):
                return True
    return False


def mesh_stats(objs) -> dict:
    import bpy
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    pts, tris = [], 0
    for o in objs:
        if o.type != "MESH":
            continue
        ev = o.evaluated_get(dg)
        m = ev.to_mesh()
        m.calc_loop_triangles()
        tris += len(m.loop_triangles)
        mw = ev.matrix_world
        vs = np.array([tuple(mw @ v.co) for v in m.vertices]) if len(m.vertices) else np.zeros((0, 3))
        if len(vs) > 5000:
            vs = vs[np.random.default_rng(0).choice(len(vs), 5000, replace=False)]
        pts.append(vs)
        ev.to_mesh_clear()
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    if not len(pts):
        return {"tris": 0}
    lo, hi = np.percentile(pts, 0.5, axis=0), np.percentile(pts, 99.5, axis=0)  # robuste aux sommets isolés
    return {"tris": int(tris), "lo": lo.tolist(), "hi": hi.tolist(), "ext": (hi - lo).tolist()}


def paint_materials(objs) -> list[str]:
    """Matériaux de carrosserie : indice par le nom, sinon le matériau non texturé le plus étendu."""
    area: dict[str, float] = {}
    textured: set[str] = set()
    for o in objs:
        if o.type != "MESH":
            continue
        for p in o.data.polygons:
            if p.material_index < len(o.material_slots) and o.material_slots[p.material_index].material:
                n = o.material_slots[p.material_index].material.name
                area[n] = area.get(n, 0) + p.area
        for s in o.material_slots:
            m = s.material
            if m and m.node_tree:
                b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if b and b.inputs["Base Color"].is_linked:
                    textured.add(m.name)
    named = [n for n in area if any(h in n.lower() for h in PAINT_HINTS) and n not in textured]
    if named:
        return named
    untextured = sorted((a, n) for n, a in area.items() if n not in textured)
    return [untextured[-1][1]] if untextured else []


def check_proportions(cls: str, ext) -> str:
    L, W, H = sorted(ext[:2], reverse=True) + [ext[2]]
    r = RATIOS.get(cls)
    if not r or min(L, W, H) <= 0:
        return ""
    if "lw" in r and not (r["lw"][0] <= L / max(W, 1e-6) <= r["lw"][1]):
        return f"longueur/largeur = {L / W:.2f} hors {r['lw']}"
    if "lh" in r and not (r["lh"][0] <= L / max(H, 1e-6) <= r["lh"][1]):
        return f"longueur/hauteur = {L / H:.2f} hors {r['lh']}"
    if "h_over" in r and not (r["h_over"][0] <= H / max(L, 1e-6) <= r["h_over"][1]):
        return f"hauteur/emprise = {H / L:.2f} hors {r['h_over']}"
    return ""


def render_thumbnail(objs, out: Path, ext):
    """Vignette 3/4 haute sur sol gris, ciel physique."""
    import bpy
    from mathutils import Vector
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 12
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = 320, 240
    sc.view_settings.view_transform = "AgX"
    w = bpy.data.worlds.new("w")
    sc.world = w
    sky = w.node_tree.nodes.new("ShaderNodeTexSky")
    w.node_tree.links.new(sky.outputs[0], w.node_tree.nodes["Background"].inputs[0])
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.25
    size = max(ext)
    bpy.ops.mesh.primitive_plane_add(size=size * 60)  # sol proportionné : certains modèles sont en cm
    cam = bpy.data.objects.new("thumb_cam", bpy.data.cameras.new("thumb_cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.clip_start, cam.data.clip_end = size * 0.01, size * 100
    target = Vector((0, 0, ext[2] * 0.4))
    cam.location = target + Vector((1.6, -1.6, 1.3)) * size * 1.1
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)


def normalize_root(objs, ext_lo, ext_hi, rot90: bool):
    """Crée un empty racine : modèle centré, posé au sol, longueur sur X (échelle 1)."""
    import bpy
    from mathutils import Matrix, Vector
    root = bpy.data.objects.new("asset_root", None)
    bpy.context.scene.collection.objects.link(root)
    for o in objs:
        if o.parent is None:
            o.parent = root
    c = Vector(((ext_lo[0] + ext_hi[0]) / 2, (ext_lo[1] + ext_hi[1]) / 2, ext_lo[2]))
    for o in root.children:
        o.matrix_world = Matrix.Translation(-c) @ o.matrix_world
    if rot90:
        root.rotation_euler[2] = math.pi / 2
    bpy.context.view_layer.update()
    return root


def validate_all(cat: Catalog, thumbs: bool = True, revalidate: bool = False, log=print):
    import bpy
    (cat.root / "thumbs").mkdir(parents=True, exist_ok=True)
    for e in list(cat.entries.values()):
        if e.status != "pending" and not revalidate:
            continue
        if e.reason.startswith("manuel"):
            continue  # rejet décidé à la revue visuelle
        p = cat.abspath(e)
        if e.license not in PERMISSIVE:
            e.status, e.reason = "rejected", f"licence non permissive ou inconnue : {e.license}"
        elif not p.exists():
            e.status, e.reason = "rejected", "fichier manquant"
        elif e.kind == "hdri":
            img = bpy.data.images.load(str(p))
            px = np.array(img.pixels[:]).reshape(-1, 4)[::97, :3]
            lum = float((px @ np.array([0.2126, 0.7152, 0.0722])).mean())
            e.stats.update({"width": img.size[0], "mean_luminance": round(lum, 4)})
            if lum < 0.02 and "night" not in e.tags:
                e.tags.append("night")
            e.status, e.reason = "ok", ""
        elif e.kind == "texture":
            has_albedo = any(p.glob("albedo.*"))
            e.status, e.reason = ("ok", "") if has_albedo else ("rejected", "pas de carte albedo")
        elif e.kind == "model":
            bpy.ops.wm.read_factory_settings(use_empty=True)
            try:
                objs = import_model(p)
                st = mesh_stats(objs)
            except Exception as ex:  # fichier corrompu, format exotique...
                e.status, e.reason = "rejected", f"import impossible : {ex}"[:200]
                log(f"  ✗ {e.id} : {e.reason}")
                continue
            lo_t, hi_t = ((PROP_MIN_TRIS, PROP_MAX_TRIS.get(e.role, MAX_TRIS)) if e.cls == "prop"
                          else (MIN_TRIS, MAX_TRIS))
            if st["tris"] < lo_t or st["tris"] > hi_t:
                e.status, e.reason = "rejected", f"{st['tris']} triangles"
            else:
                ext = st["ext"]
                rot90 = ext[1] > ext[0]
                dims = [max(ext[0], ext[1]), min(ext[0], ext[1]), ext[2]]
                bad = check_proportions(e.cls, dims) if e.cls else ""
                textured = is_textured(objs)
                if not bad and e.cls in REQUIRE_TEXTURE and not textured:
                    bad = "sans texture (mannequin, ébauche)"
                e.stats.update({"tris": st["tris"], "dims_raw": [round(x, 4) for x in dims], "rot90": rot90,
                                "lo": st["lo"], "hi": st["hi"], "paint_materials": paint_materials(objs),
                                "textured": textured})
                e.status, e.reason = ("rejected", bad) if bad else ("ok", "")
                if thumbs:
                    normalize_root(objs, st["lo"], st["hi"], rot90)
                    render_thumbnail(objs, cat.root / "thumbs" / f"{e.id}.png", dims)
        log(f"  {'✓' if e.status == 'ok' else '✗'} {e.id} [{e.kind}:{e.cls or e.role or ''}] {e.reason}")
    cat.save()
