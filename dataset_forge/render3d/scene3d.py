"""Scène de rue procédurale : route, pistes cyclables, trottoirs, décor, ciel, caméra.

La route suit l'axe X. La coupe transversale (axe Y) est découpée en zones
(chaussée, piste cyclable, trottoir, accotement) qui contraignent où chaque
classe d'objet peut être placée.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Vector

from . import bl
from . import materials as mt

ROAD_LENGTH = 220.0


@dataclass
class Zone:
    name: str
    y0: float
    y1: float
    direction: int = 0  # sens de circulation : +1 (vers +X), -1, 0 (indifférent)


# ---------------------------------------------------------------------------
# Ciel et lumière
# ---------------------------------------------------------------------------

def setup_world(p: dict, rng, hdri_dir: str | None, hdri_assets=None, hdri_probability: float = 0.7):
    """Ciel : HDRI photographique (catalogue ou dossier) ou ciel physique procédural.

    Renvoie l'id de l'asset HDRI utilisé (ou None)."""
    sc = bpy.context.scene
    w = bpy.data.worlds.new("world")
    sc.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    nt = w.node_tree
    out = nt.nodes["World Output"]
    bg_sky = nt.nodes["Background"]
    cands = [(e.id, e.stats.get("mean_luminance"), path) for e, path in (hdri_assets or [])]
    if hdri_dir and Path(hdri_dir).is_dir():
        cands += [(None, None, f) for f in sorted(Path(hdri_dir).glob("*.hdr")) + sorted(Path(hdri_dir).glob("*.exr"))
                  if not any(str(f) == str(c[2]) for c in cands)]
    if cands and rng.random() < hdri_probability:
        aid, lum, path = cands[rng.integers(len(cands))]
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(path), check_existing=True)
        mapping = nt.nodes.new("ShaderNodeMapping")
        coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping.inputs["Rotation"].default_value[2] = math.radians(p["sun_azimuth"])
        nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg_sky.inputs["Color"])
        # Normalisation d'exposition : chaque HDRI a sa propre luminosité
        strength = float(np.clip(0.5 / lum, 0.3, 5.0)) if lum else 1.0
        bg_sky.inputs["Strength"].default_value = strength * float(rng.uniform(0.8, 1.2))
        return aid

    sky = nt.nodes.new("ShaderNodeTexSky")
    for attr, val in (("sky_type", "MULTIPLE_SCATTERING"), ("sun_disc", True),
                      ("sun_elevation", math.radians(p["sun_elevation"])),
                      ("sun_rotation", math.radians(p["sun_azimuth"])),
                      ("air_density", float(rng.uniform(0.8, 1.6))),
                      ("aerosol_density", float(rng.uniform(0.5, 3.0)))):
        if hasattr(sky, attr):
            try:
                setattr(sky, attr, val)
            except Exception:
                pass
    nt.links.new(sky.outputs["Color"], bg_sky.inputs["Color"])
    bg_sky.inputs["Strength"].default_value = 0.22
    # Temps couvert : on mélange avec un ciel gris uniforme (lumière diffuse, ombres douces)
    bg_grey = nt.nodes.new("ShaderNodeBackground")
    g = float(rng.uniform(0.5, 0.75))
    bg_grey.inputs["Color"].default_value = (g, g, g * 1.04, 1)
    bg_grey.inputs["Strength"].default_value = float(rng.uniform(0.35, 0.7))
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = p["overcast"]
    nt.links.new(bg_sky.outputs[0], mix.inputs[1])
    nt.links.new(bg_grey.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return None


# ---------------------------------------------------------------------------
# Route et décor
# ---------------------------------------------------------------------------

def build_street(p: dict, rng, tex=None) -> list[Zone]:
    """`tex(role)` -> (dict de cartes PBR, id) ou None : textures du catalogue par rôle."""
    tex = tex or (lambda role: None)
    lane_w = float(rng.uniform(2.9, 3.5))
    n_lanes = int(rng.choice([1, 2, 2, 2, 3, 4]))
    bike = p["bike_lane"]
    bike_w = float(rng.uniform(1.4, 2.2))
    side_w = float(rng.uniform(1.6, 3.5))
    verge_w = float(rng.uniform(0.0, 4.0))

    zones: list[Zone] = []
    road_w = lane_w * n_lanes
    y = -road_w / 2
    for i in range(n_lanes):
        zones.append(Zone("road", y, y + lane_w, -1 if (i < n_lanes / 2 and n_lanes > 1) else 1))
        y += lane_w
    for side in (-1, 1):
        edge = side * road_w / 2
        seq = []
        if bike and (side == 1 or rng.random() < 0.8):
            seq.append(("bike_lane", bike_w))
        seq.append(("curb", 0.25))
        seq.append(("sidewalk", side_w))
        if verge_w > 0.3:
            seq.append(("verge", verge_w))
        for name, wdt in seq:
            a, b = (edge, edge + wdt) if side > 0 else (edge - wdt, edge)
            zones.append(Zone(name, a, b, side if name == "bike_lane" else 0))
            edge = b if side > 0 else a
    zones.sort(key=lambda z: z.y0)

    tone = float(rng.uniform(0.07, 0.15))
    wet = float(max(0.0, p["overcast"] - 0.5) * 2 * rng.uniform(0, 1))  # flaques par temps couvert
    lane_kind = rng.random()
    bike_tint = (np.array((3.2, 1.0, 0.8)) if lane_kind < 0.35 else
                 np.array((0.9, 2.2, 1.0)) if lane_kind < 0.55 else np.array((1.15, 1.15, 1.2)))
    side_col = tuple(rng.uniform(0.35, 0.55) * rng.uniform(0.92, 1.05, 3))
    road_tex, side_tex, curb_tex, verge_tex = tex("road"), tex("sidewalk"), tex("curb"), tex("verge")
    mats = {
        "road": mt.asphalt(rng, tone, lane=True, wet=wet, tex=road_tex),
        "bike_lane": mt.asphalt(rng, tone, lane=False, wet=wet, tint=tuple(bike_tint), tex=road_tex),
        "curb": mt.concrete(rng, (0.5, 0.5, 0.48), tex=curb_tex),
        "sidewalk": mt.pavers(rng, side_col, tex=side_tex),
        "verge": mt.grass(rng, tex=verge_tex),
    }
    for z in zones:
        h = 0.12 if z.name in ("curb", "sidewalk", "verge") else 0.0
        bl.box((ROAD_LENGTH, z.y1 - z.y0, 0.1 + h), (0, (z.y0 + z.y1) / 2, -0.05 + h / 2), mats[z.name], name=z.name)
    # Sol lointain
    far = mt.grass(rng, tex=verge_tex) if rng.random() < 0.4 else (mt.pavers(rng, side_col, kind="concrete") if rng.random() < 0.5
                                                    else mt.asphalt(rng, tone * 1.2, lane=False))
    bl.plane((600, 600), (0, 0, -0.06), far)

    # Marquages
    white = mt.worn_paint(rng)
    dash, gap = float(rng.uniform(2.5, 4)), float(rng.uniform(4, 9))
    road = [z for z in zones if z.name == "road"]
    for z in road[1:]:
        solid = len(road) % 2 == 0 and abs(z.y0) < 0.01 and rng.random() < 0.4
        if solid:
            bl.box((ROAD_LENGTH, 0.12, 0.01), (0, z.y0, 0.005), white)
        else:
            for x in np.arange(-ROAD_LENGTH / 2, ROAD_LENGTH / 2, dash + gap):
                bl.box((dash, 0.12, 0.01), (x, z.y0, 0.005), white)
    for z in zones:
        if z.name == "bike_lane":
            edge = z.y0 if z.y0 > 0 else z.y1
            bl.box((ROAD_LENGTH, 0.15, 0.01), (0, edge, 0.005), white)
    if rng.random() < 0.35:  # passage piéton
        x0 = float(rng.uniform(-25, 25))
        r0, r1 = road[0].y0, road[-1].y1
        for yy in np.arange(r0 + 0.3, r1, 1.0):
            bl.box((3.0, 0.5, 0.01), (x0, yy + 0.25, 0.006), white)
    build_road_details(rng, zones, tone)
    return zones


def build_road_details(rng, zones, tone):
    """Plaques d'égout, avaloirs, rapiéçages, taches : la chaussée n'est jamais uniforme."""
    road = [z for z in zones if z.name == "road"]
    if not road:
        return
    iron = mt.concrete(rng, (0.12, 0.11, 0.1))
    patch = mt.asphalt(rng, tone * float(rng.uniform(0.6, 1.4)), lane=False)
    for _ in range(int(rng.integers(2, 7))):  # plaques d'égout
        z = road[rng.integers(len(road))]
        bl.cylinder(0.32, 0.01, (float(rng.uniform(-60, 60)), (z.y0 + z.y1) / 2 + float(rng.uniform(-0.6, 0.6)), 0.004),
                    mat=iron, verts=20)
    for side in (road[0].y0, road[-1].y1):  # avaloirs le long de la bordure
        for x in np.arange(-70, 70, float(rng.uniform(15, 30))):
            bl.box((0.8, 0.35, 0.01), (float(x), side + (0.25 if side < 0 else -0.25), 0.004), iron)
    for _ in range(int(rng.integers(1, 6))):  # rapiéçages
        z = road[rng.integers(len(road))]
        bl.box((float(rng.uniform(1.5, 8)), float(rng.uniform(0.8, z.y1 - z.y0)), 0.008),
               (float(rng.uniform(-50, 50)), float(rng.uniform(z.y0, z.y1)), 0.003), patch)


def _tree(rng, x, y, trunk_mat, leaf_mat):
    ht = float(rng.uniform(3.5, 8))
    bl.cylinder(float(rng.uniform(0.1, 0.2)), ht * 0.55, (x, y, ht * 0.275), mat=trunk_mat)
    crown = float(rng.uniform(1.3, 2.8))
    for _ in range(int(rng.integers(3, 6))):  # houppier en grappes irrégulières
        off = Vector(rng.normal(0, crown * 0.35, 3))
        r = crown * float(rng.uniform(0.55, 0.85))
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=r,
                                              location=(x + off.x, y + off.y, ht * 0.55 + crown * 0.5 + off.z * 0.6))
        o = bpy.context.active_object
        o.name = "tree"
        tex = bpy.data.textures.new("crown", "CLOUDS")
        tex.noise_scale = float(rng.uniform(0.5, 0.9))
        d = o.modifiers.new("disp", "DISPLACE")
        d.texture, d.strength = tex, r * 0.35
        o.data.materials.append(leaf_mat)
        for poly in o.data.polygons:
            poly.use_smooth = True


# Mobilier urbain le long des trottoirs : poids relatifs, et ligne d'implantation
# ("curb" : bord de chaussée, "back" : côté bâtiments)
PROP_SLOTS = {
    "tree": (0.36, "both"), "street_lamp": (0.13, "curb"), "sign": (0.10, "curb"), "bollard": (0.05, "curb"),
    "hydrant": (0.03, "curb"), "barrier": (0.02, "curb"),
    "bench": (0.07, "back"), "trash_can": (0.07, "back"), "utility_box": (0.05, "back"), "planter": (0.05, "back"),
    "shrub": (0.04, "back"), "bike_rack": (0.03, "back"), "clutter": (0.02, "back"),
}


def build_props(p: dict, rng, zones: list[Zone], tex=None, real_prop=None) -> list:
    """Décor : bâtiments, arbres, poteaux, panneaux, mobilier (sources de vrais négatifs).

    `real_prop(role, position, toward_road)` pose un modèle réel du catalogue et renvoie son rayon
    d'emprise, ou None (pas de modèle, ou tirage procédural). Renvoie les emprises au sol
    [(position, rayon)] pour que les objets annotés évitent le mobilier.
    """
    footprints: list = []
    dens = p["props_density"]
    ymin, ymax = zones[0].y0, zones[-1].y1
    trunk = mt.bark(rng)
    leaves = [mt.foliage(rng) for _ in range(3)]
    stone = mt.concrete(rng, (0.45, 0.44, 0.42))
    metal = bl.principled("pole", (0.25, 0.26, 0.27), rough=0.4, metal=0.8)
    sign_mats = [bl.principled(f"sign{i}", c, rough=0.4) for i, c in
                 enumerate([(0.05, 0.15, 0.5), (0.6, 0.03, 0.03), (0.8, 0.8, 0.8), (0.8, 0.6, 0.0)])]

    for side, edge in ((-1, ymin), (1, ymax)):
        # Bâtiments en retrait
        x = -ROAD_LENGTH / 2
        while x < ROAD_LENGTH / 2:
            wdt = float(rng.uniform(8, 25))
            if rng.random() < 0.7 + 0.3 * dens:
                depth, h = float(rng.uniform(8, 15)), float(rng.uniform(4, 22))
                setback = float(rng.uniform(0.3, 5))
                wall = tuple(float(c) for c in rng.uniform(0.25, 0.75) * np.array(rng.uniform(0.85, 1.05, 3)))
                win = tuple(float(c) for c in rng.uniform(0.02, 0.08) * np.array(rng.uniform(0.8, 1.3, 3)))
                yc = edge + side * (setback + depth / 2)
                bl.box((wdt, depth, h), (x + wdt / 2, yc, h / 2), mt.facade(rng, wall, win, tex=(tex or (lambda r: None))("wall")))
                bl.box((wdt + 0.3, depth + 0.3, 0.3), (x + wdt / 2, yc, h + 0.15), stone)  # corniche
                if rng.random() < 0.5:  # rez-de-chaussée commerçant : grande vitrine
                    bl.box((wdt * 0.9, 0.05, 2.4), (x + wdt / 2, yc - side * (depth / 2 + 0.03), 1.3),
                           bl.principled("shop", tuple(rng.uniform(0.02, 0.08, 3)), rough=0.05, metal=0.6))
            x += wdt + float(rng.uniform(0, 6))
        # Mobilier le long du trottoir
        side_zones = sorted((z for z in zones if z.name in ("sidewalk", "verge") and (z.y0 > 0) == (side > 0)),
                            key=lambda z: abs(z.y0 + z.y1))
        if not side_zones:
            continue
        inner, outer = side_zones[0], side_zones[-1]  # le plus proche / le plus éloigné de la chaussée
        y_curb = inner.y0 + 0.45 if side > 0 else inner.y1 - 0.45
        y_back = outer.y1 - 0.6 if side > 0 else outer.y0 + 0.6
        toward = -float(side)  # direction Y vers la chaussée
        roles = list(PROP_SLOTS)
        w = np.array([PROP_SLOTS[r][0] for r in roles])
        for x in np.arange(-80, 80, float(rng.uniform(7, 16) / max(dens, 0.2))):
            role = roles[rng.choice(len(roles), p=w / w.sum())]
            line = PROP_SLOTS[role][1]
            yy = y_curb if line == "curb" or (line == "both" and rng.random() < 0.5) else y_back
            px = float(x + rng.uniform(-2, 2))
            n = int(rng.integers(2, 5)) if role == "bollard" else 1
            for k in range(n):
                pos = Vector((px + k * 1.2, yy, 0.12))
                r = real_prop(role, pos, toward) if real_prop else None
                if r is None:
                    r = _procedural_prop(role, rng, pos, side, trunk, leaves, metal, sign_mats)
                footprints.append((pos, r))
    return footprints


def _procedural_prop(role, rng, pos, side, trunk, leaves, metal, sign_mats) -> float:
    """Repli procédural d'un élément de décor ; renvoie son rayon d'emprise."""
    px, yy = pos.x, pos.y
    if role in ("tree", "shrub"):
        if role == "tree":
            _tree(rng, px, yy, trunk, leaves[rng.integers(3)])
            return 0.4
        r = float(rng.uniform(0.4, 0.9))
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=r, location=(px, yy, 0.12 + r * 0.7))
        o = bpy.context.active_object
        o.name = "shrub"
        o.data.materials.append(leaves[rng.integers(3)])
        return r
    if role == "bench":
        bl.box((1.8, 0.45, 0.06), (px, yy, 0.55), bl.principled("wood", (0.25, 0.15, 0.08), 0.7))
        for dx in (-0.75, 0.75):
            bl.box((0.06, 0.4, 0.5), (px + dx, yy, 0.3), metal)
        return 1.0
    if role == "bollard":
        bl.cylinder(0.06, 0.9, (px, yy, 0.5), mat=metal)
        return 0.15
    if role == "street_lamp":
        ht = float(rng.uniform(5, 8))
        bl.cylinder(0.08, ht, (px, yy, ht / 2), mat=metal)
        bl.box((0.2, 1.2, 0.15), (px, yy - side * 0.6, ht), metal)  # crosse vers la chaussée
        return 0.3
    if role == "sign":
        bl.cylinder(0.04, 2.4, (px, yy, 1.2), mat=metal)
        m = sign_mats[rng.integers(len(sign_mats))]
        if rng.random() < 0.5:
            bl.cylinder(0.35, 0.03, (px, yy, 2.4), (0, np.pi / 2, 0), m)
        else:
            bl.box((0.03, 0.6, 0.6), (px, yy, 2.4), m)
        return 0.3
    if role == "utility_box":
        h = float(rng.uniform(1.0, 1.5))
        bl.box((float(rng.uniform(0.5, 1.0)), 0.4, h), (px, yy, 0.12 + h / 2),
               bl.principled("ubox", tuple(rng.uniform(0.2, 0.5, 3)), 0.6))
        return 0.6
    if role == "barrier":
        bl.box((float(rng.uniform(1.5, 3.0)), 0.5, 0.9), (px, yy, 0.57), bl.principled("barrier", (0.55, 0.54, 0.5), 0.9))
        return 0.9
    if role == "planter":
        bl.box((1.0, 0.5, 0.45), (px, yy, 0.35), bl.principled("planter", (0.35, 0.33, 0.3), 0.8))
        return 0.6
    # poubelle, borne d'incendie, arceau, encombrants : volume simple
    h = 0.7 if role == "hydrant" else 0.9
    bl.cylinder(0.25, h, (px, yy, 0.12 + h / 2), mat=bl.principled("bin", tuple(rng.uniform(0.05, 0.4, 3)), 0.6))
    return 0.35


# ---------------------------------------------------------------------------
# Caméra
# ---------------------------------------------------------------------------

def setup_camera(p: dict, rng, zones: list[Zone], res: tuple[int, int]):
    sc = bpy.context.scene
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = p["focal_mm"]
    cam_data.sensor_width = 36.0
    cam_data.clip_end = 400
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam

    # Point visé : un point de la chaussée ou des pistes, près de l'origine
    y0, y1 = zones[0].y0, zones[-1].y1
    target = Vector((float(rng.uniform(-5, 5)), float(rng.uniform(y0 * 0.6, y1 * 0.6)), 0.0))
    pitch = math.radians(p["camera_pitch"])
    yaw = math.radians(p["camera_yaw"])
    dist = p["camera_height"] / math.tan(pitch)
    cam.location = target + Vector((-math.cos(yaw) * dist, -math.sin(yaw) * dist, p["camera_height"]))
    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.rotation_euler.rotate(Euler((0, 0, 0)))
    cam.rotation_euler[1] += math.radians(p.get("camera_roll", 0.0))
    sc.render.resolution_x, sc.render.resolution_y = res
    bpy.context.view_layer.update()
    return cam


def pixel_to_ground(cam, u: float, v: float) -> Vector | None:
    """Intersection du rayon passant par le pixel normalisé (u, v) (origine en haut à gauche) avec z = 0."""
    sc = bpy.context.scene
    frame = cam.data.view_frame(scene=sc)  # coins dans le repère caméra : HD, BD, BG, HG
    tr, br, bl_, tl = frame
    top = tl.lerp(tr, u)
    bottom = bl_.lerp(br, u)
    local = top.lerp(bottom, v)
    origin = cam.matrix_world.translation
    direction = (cam.matrix_world.to_3x3() @ local).normalized()
    if direction.z >= -1e-4:
        return None
    t = -origin.z / direction.z
    return origin + direction * t


def clear_camera_surroundings(cam, radius: float = 6.0, keep=("road", "bike_lane", "curb", "sidewalk", "verge", "plane")):
    """Supprime le décor qui contient la caméra ou la touche presque (caméra dans un bâtiment, arbre collé à l'objectif)."""
    c = cam.matrix_world.translation
    bpy.context.view_layer.update()
    for o in list(bpy.context.scene.objects):
        try:
            o.name
        except ReferenceError:
            continue  # déjà supprimé avec sa hiérarchie
        if o.type == "EMPTY" and o.name.startswith("proptpl_") and o.parent is None:  # décor réel
            parts = []
            stack = [o]
            while stack:
                q = stack.pop()
                parts.append(q)
                stack.extend(q.children)
            corners = [m.matrix_world @ Vector(v) for m in parts if m.type == "MESH" for v in m.bound_box]
            if corners:
                lo = Vector([min(v[i] for v in corners) for i in range(3)])
                hi = Vector([max(v[i] for v in corners) for i in range(3)])
                nearest = Vector([min(max(c[i], lo[i]), hi[i]) for i in range(3)])
                if (nearest - c).length < radius:
                    for q in reversed(parts):
                        bpy.data.objects.remove(q, do_unlink=True)
            continue
        if o.type != "MESH" or o.name.split(".")[0] in keep or o.parent is not None:
            continue
        corners = [o.matrix_world @ Vector(v) for v in o.bound_box]
        lo = Vector([min(v[i] for v in corners) for i in range(3)])
        hi = Vector([max(v[i] for v in corners) for i in range(3)])
        nearest = Vector([min(max(c[i], lo[i]), hi[i]) for i in range(3)])
        if (nearest - c).length < radius:
            bpy.data.objects.remove(o, do_unlink=True)
