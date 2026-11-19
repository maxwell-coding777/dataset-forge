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

def setup_world(p: dict, rng, hdri_dir: str | None):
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
    hdris = sorted(Path(hdri_dir).glob("*.hdr")) + sorted(Path(hdri_dir).glob("*.exr")) if hdri_dir and Path(hdri_dir).is_dir() else []
    if hdris:
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdris[rng.integers(len(hdris))]))
        mapping = nt.nodes.new("ShaderNodeMapping")
        coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping.inputs["Rotation"].default_value[2] = math.radians(p["sun_azimuth"])
        nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg_sky.inputs["Color"])
        bg_sky.inputs["Strength"].default_value = 1.0
        return "hdri"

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
    return "sky"


# ---------------------------------------------------------------------------
# Route et décor
# ---------------------------------------------------------------------------

def build_street(p: dict, rng) -> list[Zone]:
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

    asphalt_tone = float(rng.uniform(0.06, 0.14))
    mats = {
        "road": bl.textured("asphalt", (asphalt_tone,) * 3, (asphalt_tone * 1.8,) * 3, scale=60, rough=0.9, bump=0.2),
        "bike_lane": bl.textured("bike", *(((0.35, 0.08, 0.06), (0.45, 0.12, 0.08)) if rng.random() < 0.35
                                           else (((0.09, 0.22, 0.10), (0.12, 0.30, 0.13)) if rng.random() < 0.3
                                                 else ((asphalt_tone * 1.2,) * 3, (asphalt_tone * 2,) * 3))),
                                 scale=50, rough=0.85),
        "curb": bl.textured("curb", (0.45, 0.45, 0.43), (0.6, 0.6, 0.58), scale=20),
        "sidewalk": bl.textured("sidewalk", (0.38, 0.37, 0.35), (0.55, 0.54, 0.5), scale=25, bump=0.4),
        "verge": bl.textured("grass", (0.08, 0.18, 0.04), (0.18, 0.3, 0.08), scale=40, rough=0.95, bump=0.6),
    }
    for z in zones:
        h = 0.12 if z.name in ("curb", "sidewalk", "verge") else 0.0
        bl.box((ROAD_LENGTH, z.y1 - z.y0, 0.1 + h), (0, (z.y0 + z.y1) / 2, -0.05 + h / 2), mats[z.name], name=z.name)
    # Sol lointain
    bl.plane((600, 600), (0, 0, -0.06), bl.textured("ground", (0.12, 0.14, 0.08), (0.25, 0.24, 0.18), scale=8))

    # Marquages
    white = bl.principled("paint_white", (0.85, 0.85, 0.82), rough=0.6)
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
    return zones


def build_props(p: dict, rng, zones: list[Zone]):
    """Décor : bâtiments, arbres, poteaux, panneaux (sources de vrais négatifs)."""
    dens = p["props_density"]
    ymin, ymax = zones[0].y0, zones[-1].y1
    trunk = bl.principled("bark", (0.12, 0.08, 0.05), rough=0.9)
    leaves = [bl.textured(f"leaves{i}", (0.03, 0.09 + 0.04 * i, 0.02), (0.1, 0.22 + 0.04 * i, 0.05),
                          scale=12, rough=0.8, bump=1.0) for i in range(3)]
    metal = bl.principled("pole", (0.25, 0.26, 0.27), rough=0.4, metal=0.8)
    sign_mats = [bl.principled(f"sign{i}", c, rough=0.4) for i, c in
                 enumerate([(0.05, 0.15, 0.5), (0.6, 0.03, 0.03), (0.8, 0.8, 0.8), (0.8, 0.6, 0.0)])]

    for side, edge in ((-1, ymin), (1, ymax)):
        # Bâtiments en retrait
        x = -ROAD_LENGTH / 2
        while x < ROAD_LENGTH / 2:
            wdt = float(rng.uniform(8, 25))
            if rng.random() < 0.55 + 0.35 * dens:
                depth, h = float(rng.uniform(8, 15)), float(rng.uniform(4, 22))
                setback = float(rng.uniform(0.5, 10))
                wall = tuple(float(c) for c in rng.uniform(0.25, 0.75) * np.array(rng.uniform(0.8, 1.05, 3)))
                win = tuple(float(c) for c in rng.uniform(0.03, 0.15, 3))
                bl.box((wdt, depth, h), (x + wdt / 2, edge + side * (setback + depth / 2), h / 2),
                       bl.facade("facade", wall, win, rng))
            x += wdt + float(rng.uniform(0, 6))
        # Arbres et poteaux le long du trottoir
        sidewalk = [z for z in zones if z.name in ("sidewalk", "verge") and (z.y0 > 0) == (side > 0)]
        if not sidewalk:
            continue
        z = sidewalk[-1]
        yy = z.y1 - 0.6 if side > 0 else z.y0 + 0.6
        for x in np.arange(-80, 80, float(rng.uniform(7, 16) / max(dens, 0.2))):
            r = rng.random()
            px = float(x + rng.uniform(-2, 2))
            if r < 0.5:
                ht = float(rng.uniform(3, 7))
                bl.cylinder(0.12, ht * 0.5, (px, yy, ht * 0.25), mat=trunk)
                crown = float(rng.uniform(1.2, 2.6))
                bl.sphere(crown, (px, yy, ht * 0.5 + crown * 0.6), leaves[rng.integers(3)],
                          scale=(1, 1, float(rng.uniform(0.8, 1.3))))
            elif r < 0.75:
                ht = float(rng.uniform(5, 8))
                bl.cylinder(0.08, ht, (px, yy, ht / 2), mat=metal)
                bl.box((1.2, 0.2, 0.15), (px, yy - side * 0.6, ht), metal)
            elif r < 0.9:
                bl.cylinder(0.04, 2.4, (px, yy, 1.2), mat=metal)
                m = sign_mats[rng.integers(len(sign_mats))]
                if rng.random() < 0.5:
                    bl.cylinder(0.35, 0.03, (px, yy, 2.4), (0, np.pi / 2, 0), m)
                else:
                    bl.box((0.03, 0.6, 0.6), (px, yy, 2.4), m)
            else:  # poubelle / borne
                bl.cylinder(0.25, 0.9, (px, yy, 0.45), mat=bl.principled("bin", tuple(rng.uniform(0.05, 0.4, 3)), 0.6))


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
        if o.type != "MESH" or o.name.split(".")[0] in keep or o.parent is not None:
            continue
        corners = [o.matrix_world @ Vector(v) for v in o.bound_box]
        lo = Vector([min(v[i] for v in corners) for i in range(3)])
        hi = Vector([max(v[i] for v in corners) for i in range(3)])
        nearest = Vector([min(max(c[i], lo[i]), hi[i]) for i in range(3)])
        if (nearest - c).length < radius:
            bpy.data.objects.remove(o, do_unlink=True)
