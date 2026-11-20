"""Objets 3D procéduraux, enregistrés dans un registre extensible.

Ajouter une classe :

    @register_object("scooter", footprint=0.9)
    def build_scooter(rng, ctx) -> Built: ...

Chaque constructeur crée l'objet dans son repère local : au sol (z = 0), orienté
vers +X. Il renvoie la racine et, éventuellement, des sous-objets annotés
séparément (ex. le cycliste d'un vélo, annoté « person »).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import bpy
import numpy as np
from mathutils import Vector

from . import bl
from . import materials as mt


@dataclass
class Built:
    root: object  # empty Blender
    extra: list[tuple[str, object]] = field(default_factory=list)  # (classe, racine) annotés en plus
    meta: dict = field(default_factory=dict)  # géométrie utile (vélo : selle, guidon, pédalier) pour le cycliste


@dataclass
class ObjectSpec:
    build: Callable
    footprint: float  # rayon d'encombrement au sol (m), pour éviter les collisions


OBJECTS: dict[str, ObjectSpec] = {}


def register_object(name: str, footprint: float):
    def deco(fn):
        OBJECTS[name] = ObjectSpec(fn, footprint)
        return fn
    return deco


# ---------------------------------------------------------------------------
# Palettes réalistes
# ---------------------------------------------------------------------------

CAR_PAINT = {
    (0.85, 0.85, 0.85): 0.25, (0.02, 0.02, 0.02): 0.20, (0.25, 0.26, 0.27): 0.18,
    (0.55, 0.56, 0.58): 0.12, (0.05, 0.12, 0.35): 0.09, (0.45, 0.03, 0.03): 0.08,
    (0.10, 0.22, 0.12): 0.03, (0.60, 0.45, 0.20): 0.03, (0.80, 0.55, 0.05): 0.02,
}
SKIN = {(0.80, 0.60, 0.48): 1, (0.65, 0.45, 0.32): 1, (0.45, 0.30, 0.20): 1,
        (0.28, 0.17, 0.11): 1, (0.90, 0.72, 0.60): 1}
CLOTH_TOP = {(0.05, 0.05, 0.06): 2, (0.8, 0.8, 0.8): 1.5, (0.1, 0.15, 0.35): 1.5, (0.4, 0.05, 0.05): 1,
             (0.25, 0.3, 0.2): 1, (0.6, 0.5, 0.35): 1, (0.9, 0.6, 0.1): 0.5, (0.35, 0.35, 0.37): 1.5}
CLOTH_BOTTOM = {(0.05, 0.05, 0.07): 3, (0.1, 0.13, 0.25): 3, (0.35, 0.3, 0.25): 1, (0.3, 0.3, 0.3): 1.5}
HAIR = {(0.03, 0.02, 0.02): 3, (0.2, 0.1, 0.05): 2, (0.5, 0.35, 0.15): 1, (0.6, 0.6, 0.6): 0.7}
BIKE_FRAME = {(0.02, 0.02, 0.02): 2, (0.8, 0.8, 0.8): 1, (0.5, 0.05, 0.05): 1, (0.05, 0.15, 0.4): 1,
              (0.15, 0.3, 0.15): 0.6, (0.6, 0.6, 0.62): 1}


def _vary(c, rng, k=0.08):
    return tuple(float(np.clip(x * rng.uniform(1 - k, 1 + k), 0, 1)) for x in c)


# ---------------------------------------------------------------------------
# Personne (squelette articulé simplifié)
# ---------------------------------------------------------------------------

def _person_mats(rng):
    return {
        "skin": mt.skin(rng, _vary(bl.pick(rng, SKIN), rng)),
        "top": mt.fabric(rng, _vary(bl.pick(rng, CLOTH_TOP), rng)),
        "bottom": mt.fabric(rng, _vary(bl.pick(rng, CLOTH_BOTTOM), rng)),
        "hair": bl.principled("hair", bl.pick(rng, HAIR), rough=0.7),
        "shoe": bl.principled("shoe", (0.03, 0.03, 0.03) if rng.random() < 0.6 else (0.85, 0.85, 0.85), rough=0.5),
    }


def _body(root, j: dict, H: float, mats: dict, rng, riding: bool = False):
    """Construit le corps à partir de positions d'articulations (repère local de root)."""
    r_leg, r_arm = 0.055 * H / 1.75, 0.04 * H / 1.75
    for s in ("l", "r"):
        bl.tube(j[f"hip_{s}"], j[f"knee_{s}"], r_leg, mats["bottom"], root)
        bl.tube(j[f"knee_{s}"], j[f"foot_{s}"], r_leg * 0.8, mats["bottom"], root)
        f = Vector(j[f"foot_{s}"])
        bl.box((0.26 * H / 1.75, 0.09, 0.07), f + Vector((0.06, 0, -0.01)), mats["shoe"], root)
        bl.tube(j[f"shoulder_{s}"], j[f"elbow_{s}"], r_arm, mats["top"], root)
        bl.tube(j[f"elbow_{s}"], j[f"hand_{s}"], r_arm * 0.85, mats["skin"], root)
        bl.sphere(r_arm * 1.1, j[f"hand_{s}"], mats["skin"], root)
    pelvis = (Vector(j["hip_l"]) + Vector(j["hip_r"])) / 2
    neck = (Vector(j["shoulder_l"]) + Vector(j["shoulder_r"])) / 2
    t = bl.tube(pelvis, neck, 0.15 * H / 1.75, mats["top"], root, verts=12)
    t.scale = (1.0, 0.65, 1.0) if t else None
    bl.sphere(0.115 * H / 1.75, pelvis, mats["bottom"], root, scale=(0.9, 1.3, 0.7))
    head = Vector(j["head"])
    bl.tube(neck, head, 0.045 * H / 1.75, mats["skin"], root)
    hr = 0.11 * H / 1.75
    bl.sphere(hr, head, mats["skin"], root, scale=(1.0, 0.85, 1.1))
    if rng.random() < 0.85:  # cheveux / casquette
        bl.sphere(hr * 1.05, head + Vector((-0.01, 0, hr * 0.25)), mats["hair"], root, scale=(1.0, 0.9, 0.8))
    back = neck + (pelvis - neck) * 0.35
    fwd = (Vector(j["shoulder_l"]) - Vector(j["shoulder_r"])).cross(Vector((0, 0, 1))).normalized()
    if rng.random() < 0.35:  # sac à dos
        bag = mt.fabric(rng, _vary(bl.pick(rng, CLOTH_TOP), rng))
        o = bl.box((0.14 * H / 1.75, 0.3 * H / 1.75, 0.4 * H / 1.75), back - fwd * 0.14 * H / 1.75, bag, root, bevel=0.04)
        o.rotation_euler[2] = float(np.arctan2(fwd.y, fwd.x))
    elif not riding and rng.random() < 0.25:  # sac à main / sac de courses (pas à vélo)
        side = Vector(j["hand_r"])
        bl.box((0.25, 0.08, 0.3), side + Vector((0, 0, -0.15)), mats["bottom"], root, bevel=0.02)


def _walk_joints(H, phase, stride):
    hip_z, leg = 0.52 * H, 0.26 * H
    j = {}
    for s, sgn, ph in (("l", 1, phase), ("r", -1, phase + np.pi)):
        y = 0.09 * H * sgn / 1.75 * 1.75 / 1.75
        swing = np.sin(ph) * stride
        j[f"hip_{s}"] = (0, y, hip_z)
        j[f"foot_{s}"] = (swing * leg * 1.6, y, 0.05)
        bend = max(0.0, np.cos(ph)) * 0.25 * stride
        j[f"knee_{s}"] = (swing * leg * 0.8 + bend * leg, y, hip_z - leg * 0.98)
        sy = 0.19 * H * sgn / 1.75
        sh_z = 0.82 * H
        j[f"shoulder_{s}"] = (0, sy, sh_z)
        a = -np.sin(ph) * stride * 0.8
        j[f"elbow_{s}"] = (np.sin(a) * 0.17 * H, sy * 1.05, sh_z - np.cos(a) * 0.17 * H)
        j[f"hand_{s}"] = (np.sin(a) * 0.17 * H + 0.05 * H * stride, sy * 1.05, sh_z - 0.34 * H)
    j["head"] = (0.01 * H, 0, 0.93 * H)
    return j


@register_object("person", footprint=0.45)
def build_person(rng, ctx=None, joints=None, parent=None) -> Built:
    H = float(rng.uniform(1.5, 1.95))
    root = bl.empty("person", (0, 0, 0))
    if parent is not None:
        root.parent = parent
    stride = float(rng.uniform(0.0, 0.6))  # 0 = debout, 0.6 = marche rapide
    j = joints(H) if joints else _walk_joints(H, rng.uniform(0, 2 * np.pi), stride)
    _body(root, j, H, _person_mats(rng), rng, riding=joints is not None)
    return Built(root)


# ---------------------------------------------------------------------------
# Vélo (+ cycliste optionnel)
# ---------------------------------------------------------------------------

# Types de vélos : géométrie (en unités de k), pneus, guidon, accessoires probables, posture du cycliste
BIKE_TYPES = {
    #           poids  roue   pneu   tube haut     guidon (dx, dz)  penché (min, max)  accessoires
    "city":    (0.35, 0.34, 0.024, "step",       (-0.10, 0.18), (0.05, 0.25), {"basket": 0.4, "rack": 0.6, "fenders": 0.8, "chainguard": 0.7}),
    "commuter": (0.25, 0.35, 0.020, "straight",  (-0.04, 0.10), (0.2, 0.4), {"rack": 0.4, "fenders": 0.5}),
    "road":    (0.15, 0.35, 0.013, "straight",   (0.02, 0.02), (0.5, 0.8), {}),
    "mtb":     (0.15, 0.34, 0.032, "sloped",     (-0.02, 0.08), (0.3, 0.55), {}),
    "cargo":   (0.05, 0.30, 0.024, "straight",   (-0.04, 0.14), (0.1, 0.3), {"box": 1.0, "fenders": 0.7}),
}


@register_object("bicycle", footprint=1.0)
def build_bicycle(rng, ctx=None) -> Built:
    root = bl.empty("bicycle", (0, 0, 0))
    names = list(BIKE_TYPES)
    w = np.array([BIKE_TYPES[n][0] for n in names])
    kind = names[rng.choice(len(names), p=w / w.sum())]
    _, wheel, tyre, tube, (bdx, bdz), lean_rng, acc = BIKE_TYPES[kind]
    k = float(rng.uniform(0.92, 1.08))
    r = wheel * k
    frame = bl.principled("frame", _vary(bl.pick(rng, BIKE_FRAME), rng), rough=0.3, metal=0.4, coat=0.5)
    rubber = bl.principled("tyre", (0.02, 0.02, 0.02), rough=0.8)
    steel = bl.principled("steel", (0.6, 0.6, 0.62), rough=0.25, metal=1.0)
    black = bl.principled("saddle", (0.03, 0.03, 0.03), rough=0.5)

    wb = 0.52 * k * (1.45 if kind == "cargo" else 1.0)  # demi-empattement
    rear, front = Vector((-0.52 * k, 0, r)), Vector((-0.52 * k + 2 * wb, 0, r))
    bb = Vector((-0.05 * k, 0, 0.3 * k))
    seat_top = Vector((-0.2 * k, 0, 0.84 * k))
    head_top, head_bot = Vector((0.38 * k, 0, 0.92 * k)), Vector((0.42 * k, 0, 0.74 * k))
    if kind == "cargo":
        head_top, head_bot = head_top + Vector((2 * wb - 1.04 * k, 0, 0)), head_bot + Vector((2 * wb - 1.04 * k, 0, 0))
    for c in (rear, front):
        bl.torus(r, tyre, c, (np.pi / 2, 0, 0), rubber, root)
        bl.torus(r * 0.93, 0.008, c, (np.pi / 2, 0, 0), steel, root)  # jante
        bl.cylinder(0.03, 0.06, c, (np.pi / 2, 0, 0), steel, root)
        for a in np.linspace(0, np.pi, 6 if kind != "road" else 8, endpoint=False):  # rayons
            d = Vector((np.cos(a), 0, np.sin(a))) * r * 0.92
            bl.tube(c - d, c + d, 0.003, steel, root, verts=4)
    rt = 0.018 if kind != "mtb" else 0.025
    if tube == "step":  # cadre ouvert (vélo de ville) : tube bas incurvé, pas de tube horizontal
        low = Vector((0.1 * k, 0, 0.45 * k))
        tubes = ((bb, seat_top), (bb, low), (low, head_bot), (bb, rear), (seat_top, rear), (head_bot, front),
                 (head_top, head_bot))
    elif tube == "sloped":  # VTT : tube supérieur plongeant
        mid = seat_top + Vector((0.02, 0, -0.06 * k))
        tubes = ((bb, seat_top), (mid, head_top), (bb, head_bot), (bb, rear), (seat_top, rear),
                 (head_bot, front), (head_top, head_bot))
    else:
        tubes = ((bb, seat_top), (seat_top, head_top), (bb, head_bot), (bb, rear), (seat_top, rear),
                 (head_bot, front), (head_top, head_bot))
    for a, b in tubes:
        bl.tube(a, b, rt, frame, root)
    saddle = seat_top + Vector((-0.02, 0, (0.08 if kind != "road" else 0.12) * k))
    bl.tube(seat_top, saddle, 0.013, steel, root)
    bl.box((0.25, 0.12 if kind != "city" else 0.17, 0.05), saddle + Vector((0, 0, 0.02)), black, root, bevel=0.02)
    bar = head_top + Vector((bdx, 0, bdz * k))
    bl.tube(head_top, bar, 0.014, steel, root)
    if kind == "road":  # cintre : crochets vers le bas
        for sy in (-0.2, 0.2):
            bl.tube(bar + Vector((0, sy, 0)), bar + Vector((0.08, sy, -0.12)), 0.012, black, root)
        bl.tube(bar + Vector((0, -0.2, 0)), bar + Vector((0, 0.2, 0)), 0.012, black, root)
    else:
        half = 0.24 if kind != "mtb" else 0.34
        bl.tube(bar + Vector((-0.03 if kind == "city" else 0, -half, 0)), bar + Vector((0.02, 0, 0)), 0.012, black, root)
        bl.tube(bar + Vector((-0.03 if kind == "city" else 0, half, 0)), bar + Vector((0.02, 0, 0)), 0.012, black, root)
    # Accessoires : changent fortement la silhouette en basse résolution
    if rng.random() < acc.get("fenders", 0.0):
        for c in (rear, front):
            for a0 in np.linspace(0.15, 0.85, 4):
                p0 = c + Vector((np.cos(np.pi * a0), 0, np.sin(np.pi * a0))) * (r + 0.04)
                p1 = c + Vector((np.cos(np.pi * (a0 + 0.175)), 0, np.sin(np.pi * (a0 + 0.175)))) * (r + 0.04)
                bl.tube(p0, p1, 0.02, frame if rng.random() < 0.5 else black, root, verts=6)
    if rng.random() < acc.get("rack", 0.0):
        top = rear + Vector((0.05, 0, r + 0.06))
        bl.box((0.4, 0.14, 0.02), top, steel, root)
        bl.tube(top + Vector((-0.15, 0, 0)), rear, 0.008, steel, root)
        if rng.random() < 0.4:  # sacoche
            bl.box((0.32, 0.12, 0.26), top + Vector((0, 0.13, -0.14)), mt.fabric(rng, _vary(bl.pick(rng, CLOTH_TOP), rng)),
                   root, bevel=0.03)
    if rng.random() < acc.get("basket", 0.0):
        bl.box((0.32, 0.3, 0.22), bar + Vector((0.18, 0, -0.12)), mt.fabric(rng, (0.25, 0.2, 0.12)), root, bevel=0.02)
    if rng.random() < acc.get("chainguard", 0.0):
        bl.box((0.42, 0.02, 0.1), (bb + rear) / 2 + Vector((0, 0.09, 0.02)), frame, root, bevel=0.02)
    if acc.get("box"):  # vélo cargo : caisse devant
        bl.box((0.7 * k, 0.55, 0.42), Vector((0.42 * k + 0.35 * k, 0, r + 0.3)), mt.fabric(rng, (0.3, 0.22, 0.14)),
               root, bevel=0.03)
    phase = float(rng.uniform(0, 2 * np.pi))
    crank = 0.17 * k
    for ph, sy in ((phase, 0.12), (phase + np.pi, -0.12)):  # manivelles
        bl.tube(bb, bb + Vector((np.cos(ph) * crank, sy, np.sin(ph) * crank)), 0.01, steel, root)
    ctx = {**(ctx or {}), "lean": lean_rng}

    built = Built(root, meta={"saddle": saddle, "bar": bar, "bb": bb, "crank": crank, "phase": phase,
                              "lean": ctx["lean"], "kind": kind})
    if rng.random() < ctx.get("rider_probability", 0.6):
        rider_fn = ctx.get("rider_fn")  # cycliste réaliste (scan riggé) fourni par le moteur, sinon procédural
        rider = rider_fn(root, built.meta) if rider_fn else None
        built.extra.append(("person", rider or mount_rider(rng, root, saddle, bar, bb, crank, phase, ctx["lean"])))
    return built


def mount_rider(rng, root, saddle: Vector, bar: Vector, bb: Vector, crank: float, phase: float | None = None,
                lean_range=(0.15, 0.45)):
    """Cycliste assis sur un vélo orienté vers +X (repère local de `root`) ; renvoie la racine du cycliste.

    Sert pour le vélo procédural et pour les vrais modèles (selle et guidon repérés dans le maillage).
    """
    phase = float(rng.uniform(0, 2 * np.pi)) if phase is None else phase
    pedals = {s: bb + Vector((np.cos(ph) * crank, 0.12 if s == "l" else -0.12, np.sin(ph) * crank))
              for s, ph in (("l", phase), ("r", phase + np.pi))}
    lean = float(rng.uniform(*lean_range))

    def joints(H):
        hip = saddle + Vector((0, 0, 0.1))
        sh = hip + Vector((0.38 * H / 1.75 * np.sin(0.4 + lean), 0, 0.5 * H / 1.75 * np.cos(lean)))
        j = {"head": tuple(sh + Vector((0.12, 0, 0.2 * H / 1.75)))}
        for s, sg in (("l", 1), ("r", -1)):
            hp = hip + Vector((0, 0.09 * sg, 0))
            ft = pedals[s] + Vector((0, 0, 0.04))
            mid = (hp + ft) / 2
            j[f"hip_{s}"], j[f"foot_{s}"] = tuple(hp), tuple(ft)
            j[f"knee_{s}"] = tuple(mid + Vector((0.18, 0, 0.1)))
            shs = sh + Vector((0, 0.19 * sg * H / 1.75, 0))
            hand = bar + Vector((0, 0.22 * sg, 0))
            j[f"shoulder_{s}"], j[f"hand_{s}"] = tuple(shs), tuple(hand)
            j[f"elbow_{s}"] = tuple((shs + hand) / 2 + Vector((0, 0.03 * sg, -0.06)))
        return j

    rider = build_person(rng, joints=joints, parent=root).root
    if rng.random() < 0.4:  # casque
        bpy.context.view_layer.update()  # positions monde à jour (les primitives ne déclenchent plus de mise à jour)
        hd = max((o for o in bl.meshes_under(rider)), key=lambda o: o.matrix_world.translation.z, default=None)
        if hd is not None:
            c = hd.matrix_world.translation
            bl.sphere(0.135, c + Vector((0, 0, 0.04)), bl.principled("helmet", _vary(bl.pick(rng, BIKE_FRAME), rng), 0.3),
                      rider, scale=(1.15, 0.9, 0.75))
    return rider


# ---------------------------------------------------------------------------
# Voiture (berline, citadine, SUV, utilitaire)
# ---------------------------------------------------------------------------

CAR_TYPES = {  # longueur, largeur, hauteur, part de cabine, recul de cabine
    "sedan": ((4.4, 4.9), (1.75, 1.85), (1.40, 1.50), 0.48, -0.05),
    "hatch": ((3.8, 4.3), (1.68, 1.80), (1.42, 1.55), 0.55, -0.12),
    "suv": ((4.3, 4.8), (1.80, 1.95), (1.62, 1.80), 0.58, -0.08),
    "van": ((4.8, 5.4), (1.90, 2.05), (1.90, 2.30), 0.80, -0.05),
}


@register_object("car", footprint=2.6)
def build_car(rng, ctx=None) -> Built:
    root = bl.empty("car", (0, 0, 0))
    kind = bl.pick(rng, {"sedan": 3, "hatch": 3, "suv": 2.5, "van": 1})
    (l0, l1), (w0, w1), (h0, h1), cab, off = CAR_TYPES[kind]
    L, W, H = rng.uniform(l0, l1), rng.uniform(w0, w1), rng.uniform(h0, h1)
    paint_col = _vary(bl.pick(rng, CAR_PAINT), rng, 0.05)
    paint = mt.car_paint(rng, paint_col)
    glass = bl.principled("glass", (0.008, 0.01, 0.012), rough=0.03, metal=0.0)
    rubber = bl.principled("tyre", (0.02, 0.02, 0.02), rough=0.85)
    rim = bl.principled("rim", (0.5, 0.5, 0.52), rough=0.3, metal=1.0)
    plastic = bl.principled("trim", (0.03, 0.03, 0.03), rough=0.6)
    head = bl.principled("headlight", (1.0, 0.95, 0.85), emission=float(rng.uniform(0, 3)))
    tail = bl.principled("taillight", (0.8, 0.02, 0.02), rough=0.2, emission=float(rng.uniform(0, 2)))

    clear, wr = 0.16, 0.32
    body_h = (0.55 if kind != "van" else 0.5) * H
    body = bl.box((L, W, body_h), (0, 0, clear + body_h / 2), paint, root, bevel=0.14)
    # Capot et coffre plongeants : on abaisse les arêtes supérieures avant/arrière
    for v in body.data.vertices:
        if v.co.z > 0 and abs(v.co.x) > L * 0.3:
            v.co.z -= body_h * 0.18 * (abs(v.co.x) - L * 0.3) / (L * 0.2)
    body.modifiers.new("subd", "SUBSURF").levels = 1
    cab_h = H - clear - body_h
    cl = L * cab
    c = bl.box((cl, W * 0.86, cab_h), (L * off, 0, clear + body_h + cab_h / 2 - 0.02), glass, root, bevel=0.1)
    # Pente du pare-brise : on rétrécit le haut de la cabine
    for v in c.data.vertices:
        if v.co.z > 0:
            v.co.x *= 0.78 if kind != "van" else 0.92
            v.co.y *= 0.92
    roof = bl.box((cl * 0.74, W * 0.8, 0.05), (L * off, 0, H - 0.02), paint, root, bevel=0.02)
    plate = bl.principled("plate", (0.85, 0.85, 0.8) if rng.random() < 0.7 else (0.85, 0.7, 0.05), rough=0.4)
    for sx in (-1, 1):
        bl.box((0.02, 0.5, 0.11), (sx * (L / 2 + 0.03), 0, clear + 0.22), plate, root)  # plaques
    bl.box((0.03, W * 0.45, 0.14), (L / 2 + 0.01, 0, clear + body_h * 0.55), plastic, root)  # calandre
    bl.box((L * 0.7, 0.02, 0.12), (0, W / 2 + 0.005, clear + 0.08), plastic, root)  # bas de caisse
    bl.box((L * 0.7, 0.02, 0.12), (0, -W / 2 - 0.005, clear + 0.08), plastic, root)
    if kind == "van":
        roof.scale = (1.2, 1.0, 1.0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            p = (sx * L * 0.34, sy * (W / 2 - 0.1), wr)
            bl.cylinder(wr, 0.22, p, (np.pi / 2, 0, 0), rubber, root, verts=16)
            bl.cylinder(wr * 0.62, 0.23, p, (np.pi / 2, 0, 0), rim, root, verts=12)
        bl.box((0.08, W * 0.9, 0.18), (sx * L / 2, 0, clear + 0.12), plastic, root, bevel=0.03)  # pare-chocs
        bl.box((0.12, 0.05, 0.03), (L * 0.15, sx * W / 2, clear + body_h * 0.85), plastic, root)  # poignées
    for sy in (-1, 1):
        bl.box((0.04, 0.32, 0.1), (L / 2 - 0.02, sy * W * 0.33, clear + body_h * 0.72), head, root)
        bl.box((0.04, 0.28, 0.1), (-L / 2 + 0.02, sy * W * 0.35, clear + body_h * 0.75), tail, root)
        bl.box((0.12, 0.04, 0.08), (L * off + cl * 0.42, sy * (W / 2 + 0.06), clear + body_h + 0.05), paint, root)
    return Built(root)


# ---------------------------------------------------------------------------
# Trottinette électrique (+ conducteur debout) : négatif difficile pour un détecteur de vélos
# ---------------------------------------------------------------------------

@register_object("scooter", footprint=0.6)
def build_scooter(rng, ctx=None) -> Built:
    root = bl.empty("scooter", (0, 0, 0))
    k = float(rng.uniform(0.92, 1.08))
    r = 0.1 * k
    body = bl.principled("scooter_body", _vary(bl.pick(rng, BIKE_FRAME), rng), rough=0.35, metal=0.3)
    rubber = bl.principled("tyre", (0.02, 0.02, 0.02), rough=0.8)
    dark = bl.principled("deck", (0.04, 0.04, 0.045), rough=0.7)
    rear, front = Vector((-0.42 * k, 0, r)), Vector((0.42 * k, 0, r))
    for c in (rear, front):
        bl.torus(r, 0.028, c, (np.pi / 2, 0, 0), rubber, root)
        bl.cylinder(r * 0.6, 0.05, c, (np.pi / 2, 0, 0), body, root)
    deck_z = 0.12 * k
    bl.box((0.62 * k, 0.15, 0.05), Vector((-0.02, 0, deck_z)), dark, root, bevel=0.015)
    stem_bot, stem_top = front + Vector((-0.04, 0, 0.05)), Vector((0.32 * k, 0, 1.05 * k))
    bl.tube(stem_bot, stem_top, 0.022, body, root)
    bl.tube(stem_top + Vector((0, -0.23, 0)), stem_top + Vector((0, 0.23, 0)), 0.014, dark, root)
    bl.tube(rear + Vector((0, 0, 0.03)), Vector((-0.3 * k, 0, deck_z + 0.03)), 0.015, body, root)  # garde-boue
    built = Built(root, meta={"bar": stem_top + Vector((-0.02, 0, 0)), "lean": (0.0, 0.12),
                              "stand": {"deck_z": deck_z + 0.025, "hip_x": -0.06}})
    rider_fn = (ctx or {}).get("rider_fn")
    if rng.random() < (ctx or {}).get("rider_probability", 1.0) and rider_fn:
        rider = rider_fn(root, built.meta)  # vrai scan debout sur le plateau
        if rider is not None:
            built.extra.append(("person", rider))
            return built
    if rng.random() < (ctx or {}).get("rider_probability", 1.0):
        stagger = float(rng.uniform(0.08, 0.18))

        def joints(H, top=stem_top, deck=deck_z + 0.03):
            j = {}
            hip_z, sh_z = deck + 0.5 * H, deck + 0.8 * H
            lean = float(rng.uniform(0.0, 0.08)) * H
            for s, sg, dx in (("l", 1, stagger), ("r", -1, -stagger)):
                j[f"foot_{s}"] = (-0.05 + dx, 0.06 * sg, deck)
                j[f"hip_{s}"] = (-0.08, 0.09 * sg * H / 1.75, hip_z)
                j[f"knee_{s}"] = ((-0.05 + dx - 0.08) / 2 + 0.03, 0.08 * sg, deck + 0.27 * H)
                j[f"shoulder_{s}"] = (-0.06 + lean, 0.19 * sg * H / 1.75, sh_z)
                hand = top + Vector((0, 0.2 * sg, 0))
                j[f"hand_{s}"] = tuple(hand)
                j[f"elbow_{s}"] = tuple((Vector(j[f"shoulder_{s}"]) + hand) / 2 + Vector((-0.05, 0.03 * sg, -0.08)))
            j["head"] = (-0.04 + lean, 0, deck + 0.93 * H)
            return j

        rider = build_person(rng, joints=joints, parent=root).root
        built.extra.append(("person", rider))
    return built
