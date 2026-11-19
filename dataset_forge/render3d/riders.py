"""Cyclistes réalistes : vrais scans de personnes riggés, posés sur le vélo par cinématique inverse.

Les scans « debout » ne peuvent pas s'asseoir ; les scans riggés (squelette Renderpeople ou Mixamo)
si. Pour chaque cycliste :
1. repérage des os (cuisse, tibia, pied, bras, avant-bras, main, bassin) quel que soit le nommage ;
2. orientation du scan dans le sens du vélo (d'après les hanches) ;
3. mise à l'échelle sur la longueur de jambe nécessaire (bassin sur la selle, pied à la pédale basse) ;
4. bassin posé sur la selle, buste penché selon le type de vélo ;
5. IK : pieds sur les pédales, mains au guidon, cibles de genou (devant) et de coude (derrière, dehors).
"""
from __future__ import annotations

import math
import re

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import bl

_SIDE = {"l": (r"left", r"(^|[_.:\s])l($|[_.:\s\d])"), "r": (r"right", r"(^|[_.:\s])r($|[_.:\s\d])")}
_KIND = {
    "thigh": (r"upleg|upperleg|thigh", r"twist|end"),
    "shin": (r"lowerleg|calf|shin|(?<!up)leg", r"twist|end|upleg|upper"),
    "foot": (r"foot", r"end|toe"),
    "upperarm": (r"upperarm|(?<!fore)arm", r"twist|fore|lower|end"),
    "forearm": (r"forearm|lowerarm", r"twist|end"),
    "hand": (r"hand", r"thumb|index|middle|ring|pinky|finger|end"),
}


def find_rig(arm) -> dict | None:
    """Os utiles d'un squelette (Renderpeople, Mixamo...) ; None si incomplet."""
    names = [b.name for b in arm.data.bones]
    out = {}
    for side, (word, short) in _SIDE.items():
        for kind, (inc, exc) in _KIND.items():
            cands = []
            for n in names:
                low = n.lower().split(":")[-1]
                if not (re.search(word, low) or re.search(short, low)):
                    continue
                if re.search(inc, low) and not re.search(exc, low):
                    cands.append(n)
            if not cands:
                return None
            out[f"{kind}_{side}"] = min(cands, key=len)
    hips = [n for n in names if re.search(r"hips|pelvis", n.lower())]
    out["hips"] = min(hips, key=len) if hips else arm.data.bones[out["thigh_l"]].parent.name
    out["spine"] = [n for n in names if "spine" in n.lower() and "twist" not in n.lower()]
    return out


def _bone_world(arm, name, tail=False):
    b = arm.pose.bones[name]
    return arm.matrix_world @ (b.tail if tail else b.head)


_POLES: dict = {}  # angles de pôle retenus par squelette (clé : id de l'asset), réutilisés d'une image à l'autre


def pose_rider(objs, rig: dict, root, saddle: Vector, bar: Vector, bb: Vector, crank: float,
               phase: float, lean: float, rng, key: str | None = None):
    """Pose un scan riggé importé (`objs`) sur un vélo orienté vers +X dans le repère de `root`.

    Renvoie (racine du cycliste, cibles IK créées, écart max entre membres et cibles en m).
    """
    if isinstance(lean, (tuple, list)):  # plage (min, max) selon le type de vélo
        lean = float(rng.uniform(*lean))
    lean = 0.55 * lean  # le buste du scan part de la verticale : inclinaison plus douce que le modèle procédural
    arm = next(o for o in objs if o.type == "ARMATURE")
    if arm.animation_data:  # scans « Animated » : on retire le cycle de marche
        arm.animation_data_clear()
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    zs = [(o.matrix_world @ Vector(c)).z for o in objs if o.type == "MESH" for c in o.bound_box]
    rest_h = (max(zs) - min(zs)) if zs else 0.0  # taille debout (T-pose) dans les unités du scan
    top = [o for o in objs if o.parent is None]
    holder = bl.empty("rider_scan")
    for o in top:
        o.parent = holder
    bpy.context.view_layer.update()

    # 1. Orientation : avant = gauche × verticale (gauche = hanche droite -> hanche gauche), vers +X.
    #    Plus fiable que l'os du pied, dont le sens varie selon les squelettes.
    left = _bone_world(arm, rig["thigh_l"]) - _bone_world(arm, rig["thigh_r"])
    fwd = left.cross(Vector((0, 0, 1)))
    fwd.z = 0
    if fwd.length < 1e-6:
        fwd = Vector((0, -1, 0))  # glTF : face vers -Y
    holder.rotation_euler[2] = -math.atan2(fwd.y, fwd.x)
    bpy.context.view_layer.update()

    # 2. Échelle : jambe (bassin -> cheville) = distance selle -> pédale basse, avec un genou un peu plié
    hip = _bone_world(arm, rig["thigh_l"])
    ankle = _bone_world(arm, rig["foot_l"])
    leg = (hip - ankle).length
    low_pedal = bb + Vector((0, 0, -crank))
    need = ((saddle + Vector((0, 0, 0.06))) - low_pedal).length * 1.1
    k = float(np.clip(need / max(leg, 1e-3), 0.002, 200.0))
    holder.scale = (k, k, k)
    bpy.context.view_layer.update()

    # 3. Bassin sur la selle, buste penché (rotation autour de l'axe des hanches)
    hips_c = (_bone_world(arm, rig["thigh_l"]) + _bone_world(arm, rig["thigh_r"])) / 2
    seat = saddle + Vector((-0.03, 0, 0.07))
    holder.location += seat - hips_c
    bpy.context.view_layer.update()
    hips_c = (_bone_world(arm, rig["thigh_l"]) + _bone_world(arm, rig["thigh_r"])) / 2
    rot = Matrix.Translation(hips_c) @ Matrix.Rotation(lean, 4, "Y") @ Matrix.Translation(-hips_c)
    holder.matrix_world = rot @ holder.matrix_world
    bpy.context.view_layer.update()
    holder.parent = root
    holder.matrix_parent_inverse = root.matrix_world.inverted()

    # 4. IK : cibles (pédales, guidon) et pôles (genoux devant, coudes derrière / dehors)
    empties = []

    def target(name, loc):
        e = bl.empty(name, loc)
        e.parent = root
        e.matrix_parent_inverse = root.matrix_world.inverted()
        empties.append(e)
        return e

    poles = _POLES.get(key, {}) if key else {}

    for s, sg, ph in (("l", 1, phase), ("r", -1, phase + math.pi)):
        pedal = bb + Vector((math.cos(ph) * crank, 0.13 * sg, math.sin(ph) * crank + 0.03))
        hipw = _bone_world(arm, rig[f"thigh_{s}"])
        knee_pole = target(f"knee_{s}", (hipw + pedal) / 2 + Vector((0.6, 0.05 * sg, 0.2)))
        c = arm.pose.bones[rig[f"shin_{s}"]].constraints.new("IK")
        c.target, c.pole_target, c.chain_count = target(f"pedal_{s}", pedal), knee_pole, 2
        if f"shin_{s}" in poles:
            c.pole_angle = poles[f"shin_{s}"]
        else:
            _best_pole(arm, c, rig[f"shin_{s}"], lambda knee: knee.x)  # genou le plus en avant
            poles[f"shin_{s}"] = c.pole_angle
        grip = bar + Vector((0, 0.22 * sg, 0))
        shw = _bone_world(arm, rig[f"upperarm_{s}"])
        elbow_pole = target(f"elbow_{s}", (shw + grip) / 2 + Vector((-0.4, 0.35 * sg, -0.25)))
        c = arm.pose.bones[rig[f"forearm_{s}"]].constraints.new("IK")
        c.target, c.pole_target, c.chain_count = target(f"grip_{s}", grip), elbow_pole, 2
        if f"forearm_{s}" in poles:
            c.pole_angle = poles[f"forearm_{s}"]
        else:
            _best_pole(arm, c, rig[f"forearm_{s}"], lambda elbow: -elbow.z - 0.5 * elbow.x)  # coude bas, en arrière
            poles[f"forearm_{s}"] = c.pole_angle
    if key:
        _POLES[key] = poles
    bpy.context.view_layer.update()
    _fit(arm, rig, holder)
    miss = _miss(arm, rig, ["shin", "forearm"])
    # Contrôles de vraisemblance : taille debout, genoux au-dessus des chevilles et devant les hanches
    height = rest_h * holder.matrix_world.to_scale().x
    if not 1.45 <= height <= 2.0:
        miss = max(miss, 1.0)
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    hips_x = ((ev.matrix_world @ ev.pose.bones[rig["thigh_l"]].head).x + (ev.matrix_world @ ev.pose.bones[rig["thigh_r"]].head).x) / 2
    for s in ("l", "r"):
        knee = ev.matrix_world @ ev.pose.bones[rig[f"shin_{s}"]].head
        ankle = ev.matrix_world @ ev.pose.bones[rig[f"shin_{s}"]].tail
        if knee.z < ankle.z + 0.12 or knee.x < hips_x - 0.05:
            miss = max(miss, 1.0)
    return holder, empties, miss


def _miss(arm, rig, kinds) -> float:
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    out = 0.0
    for k in kinds:
        for s in ("l", "r"):
            pb = ev.pose.bones[rig[f"{k}_{s}"]]
            tgt = arm.pose.bones[rig[f"{k}_{s}"]].constraints[0].target.matrix_world.translation
            out = max(out, ((ev.matrix_world @ pb.tail) - tgt).length)
    return out


def _fit(arm, rig, holder, tol: float = 0.03):
    """Ajuste le cycliste tant que l'IK n'atteint pas ses cibles (sinon il tend les membres tout droits) :
    jambes trop courtes -> on agrandit autour des hanches ; bras trop courts -> on penche le buste."""
    def hips():
        return (_bone_world(arm, rig["thigh_l"]) + _bone_world(arm, rig["thigh_r"])) / 2

    for _ in range(6):  # jambes
        m = _miss(arm, rig, ["shin"])
        if m <= tol:
            break
        c = hips()
        f = 1.0 + 1.1 * m
        holder.matrix_world = Matrix.Translation(c) @ Matrix.Scale(f, 4) @ Matrix.Translation(-c) @ holder.matrix_world
        bpy.context.view_layer.update()
    total = 0.0
    while total < math.radians(45):  # bras : buste penché pas à pas
        if _miss(arm, rig, ["forearm"]) <= tol:
            break
        c = hips()
        step = math.radians(4)
        holder.matrix_world = Matrix.Translation(c) @ Matrix.Rotation(step, 4, "Y") @ Matrix.Translation(-c) @ holder.matrix_world
        total += step
        bpy.context.view_layer.update()


def _best_pole(arm, con, bone: str, score):
    """Angle de pôle selon le squelette (axes des os propres à chaque rig) : on garde l'angle qui place
    l'articulation (tête de `bone` : genou ou coude) le mieux selon `score`, cible atteinte."""
    res = []
    for deg in (-180, -135, -90, -45, 0, 45, 90, 135):
        con.pole_angle = math.radians(deg)
        bpy.context.view_layer.update()
        ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
        pb = ev.pose.bones[bone]
        joint, tip = ev.matrix_world @ pb.head, ev.matrix_world @ pb.tail
        res.append(((tip - con.target.matrix_world.translation).length, score(joint), deg))
    # D'abord atteindre la cible (pédale, poignée), ensuite la meilleure flexion
    reach = min(r[0] for r in res)
    ok = [r for r in res if r[0] <= reach + 0.02]
    best = (0.0, max(ok, key=lambda r: r[1])[2])
    con.pole_angle = math.radians(best[1])
