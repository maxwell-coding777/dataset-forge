"""Cyclistes réalistes : vrais scans de personnes riggés, posés sur le vélo par cinématique inverse.

Les scans « debout » ne peuvent pas s'asseoir ; les scans riggés (squelette Renderpeople ou Mixamo)
si. Pour chaque cycliste :
1. repérage des os (cuisse, tibia, pied, bras, avant-bras, main, bassin) quel que soit le nommage ;
2. orientation du scan dans le sens du vélo (d'après les hanches) ;
3. mise à l'échelle sur la longueur de jambe nécessaire (bassin sur la selle, pied à la pédale basse) ;
4. bassin posé sur la selle, buste penché selon le type de vélo ;
5. pose analytique de chaque membre (deux segments) : genou vers l'avant et le haut, coude vers le bas,
   l'arrière et l'extérieur ; chaque os est orienté en espace monde vers l'articulation suivante, donc
   indépendamment des axes propres au squelette ; pieds à plat sur les pédales, tête redressée.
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
    heads = [n for n in names if re.search(r"head", n.lower()) and not re.search(r"end|top", n.lower())]
    out["head"] = min(heads, key=len) if heads else None
    necks = [n for n in names if "neck" in n.lower()]
    out["neck"] = min(necks, key=len) if necks else None
    hips = [n for n in names if re.search(r"hips|pelvis", n.lower())]
    out["hips"] = min(hips, key=len) if hips else arm.data.bones[out["thigh_l"]].parent.name
    out["spine"] = [n for n in names if "spine" in n.lower() and "twist" not in n.lower()]
    return out


def _bone_world(arm, name, tail=False):
    b = arm.pose.bones[name]
    return arm.matrix_world @ (b.tail if tail else b.head)


def _joints(rig, limb: str, s: str):
    """(os haut, os bas, os extrémité) d'un membre : les articulations sont les TÊTES de ces os
    (hanche, genou, cheville / épaule, coude, poignet). Les os de certains squelettes ne vont pas
    jusqu'à l'articulation suivante (os de torsion) : on ne se fie jamais à leur longueur."""
    return ((rig[f"thigh_{s}"], rig[f"shin_{s}"], rig[f"foot_{s}"]) if limb == "leg"
            else (rig[f"upperarm_{s}"], rig[f"forearm_{s}"], rig[f"hand_{s}"]))


def _span(arm, a: str, b: str) -> float:
    return (_bone_world(arm, b) - _bone_world(arm, a)).length


def _aim(arm, name, direction: Vector, ref: str | None = None):
    """Tourne l'os `name` autour de sa tête pour que le vecteur tête -> `ref` (tête d'un os enfant ; à défaut
    la queue de l'os) pointe selon `direction` (espace monde). Indépendant des axes propres au squelette."""
    pb = arm.pose.bones[name]
    inv = arm.matrix_world.inverted()
    want = (inv.to_3x3() @ direction)
    ref_pt = arm.pose.bones[ref].head if ref else pb.tail
    cur = ref_pt - pb.head
    if cur.length < 1e-9 or want.length < 1e-9:
        return
    rot = cur.normalized().rotation_difference(want.normalized()).to_matrix().to_4x4()
    h = pb.head.copy()
    pb.matrix = Matrix.Translation(h) @ rot @ Matrix.Translation(-h) @ pb.matrix
    bpy.context.view_layer.update()


def _rotate(arm, name, axis_world: Vector, angle: float):
    """Tourne l'os `name` autour de sa tête, d'un angle donné autour d'un axe en espace monde."""
    pb = arm.pose.bones[name]
    axis = (arm.matrix_world.inverted().to_3x3() @ axis_world).normalized()
    h = pb.head.copy()
    pb.matrix = Matrix.Translation(h) @ Matrix.Rotation(angle, 4, axis) @ Matrix.Translation(-h) @ pb.matrix
    bpy.context.view_layer.update()


_FINGERS = ("thumb", "index", "middle", "ring", "pinky", "little")


def _finger_chains(arm, hand: str) -> dict:
    """Chaînes de phalanges sous l'os de la main : {doigt: [os de la base vers le bout]}."""
    out = {}
    for c in arm.pose.bones[hand].children:
        f = next((f for f in _FINGERS if f in c.name.lower()), None)
        if f is None:
            continue
        chain, b = [], c
        while b is not None:
            chain.append(b.name)
            kids = [k for k in b.children if f in k.name.lower()]
            b = kids[0] if kids else None
        out[f] = chain
    return out


def _palm_normal(arm, rig, s: str, chains: dict) -> Vector | None:
    """Normale de la paume (vers l'intérieur de la main), en espace monde, par la chiralité de la main :
    avec a = axe poignet -> articulations des doigts et t = direction du pouce (perpendiculaire à a),
    paume = a x t pour la main gauche, t x a pour la droite. Vrai en T-pose (paumes vers le sol, Mixamo),
    en A-pose (paumes vers les cuisses, Renderpeople) comme dans toute autre posture."""
    hand = rig[f"hand_{s}"]
    fingers = [c for f, c in chains.items() if f != "thumb"]
    if not chains.get("thumb") or not fingers:
        return None
    h = _bone_world(arm, hand)
    knuckles = sum((_bone_world(arm, c[0]) for c in fingers), Vector()) / len(fingers)
    a = (knuckles - h).normalized()
    th = chains["thumb"]
    t = (_bone_world(arm, th[0], tail=True) + _bone_world(arm, th[-1], tail=True)) / 2 - h
    t = t - a * t.dot(a)
    if t.length < 1e-9:
        return None
    n = a.cross(t.normalized())
    return (n if s == "l" else -n).normalized()


def _grip_hand(arm, rig, s: str, sg: int, fwd_w: Vector, up_w: Vector, side_w: Vector, curl: bool = True):
    """Main posée sur la poignée : orientée vers l'avant et un peu vers le bas, PAUME VERS LE BAS (normale
    de la paume, déduite du pouce, tournée vers le sol). Sans phalanges : orientation seule."""
    hand = rig[f"hand_{s}"]
    chains = _finger_chains(arm, hand)
    mid = chains.get("middle") or chains.get("index")
    _aim(arm, hand, fwd_w - up_w * 0.35, ref=mid[0] if mid else None)
    n = _palm_normal(arm, rig, s, chains)
    if n is not None:
        h0 = _bone_world(arm, hand)
        axis = ((_bone_world(arm, mid[0]) if mid else _bone_world(arm, hand, tail=True)) - h0).normalized()
        cur = (n - axis * n.dot(axis)).normalized()
        want = -up_w + side_w * sg * 0.25  # paume vers le sol, légèrement vers l'intérieur
        want = (want - axis * want.dot(axis)).normalized()
        _rotate(arm, hand, axis, math.atan2(axis.dot(cur.cross(want)), cur.dot(want)))
    if curl:
        _curl(arm, rig, s, up_w)


def _curl(arm, rig, s: str, up_w: Vector):
    """Doigts refermés en prise souple : chaque phalange tourne autour de l'axe transversal de la main, dans
    le sens qui rapproche le bout du doigt de la paume (normale de la paume, déduite du pouce)."""
    hand = rig[f"hand_{s}"]
    chains = _finger_chains(arm, hand)
    n = _palm_normal(arm, rig, s, chains)
    fingers = [c for f, c in chains.items() if f != "thumb"]
    if n is None or len(fingers) < 2:
        return
    across = (_bone_world(arm, fingers[-1][0]) - _bone_world(arm, fingers[0][0])).normalized()
    for f, chain in chains.items():
        degs = (15,) if f == "thumb" else (30, 45, 35)
        for name, deg in zip(chain, degs):
            before = _bone_world(arm, chain[-1], tail=True).dot(n)
            _rotate(arm, name, across, math.radians(deg))
            if _bone_world(arm, chain[-1], tail=True).dot(n) < before:  # le bout s'éloigne de la paume : autre sens
                _rotate(arm, name, across, -2 * math.radians(deg))


def _grip_point(arm, rig, s: str) -> Vector:
    """Point de la main qui doit reposer sur la poignée : base des doigts (articulations des phalanges)."""
    hand = rig[f"hand_{s}"]
    chains = _finger_chains(arm, hand)
    bases = [_bone_world(arm, c[0]) for f, c in chains.items() if f != "thumb"]
    if not bases:
        return _bone_world(arm, hand, tail=True)
    h = _bone_world(arm, hand)
    knuckles = sum(bases, Vector()) / len(bases)
    return h + (knuckles - h) * 0.85


def _reset_hand(arm, rig, s: str):
    hand = rig[f"hand_{s}"]
    names = [hand] + [n for c in _finger_chains(arm, hand).values() for n in c]
    for n in names:
        arm.pose.bones[n].matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()


def _two_bone(arm, upper: str, lower: str, end: str, target: Vector, hint: Vector) -> float:
    """Pose analytique d'un membre à deux segments (articulations = têtes de `upper`, `lower`, `end`) :
    articulation du milieu dans le plan (racine, cible, `hint`), côté `hint`. Renvoie l'écart restant (m)."""
    root = _bone_world(arm, upper)
    la, lb = _span(arm, upper, lower), _span(arm, lower, end)
    to = target - root
    d = float(np.clip(to.length, abs(la - lb) + 1e-4, la + lb - 1e-4))
    u = to.normalized()
    v = hint - u * hint.dot(u)
    v = v.normalized() if v.length > 1e-6 else Vector((0, 0, 1)).cross(u).normalized()
    cos_a = float(np.clip((la * la + d * d - lb * lb) / (2 * la * d), -1.0, 1.0))
    joint = root + la * (cos_a * u + math.sqrt(max(0.0, 1 - cos_a * cos_a)) * v)
    _aim(arm, upper, joint - root, ref=lower)
    _aim(arm, lower, target - _bone_world(arm, lower), ref=end)
    return (_bone_world(arm, end) - target).length


def _reach(arm, rig, limb: str, s: str, target: Vector) -> float:
    a, b, c = _joints(rig, limb, s)
    return (target - _bone_world(arm, a)).length / (_span(arm, a, b) + _span(arm, b, c))


def pose_rider(objs, rig: dict, root, saddle: Vector, bar: Vector, bb: Vector, crank: float,
               phase: float, lean: float, rng, key: str | None = None, stand: dict | None = None):
    """Pose un scan riggé importé (`objs`) sur un vélo orienté vers +X dans le repère de `root`.

    Renvoie (racine du cycliste, objets auxiliaires créés, écart max entre membres et cibles en m ;
    1.0 si un contrôle de vraisemblance échoue)."""
    if isinstance(lean, (tuple, list)):  # plage (min, max) selon le type de vélo
        lean = float(rng.uniform(*lean))
    lean = 0.55 * lean
    arm = next(o for o in objs if o.type == "ARMATURE")
    if arm.animation_data:  # scans « Animated » : on retire le cycle de marche
        arm.animation_data_clear()
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
        for c in list(pb.constraints):
            pb.constraints.remove(c)
    bpy.context.view_layer.update()
    # Taille debout, mesurée sur le squelette (la boîte du maillage peut contenir autre chose que le corps) :
    # base du cou au-dessus des chevilles ≈ 0,82 x la taille
    top_b = rig.get("neck") or rig.get("head")
    ankles = (_bone_world(arm, rig["foot_l"]).z + _bone_world(arm, rig["foot_r"]).z) / 2
    rest_h = ((_bone_world(arm, top_b).z - ankles) / 0.82) if top_b else 0.0
    holder = bl.empty("rider_scan")
    for o in [o for o in objs if o.parent is None]:
        o.parent = holder
    bpy.context.view_layer.update()

    # 1. Orientation : avant = gauche × verticale (gauche = hanche droite -> hanche gauche), vers +X
    left = _bone_world(arm, rig["thigh_l"]) - _bone_world(arm, rig["thigh_r"])
    fwd = left.cross(Vector((0, 0, 1)))
    fwd.z = 0
    if fwd.length < 1e-6:
        fwd = Vector((0, -1, 0))
    holder.rotation_euler[2] = -math.atan2(fwd.y, fwd.x)
    bpy.context.view_layer.update()

    def hips():
        return (_bone_world(arm, rig["thigh_l"]) + _bone_world(arm, rig["thigh_r"])) / 2

    def transform(m):  # transformation monde appliquée au cycliste autour des hanches
        c = hips()
        holder.matrix_world = Matrix.Translation(c) @ m @ Matrix.Translation(-c) @ holder.matrix_world
        bpy.context.view_layer.update()

    # 2. Échelle initiale : jambe (hanche -> cheville) = selle -> pédale basse, genou un peu plié
    leg = _span(arm, rig["thigh_l"], rig["shin_l"]) + _span(arm, rig["shin_l"], rig["foot_l"])
    if stand:  # debout (trottinette) : taille réelle tirée, bassin au-dessus du plateau
        k = float(np.clip(float(rng.uniform(1.58, 1.88)) / max(rest_h, 1e-6), 1e-4, 1e4))
        saddle = Vector((stand["hip_x"], 0.0, stand["deck_z"] + leg * k * 0.97 - 0.08))
    else:
        low_pedal = bb + Vector((0, 0, -crank))
        need = ((saddle + Vector((0, 0, 0.06))) - low_pedal).length * 1.0
        k = float(np.clip(need / max(leg, 1e-6), 1e-4, 1e4))
    holder.scale = (k, k, k)
    bpy.context.view_layer.update()

    # 3. Bassin sur la selle, buste penché
    holder.location += saddle + Vector((-0.03, 0, 0.08)) - hips()
    bpy.context.view_layer.update()
    transform(Matrix.Rotation(lean, 4, "Y"))
    holder.parent = root
    holder.matrix_parent_inverse = root.matrix_world.inverted()

    w = root.matrix_world
    if stand:  # pieds sur le plateau, l'un devant l'autre
        st = float(rng.uniform(0.08, 0.2))
        pedals = {s: w @ Vector((stand["hip_x"] + dx, 0.06 * sg, stand["deck_z"] + 0.07))
                  for s, sg, dx in (("l", 1, st), ("r", -1, -st))}
    else:
        pedals = {s: w @ (bb + Vector((math.cos(ph) * crank, 0.12 * sg, math.sin(ph) * crank + 0.04)))
                  for s, sg, ph in (("l", 1, phase), ("r", -1, phase + math.pi))}
    grips = {s: w @ (bar + Vector((-0.02, 0.21 * sg, 0.01))) for s, sg in (("l", 1), ("r", -1))}
    bar_w = {s: g for s, g in grips.items()}  # point de la poignée (le poignet sera juste derrière et au-dessus)
    fwd_w = (w.to_3x3() @ Vector((1, 0, 0))).normalized()
    up_w = (w.to_3x3() @ Vector((0, 0, 1))).normalized()
    side_w = up_w.cross(fwd_w).normalized()  # vers la gauche du cycliste

    # 4. Ajustements calculés : jambes trop courtes -> on agrandit ; bras trop courts -> buste plus penché
    for _ in range(0 if stand else 4):
        reach = max(_reach(arm, rig, "leg", s, pedals[s]) for s in "lr")
        if reach <= 0.985:
            break
        transform(Matrix.Scale(reach / 0.98, 4))
    total = 0.0
    while total < math.radians(40):
        reach = max(_reach(arm, rig, "arm", s, grips[s]) for s in "lr")
        if reach <= 0.95:
            break
        step = math.radians(3)
        transform(Matrix.Rotation(step, 4, "Y"))  # vélo construit à l'origine, vers +X : +Y = pencher vers l'avant
        total += step

    # 5. Pose analytique des membres (parents d'abord : jambes, puis bras), pieds, tête
    miss = 0.0
    for s, sg in (("l", 1), ("r", -1)):
        knee_hint = (fwd_w * 1.0 + up_w * 0.35 + side_w * 0.08 * sg) if not stand else (fwd_w + side_w * 0.05 * sg)
        miss = max(miss, _two_bone(arm, *_joints(rig, "leg", s), pedals[s], knee_hint))
        _aim(arm, rig[f"foot_{s}"], fwd_w - up_w * 0.2)
    for s, sg in (("l", 1), ("r", -1)):
        elbow_hint = -fwd_w * 0.35 - up_w * 1.0 + side_w * 0.55 * sg
        # La base des doigts doit reposer SUR la poignée (rayon du guidon ~1,5 cm) : on place le poignet,
        # on oriente la main, on mesure où tombe ce point, puis on corrige le poignet (convergence en 3 passes)
        want = bar_w[s] + up_w * 0.018
        wrist = want - fwd_w * 0.07 + up_w * 0.03
        for _ in range(3):
            _reset_hand(arm, rig, s)
            m = _two_bone(arm, *_joints(rig, "arm", s), wrist, elbow_hint)
            _grip_hand(arm, rig, s, sg, fwd_w, up_w, side_w, curl=False)
            err = _grip_point(arm, rig, s) - want
            if err.length < 0.008:
                break
            wrist = wrist - err
        miss = max(miss, m)
        _curl(arm, rig, s, up_w)
    # Tête : on compense l'inclinaison du buste (cou 60 %, tête 35 %) pour garder le regard vers l'avant.
    # Rotation relative autour de l'axe des épaules : indépendante de l'orientation propre des os.
    tilt = lean + total
    for name, part in ((rig.get("neck"), 0.6), (rig.get("head"), 0.35)):
        if name:
            _rotate(arm, name, side_w, -tilt * part)  # axe = gauche du cycliste : angle négatif = redresser

    # 6. Vraisemblance : taille debout, genoux au-dessus des chevilles et devant les hanches
    height = rest_h * holder.matrix_world.to_scale().x
    if not 1.45 <= height <= 2.1:
        miss = 1.0
    hips_f = hips().dot(fwd_w)
    # Tête nettement au-dessus du bassin : élimine toute pose couchée ou retournée
    top_b = rig.get("head") or rig.get("neck")
    if top_b and (_bone_world(arm, top_b) - hips()).dot(up_w) < 0.35:
        miss = 1.0
    for s in ("l", "r"):
        knee, ankle = _bone_world(arm, rig[f"shin_{s}"]), _bone_world(arm, rig[f"foot_{s}"])
        if knee.dot(up_w) < ankle.dot(up_w) + 0.12 or (not stand and knee.dot(fwd_w) < hips_f - 0.05):
            miss = 1.0
    return holder, [], miss
