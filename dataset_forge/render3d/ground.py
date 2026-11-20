"""Sol réaliste : ce que le test réel / synthétique a montré qui manquait.

Les morceaux générés les plus faciles à démasquer étaient de grandes surfaces planes sans détail ;
le sol des images capteur est chargé partout (feuilles, gravillons, taches, ombres de feuillage).

1. `grime(obj)` : couche d'usure ajoutée à N'IMPORTE QUEL matériau de sol (photo ou procédural),
   insérée devant la couleur de base : taches à plusieurs échelles, salissure, fissures, rapiéçages,
   traces d'humidité. Casse les aplats, à l'échelle de quelques pixels du capteur.
2. `scatter_debris(...)` : vraies feuilles et gravillons en 3D (petits quadrilatères, un seul maillage
   construit en numpy), en plaques irrégulières, dans la zone vue.
3. `canopy_shadows(...)` : écran de feuillage invisible à la caméra, au-dessus de la scène,
   qui projette des taches d'ombre au sol par temps ensoleillé.
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Vector

from .dressing import view_window

GROUND_NAMES = ("road", "bike_lane", "curb", "sidewalk", "verge", "plane")


# ---------------------------------------------------------------------------
# 1. Couche d'usure
# ---------------------------------------------------------------------------

_ENUMS = ("operation", "feature", "blend_type", "data_type", "noise_dimensions")


def _n(nt, kind, **props):
    """Nœud : les propriétés énumérées (opération, mode...) sont des attributs, le reste des entrées."""
    node = nt.nodes.new(kind)
    for k, v in props.items():
        if k in _ENUMS:
            setattr(node, k, v)
    for k, v in props.items():
        if k not in _ENUMS:
            node.inputs[k].default_value = v
    return node


def grime(mat, rng, strength: float = 1.0, wet: float = 0.0):
    """Ajoute l'usure à `mat` (matériau de sol à BSDF Principled). Idempotent par matériau."""
    if mat is None or not mat.use_nodes or mat.get("grimed"):
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    base_in = bsdf.inputs["Base Color"]
    if base_in.is_linked:
        src = base_in.links[0].from_socket
    else:
        rgb = _n(nt, "ShaderNodeRGB")
        rgb.outputs[0].default_value = tuple(base_in.default_value)
        src = rgb.outputs[0]
    coord = _n(nt, "ShaderNodeTexCoord").outputs["Object"]
    s = float(strength)
    seed = float(rng.uniform(0, 100))

    def noise(scale, detail=4.0, rough=0.6):
        t = _n(nt, "ShaderNodeTexNoise", Scale=scale, Detail=detail, Roughness=rough)
        if "W" in t.inputs:
            t.noise_dimensions = "4D"
            t.inputs["W"].default_value = seed
        nt.links.new(coord, t.inputs["Vector"])
        return t.outputs["Fac"]

    def ramp(fac, a, b, va=0.0, vb=1.0):
        r = _n(nt, "ShaderNodeValToRGB")
        r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = a, b
        r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = (va,) * 3 + (1,), (vb,) * 3 + (1,)
        nt.links.new(fac, r.inputs["Fac"])
        return r.outputs["Color"]

    def mix(fac, a, b, blend="MIX"):
        m = _n(nt, "ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for idx, x in ((0, fac), (6, a), (7, b)):
            if isinstance(x, tuple):
                m.inputs[idx].default_value = x
            elif isinstance(x, float):
                m.inputs[idx].default_value = x
            else:
                nt.links.new(x, m.inputs[idx])
        return m.outputs[2]

    col = src
    # Taches sombres à trois échelles (huile, eau, terre) : de 5 cm à 3 m
    for scale, lo, hi, k in ((0.35, 0.58, 0.72, 0.45), (2.5, 0.6, 0.72, 0.35), (12.0, 0.62, 0.7, 0.25)):
        f = ramp(noise(scale * float(rng.uniform(0.7, 1.4)), 5.0, 0.65), lo, hi, 0.0, k * s)
        col = mix(f, col, (0.02, 0.02, 0.02, 1.0))
    # Variations claires (poussière, usure du revêtement)
    f = ramp(noise(float(rng.uniform(1.0, 3.0)), 6.0, 0.7), 0.55, 0.75, 0.0, 0.25 * s)
    col = mix(f, col, (0.6, 0.58, 0.55, 1.0))
    # Grain moyen (granulats, pores) : module la couleur de +-15 %
    grain = ramp(noise(float(rng.uniform(25, 45)), 3.0, 0.5), 0.3, 0.7, 1.0 - 0.15 * s, 1.0 + 0.15 * s)
    col = mix(1.0, col, grain, blend="MULTIPLY")
    # Fissures : bords de cellules de Voronoï, fins et irréguliers
    vor = _n(nt, "ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE", Scale=float(rng.uniform(0.6, 1.6)))
    warp = _n(nt, "ShaderNodeVectorMath", operation="ADD")
    nt.links.new(coord, warp.inputs[0])
    wn = _n(nt, "ShaderNodeTexNoise", Scale=3.0, Detail=4.0)
    nt.links.new(coord, wn.inputs["Vector"])
    sc = _n(nt, "ShaderNodeVectorMath", operation="SCALE")
    nt.links.new(wn.outputs["Color"], sc.inputs[0])
    sc.inputs["Scale"].default_value = 0.15
    nt.links.new(sc.outputs[0], warp.inputs[1])
    nt.links.new(warp.outputs[0], vor.inputs["Vector"])
    cracks = ramp(vor.outputs["Distance"], 0.0, 0.012, 1.0, 0.0)
    keep = ramp(noise(0.5, 3.0), 0.5, 0.6)  # fissures par endroits seulement
    cm = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(cracks, cm.inputs[0])
    nt.links.new(keep, cm.inputs[1])
    cm2 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(cm.outputs[0], cm2.inputs[0])
    cm2.inputs[1].default_value = 0.8 * s * float(rng.uniform(0.3, 1.0))
    col = mix(cm2.outputs[0], col, (0.01, 0.01, 0.01, 1.0))
    nt.links.new(col, base_in)
    # Humidité : zones plus sombres et lisses (flaques séchées, ombres d'humidité)
    if wet > 0 and not bsdf.inputs["Roughness"].is_linked:
        wf = ramp(noise(0.4, 3.0), 0.55, 0.65, 0.0, 1.0)
        rm = _n(nt, "ShaderNodeMapRange")
        nt.links.new(wf, rm.inputs["Value"])
        rm.inputs["To Min"].default_value = float(bsdf.inputs["Roughness"].default_value)
        rm.inputs["To Max"].default_value = 0.15
        nt.links.new(rm.outputs[0], bsdf.inputs["Roughness"])
    mat["grimed"] = True


def grime_ground(rng, p: dict, strength=(0.9, 1.6)):
    s = float(rng.uniform(*strength))
    done = set()
    for o in bpy.context.scene.objects:
        if o.type == "MESH" and o.name.split(".")[0] in GROUND_NAMES:
            for slot in o.material_slots:
                if slot.material is not None and slot.material.name not in done:
                    grime(slot.material, rng, s, float(p.get("wet", 0.0)))
                    done.add(slot.material.name)
    return len(done)


# ---------------------------------------------------------------------------
# 2. Feuilles et gravillons en 3D
# ---------------------------------------------------------------------------

def _debris_material(name, rng, leaves: bool):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    att = nt.nodes.new("ShaderNodeAttribute")
    att.attribute_name = "tint"
    att.attribute_type = "GEOMETRY"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    if leaves:  # feuilles mortes : du brun foncé au jaune clair
        ramp.color_ramp.elements[0].color = (0.10, 0.06, 0.03, 1)
        ramp.color_ramp.elements[1].color = (0.55, 0.42, 0.2, 1)
    else:  # gravillons
        ramp.color_ramp.elements[0].color = (0.12, 0.12, 0.11, 1)
        ramp.color_ramp.elements[1].color = (0.6, 0.58, 0.55, 1)
    nt.links.new(att.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    return m


def _scatter_mesh(name, pts, sizes, angles, tilts, tints, mat, shape: str):
    """Un seul maillage : un quadrilatère (feuille) ou un tétraèdre aplati (gravillon) par point."""
    n = len(pts)
    if shape == "leaf":
        base = np.array([[-0.5, -0.25, 0], [0.5, -0.15, 0], [0.5, 0.15, 0], [-0.5, 0.25, 0]], float)
        faces_one = np.array([[0, 1, 2, 3]])
    else:
        base = np.array([[-0.5, -0.4, 0], [0.5, -0.3, 0], [0.0, 0.5, 0], [0.05, 0.0, 0.45]], float)
        faces_one = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    k = len(base)
    c, s = np.cos(angles), np.sin(angles)
    v = np.repeat(base[None], n, 0) * sizes[:, None, None]
    x, y = v[..., 0] * c[:, None] - v[..., 1] * s[:, None], v[..., 0] * s[:, None] + v[..., 1] * c[:, None]
    z = v[..., 2] + v[..., 0] * tilts[:, None]  # feuilles un peu recourbées / soulevées
    verts = np.stack([x, y, z], -1) + pts[:, None, :]
    faces = (faces_one[None] + (np.arange(n) * k)[:, None, None]).reshape(-1, faces_one.shape[1])
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.reshape(-1, 3).tolist(), [], faces.tolist())
    attr = me.attributes.new("tint", "FLOAT", "POINT")
    attr.data.foreach_set("value", np.repeat(tints, k).astype(np.float32))
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def scatter_debris(zones, cam, rng, p: dict, leaf_density: float = 60.0, gravel_density: float = 40.0,
                   max_items: int = 140_000):
    """Feuilles (5-12 cm) et gravillons (1-4 cm) en plaques : densité modulée par un bruit à grande échelle."""
    x0, x1 = view_window(cam, zones)
    park = p.get("environment") == "park"
    autumn = float(rng.uniform(0.2, 1.0)) if park else float(rng.uniform(0.0, 0.6))
    out = 0
    for kind, dens, names in (("leaf", leaf_density * autumn, ("verge", "sidewalk", "bike_lane") if park
                               else ("verge", "sidewalk")),
                              ("gravel", gravel_density, ("verge", "sidewalk", "bike_lane", "road"))):
        targets = [z for z in zones if z.name in names]
        if not targets or dens <= 0:
            continue
        area = sum((x1 - x0) * (z.y1 - z.y0) for z in targets)
        n_try = int(min(max_items, dens * area * 2))
        zi = rng.choice(len(targets), n_try, p=np.array([(z.y1 - z.y0) for z in targets]) /
                        sum(z.y1 - z.y0 for z in targets))
        xs = rng.uniform(x0, x1, n_try)
        ys = np.array([rng.uniform(targets[i].y0, targets[i].y1) for i in zi])
        zs = np.array([targets[i].z for i in zi]) + 0.004
        # Plaques : accumulation le long des bords et en tas, vide ailleurs
        ph = rng.uniform(0, 100, 4)
        field = (np.sin(xs * 0.35 + ph[0]) * np.sin(ys * 0.9 + ph[1]) + 0.6 * np.sin(xs * 1.3 + ph[2]) *
                 np.sin(ys * 1.7 + ph[3]))
        keep = rng.random(n_try) < np.clip((field + 0.3) / 1.6, 0, 1) ** 2
        pts = np.stack([xs, ys, zs], -1)[keep]
        n = len(pts)
        if n == 0:
            continue
        if kind == "leaf":
            sizes = rng.uniform(0.05, 0.12, n)
            tilts = rng.normal(0, 0.15, n)
        else:
            sizes = rng.uniform(0.012, 0.04, n)
            tilts = np.zeros(n)
        mat = _debris_material(f"debris_{kind}", rng, kind == "leaf")
        _scatter_mesh(f"debris_{kind}", pts, sizes, rng.uniform(0, 2 * math.pi, n), tilts, rng.random(n), mat, kind)
        out += n
    return out


def leaf_carpet(zones, cam, rng, p: dict, n: int = 60_000, names=("verge", "sidewalk", "bike_lane")):
    """Tapis de feuilles mortes réparti uniformément EN ESPACE IMAGE : chaque feuille est tirée à un pixel
    au hasard puis projetée au sol. Le détail est donc là où il se voit (près de la caméra), sans objet
    inutile au loin. Teintes bimodales (feuilles sèches claires / humides sombres) : c'est ce contraste
    local qui manquait le plus aux images générées (test réel / synthétique)."""
    sc = bpy.context.scene
    fr = [Vector(v) for v in cam.data.view_frame(scene=sc)]  # HD, BD, BG, HG (repère caméra)
    tr, br, bl_, tl = (np.array(v) for v in fr)
    u, v = rng.random(n), rng.random(n)
    top = tl[None] + (tr - tl)[None] * u[:, None]
    bot = bl_[None] + (br - bl_)[None] * u[:, None]
    local = top + (bot - top) * v[:, None]  # v = 0 en haut de l'image
    R = np.array(cam.matrix_world.to_3x3())
    o = np.array(cam.matrix_world.translation)
    d = local @ R.T
    ok = d[:, 2] < -1e-4
    t = np.where(ok, -o[2] / np.where(ok, d[:, 2], -1), -1)
    pts = o[None] + d * t[:, None]
    dist = np.linalg.norm(pts - o[None], axis=1)
    ok &= (t > 0) & (dist < 45)
    # zones autorisées et hauteur de leur surface
    zz = np.full(n, np.nan)
    for z in zones:
        if z.name in names:
            m = (pts[:, 1] >= z.y0) & (pts[:, 1] <= z.y1)
            zz[m] = z.z
    ok &= ~np.isnan(zz)
    # plaques : tapis continu par endroits, clairsemé ailleurs (bruit à grande échelle)
    ph = rng.uniform(0, 100, 4)
    x, y = pts[:, 0], pts[:, 1]
    field = np.sin(x * 0.21 + ph[0]) * np.sin(y * 0.5 + ph[1]) + 0.5 * np.sin(x * 0.9 + ph[2]) * np.sin(y * 1.1 + ph[3])
    cover = float(rng.uniform(0.15, 0.7))  # le sol sombre doit rester visible entre les feuilles
    ok &= rng.random(n) < np.clip(field * 0.8 + cover, 0.05, 1.0)
    pts, zz = pts[ok], zz[ok]
    m = len(pts)
    if m == 0:
        return 0
    pts[:, 2] = zz + 0.004 + rng.random(m) * 0.006  # légère épaisseur : feuilles empilées
    tints = np.where(rng.random(m) < float(rng.uniform(0.25, 0.5)), rng.beta(5, 2, m), rng.beta(1.5, 5, m))
    mat = _debris_material("carpet_leaf", rng, True)
    ramp = next(nd for nd in mat.node_tree.nodes if nd.type == "VALTORGB")
    ramp.color_ramp.elements[0].color = (0.03, 0.025, 0.015, 1)  # feuilles humides, quasi noires
    ramp.color_ramp.elements[1].color = (0.75, 0.6, 0.32, 1)     # feuilles sèches, très claires
    _scatter_mesh("debris_leaf_carpet", pts, rng.uniform(0.04, 0.1, m), rng.uniform(0, 2 * math.pi, m),
                  rng.normal(0, 0.2, m), tints, mat, "leaf")
    return m


# ---------------------------------------------------------------------------
# 3. Ombres de feuillage
# ---------------------------------------------------------------------------

def canopy_shadows(zones, cam, rng, p: dict, coverage=(0.25, 0.6)):
    """Plan perforé (feuillage) à 8-14 m, invisible à la caméra, qui projette des ombres tachetées.
    Seulement par temps ensoleillé (la lumière doit être directionnelle)."""
    if float(p.get("overcast", 0.0)) > 0.55 or p.get("weather") in ("rain", "fog", "overcast"):
        return 0
    x0, x1 = view_window(cam, zones)
    cov = float(rng.uniform(*coverage))
    h = float(rng.uniform(8, 14))
    bpy.ops.mesh.primitive_plane_add(size=1, location=((x0 + x1) / 2, float(rng.uniform(-8, 8)), h))
    o = bpy.context.active_object
    o.name = "canopy_shadow"
    o.scale = ((x1 - x0), float(rng.uniform(12, 30)), 1)
    m = bpy.data.materials.new("canopy")
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes["Principled BSDF"]
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mixs = nt.nodes.new("ShaderNodeMixShader")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = float(rng.uniform(1.5, 4.0))  # échelle relative au plan
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.7
    nt.links.new(coord.outputs["Generated"], noise.inputs["Vector"])
    leaves = nt.nodes.new("ShaderNodeTexVoronoi")
    leaves.inputs["Scale"].default_value = float(rng.uniform(60, 140))
    nt.links.new(coord.outputs["Generated"], leaves.inputs["Vector"])
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    nt.links.new(noise.outputs["Fac"], add.inputs[0])
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(leaves.outputs["Distance"], mul.inputs[0])
    mul.inputs[1].default_value = 0.35
    nt.links.new(mul.outputs[0], add.inputs[1])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    t = 0.75 - 0.35 * cov
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = t - 0.02, t + 0.02
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (1, 1, 1, 1), (0, 0, 0, 1)
    nt.links.new(add.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mixs.inputs["Fac"])  # 1 = transparent (trou), 0 = feuille
    nt.links.new(bsdf.outputs[0], mixs.inputs[1])
    nt.links.new(transp.outputs[0], mixs.inputs[2])
    nt.links.new(mixs.outputs[0], out.inputs["Surface"])
    # ordre : Fac = 0 -> entrée 1 (feuille opaque), Fac = 1 -> entrée 2 (transparent)
    bsdf.inputs["Base Color"].default_value = (0.05, 0.08, 0.03, 1)
    o.data.materials.append(m)
    o.visible_camera = False
    o.visible_glossy = False
    return 1


def ground_detail(p, rng, zones, cam, opts: dict) -> dict:
    out = {}
    if opts.get("grime", True):
        out["grimed_materials"] = grime_ground(rng, p)
    if opts.get("debris", True):
        out["debris"] = scatter_debris(zones, cam, rng, p, float(opts.get("leaf_density", 60)),
                                       float(opts.get("gravel_density", 40)))
    if opts.get("leaf_carpet", False):
        park = p.get("environment") == "park"
        prob = float(opts.get("carpet_probability_park" if park else "carpet_probability_urban", 0.8 if park else 0.25))
        if rng.random() < prob:
            names = ("verge", "sidewalk", "bike_lane") if park else ("verge",)
            out["leaf_carpet"] = leaf_carpet(zones, cam, rng, p, int(opts.get("carpet_leaves", 60_000)), names)
    if opts.get("canopy_shadows", True) and rng.random() < float(opts.get("canopy_probability", 0.5)):
        out["canopy"] = canopy_shadows(zones, cam, rng, p)
    return out
