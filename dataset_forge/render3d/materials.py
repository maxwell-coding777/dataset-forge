"""Bibliothèque de matériaux procéduraux réalistes (nœuds Cycles, sans texture externe).

Chaque matériau combine plusieurs échelles de bruit (macro-variations, grain,
micro-relief) et des détails d'usure : c'est ce qui évite l'aspect « plastique
uniforme » des rendus de synthèse, même en basse résolution.
"""
from __future__ import annotations

import bpy
import numpy as np


class G:
    """Petit DSL pour construire un graphe de nœuds de shader."""

    def __init__(self, name: str):
        self.m = bpy.data.materials.new(name)
        try:
            self.m.use_nodes = True
        except Exception:
            pass
        self.nt = self.m.node_tree
        self.bsdf = self.nt.nodes["Principled BSDF"]
        self._coord = None

    def node(self, kind, **props):
        n = self.nt.nodes.new(kind)
        for k, v in props.items():
            if hasattr(n, k):
                setattr(n, k, v)
            else:
                n.inputs[k].default_value = v
        return n

    def link(self, out, inp):
        self.nt.links.new(out, inp)

    @property
    def obj(self):
        if self._coord is None:
            self._coord = self.node("ShaderNodeTexCoord")
        return self._coord.outputs["Object"]

    def scaled(self, sx=1.0, sy=1.0, sz=1.0, vec=None):
        mp = self.node("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (sx, sy, sz)
        self.link(vec or self.obj, mp.inputs["Vector"])
        return mp.outputs["Vector"]

    def noise(self, scale, detail=6.0, rough=0.55, vec=None, distortion=0.0):
        n = self.node("ShaderNodeTexNoise", Scale=scale, Detail=detail, Roughness=rough, Distortion=distortion)
        self.link(vec or self.obj, n.inputs["Vector"])
        return n.outputs["Fac"]

    def voronoi(self, scale, feature="F1", vec=None, rand=1.0):
        v = self.node("ShaderNodeTexVoronoi", feature=feature, Scale=scale, Randomness=rand)
        self.link(vec or self.obj, v.inputs["Vector"])
        return v.outputs

    def ramp(self, fac, stops):
        """stops : [(position, (r, g, b))] ou [(position, valeur)]."""
        r = self.node("ShaderNodeValToRGB")
        els = r.color_ramp.elements
        while len(els) < len(stops):
            els.new(0.5)
        for e, (pos, col) in zip(els, stops):
            e.position = pos
            col = (col, col, col) if isinstance(col, (int, float)) else col
            e.color = (*col, 1.0)
        self.link(fac, r.inputs["Fac"])
        return r.outputs["Color"]

    def math(self, op, a, b=None, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                n.inputs[i].default_value = x
            else:
                self.link(x, n.inputs[i])
        return n.outputs[0]

    def mix(self, fac, a, b):
        n = self.node("ShaderNodeMix", data_type="RGBA")
        for idx, x in ((0, fac), (6, a), (7, b)):
            if isinstance(x, (int, float)):
                n.inputs[idx].default_value = x
            elif isinstance(x, tuple):
                n.inputs[idx].default_value = (*x, 1.0)
            else:
                self.link(x, n.inputs[idx])
        return n.outputs[2]

    def mixf(self, fac, a, b):
        """Interpolation de deux valeurs scalaires."""
        n = self.node("ShaderNodeMapRange")
        n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = 0.0, 1.0
        n.inputs["To Min"].default_value, n.inputs["To Max"].default_value = a, b
        self.link(fac, n.inputs["Value"])
        return n.outputs["Result"]

    def axis(self, name):
        s = self.node("ShaderNodeSeparateXYZ")
        self.link(self.obj, s.inputs[0])
        return s.outputs[name]

    def bump(self, height, strength=0.3, distance=0.02, normal=None):
        b = self.node("ShaderNodeBump", Strength=strength, Distance=distance)
        self.link(height, b.inputs["Height"])
        if normal is not None:
            self.link(normal, b.inputs["Normal"])
        return b.outputs["Normal"]

    def pbr(self, maps: dict, vec=None):
        """Textures photo (albedo / normal / roughness) plaquées à leur taille réelle (m)."""
        size = maps.get("size_m", 2.0)
        v = self.scaled(1 / size, 1 / size, 1 / size, vec=vec)
        res = {}
        for key in ("albedo", "roughness", "normal"):
            if key not in maps:
                continue
            t = self.node("ShaderNodeTexImage")
            t.image = bpy.data.images.load(maps[key], check_existing=True)
            t.projection = "BOX"
            t.projection_blend = 0.2
            if key != "albedo":
                t.image.colorspace_settings.name = "Non-Color"
            self.link(v, t.inputs["Vector"])
            if key == "normal":
                nm = self.node("ShaderNodeNormalMap")
                self.link(t.outputs["Color"], nm.inputs["Color"])
                res["normal"] = nm.outputs["Normal"]
            else:
                res[key] = t.outputs["Color"]
        # Variation macro pour casser la répétition visible des textures
        if "albedo" in res:
            res["albedo"] = self.mix(self.ramp(self.noise(0.08, detail=3, vec=vec), [(0.3, 0.0), (0.7, 0.35)]),
                                     res["albedo"], (0.5, 0.5, 0.5))
            hsv = self.node("ShaderNodeHueSaturation")
            hsv.inputs["Value"].default_value = 1.0
            self.link(res["albedo"], hsv.inputs["Color"])
            res["albedo"] = hsv.outputs["Color"]
        return res

    def out(self, color=None, rough=None, metal=None, normal=None, coat=None):
        for key, val in (("Base Color", color), ("Roughness", rough), ("Metallic", metal),
                         ("Normal", normal), ("Coat Weight", coat)):
            if val is None:
                continue
            if isinstance(val, (int, float)):
                self.bsdf.inputs[key].default_value = val
            elif isinstance(val, tuple):
                self.bsdf.inputs[key].default_value = (*val, 1.0)
            else:
                self.link(val, self.bsdf.inputs[key])
        return self.m


def _c(x):
    return tuple(float(v) for v in np.clip(x, 0, 1))


# ---------------------------------------------------------------------------
# Sols
# ---------------------------------------------------------------------------

def asphalt(rng, tone: float, lane: bool = True, wet: float = 0.0, tint=(1.0, 1.0, 1.04), tex: dict | None = None):
    """Enrobé : granulats, taches, fissures, rapiéçages, traces de pneus, humidité.

    Avec `tex` (texture photo), la base vient de la photo et les détails procéduraux
    (traces, fissures, flaques) sont ajoutés par-dessus.
    """
    g = G("asphalt")
    if tex:
        return _asphalt_textured(g, rng, tex, lane, wet, tint)
    base = tone * np.array(tint)
    grain = g.noise(180, detail=2, rough=0.8)
    aggr = g.voronoi(90, "F1")[1]  # couleur aléatoire par gravillon
    bw = g.node("ShaderNodeRGBToBW")
    g.link(aggr, bw.inputs[0])
    col = g.ramp(grain, [(0.3, _c(base * 0.75)), (0.7, _c(base * 1.35))])
    col = g.mix(g.math("MULTIPLY", g.math("GREATER_THAN", bw.outputs[0], 0.82), 0.6), col, _c(base * 2.2))
    # Taches et variations macro (réparations, salissures)
    macro = g.noise(0.15, detail=3)
    col = g.mix(g.ramp(macro, [(0.35, 0.0), (0.65, 0.5)]), col, _c(base * 0.6))
    stain = g.noise(0.6, detail=4, distortion=0.8)
    col = g.mix(g.ramp(stain, [(0.62, 0.0), (0.72, 0.55)]), col, _c(base * 0.4))
    rough = g.mixf(g.noise(2.0, detail=3), 0.78, 0.95)
    if lane:  # traces de pneus : bandes sombres et polies à ±0.9 m de l'axe de la voie
        y = g.math("ABSOLUTE", g.axis("Y"))
        d = g.math("DIVIDE", g.math("SUBTRACT", y, float(rng.uniform(0.8, 1.0))), 0.35)
        band = g.math("EXPONENT", g.math("MULTIPLY", g.math("MULTIPLY", d, d), -1.0))
        band = g.math("MULTIPLY", band, float(rng.uniform(0.2, 0.55)))
        col = g.mix(band, col, _c(base * 0.55))
        rough = g.math("SUBTRACT", rough, g.math("MULTIPLY", band, 0.25))
    # Fissures : arêtes de Voronoï, visibles seulement par endroits
    edge = g.voronoi(float(rng.uniform(0.25, 0.6)), "DISTANCE_TO_EDGE")[0]
    crack = g.math("LESS_THAN", edge, 0.012)
    crack = g.math("MULTIPLY", crack, g.math("GREATER_THAN", g.noise(0.4, detail=2), float(rng.uniform(0.5, 0.65))))
    col = g.mix(crack, col, _c(base * 0.25))
    if wet > 0:  # flaques : zones lisses et sombres
        puddle = g.math("MULTIPLY", g.math("GREATER_THAN", g.noise(0.35, detail=3), 1 - wet * 0.5), 1.0)
        col = g.mix(g.math("MULTIPLY", puddle, 0.6), col, _c(base * 0.45))
        rough = g.math("SUBTRACT", rough, g.math("MULTIPLY", puddle, 0.75), clamp=True)
    height = g.math("ADD", grain, g.math("MULTIPLY", crack, -1.5))
    return g.out(col, rough, 0.0, g.bump(height, 0.35, 0.01))


def _asphalt_textured(g, rng, tex, lane, wet, tint):
    t = g.pbr(tex)
    col = t["albedo"]
    if tuple(tint) != (1.0, 1.0, 1.04):  # piste cyclable colorée : teinte multipliée
        mul = g.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
        mul.inputs[0].default_value = 1.0
        g.link(col, mul.inputs[6])
        mul.inputs[7].default_value = (*_c(np.array(tint) / max(tint)), 1.0)
        col = mul.outputs[2]
    rough = g.node("ShaderNodeRGBToBW")
    g.link(t.get("roughness", col), rough.inputs[0])
    rough = rough.outputs[0]
    if lane:
        y = g.math("ABSOLUTE", g.axis("Y"))
        d = g.math("DIVIDE", g.math("SUBTRACT", y, float(rng.uniform(0.8, 1.0))), 0.35)
        band = g.math("MULTIPLY", g.math("EXPONENT", g.math("MULTIPLY", g.math("MULTIPLY", d, d), -1.0)),
                      float(rng.uniform(0.2, 0.5)))
        col = g.mix(band, col, (0.03, 0.03, 0.03))
    if wet > 0:
        puddle = g.math("GREATER_THAN", g.noise(0.35, detail=3), 1 - wet * 0.5)
        col = g.mix(g.math("MULTIPLY", puddle, 0.5), col, (0.02, 0.02, 0.02))
        rough = g.math("SUBTRACT", rough, g.math("MULTIPLY", puddle, 0.75), clamp=True)
    return g.out(col, rough, 0.0, t.get("normal"))


def _textured_simple(name, tex):
    g = G(name)
    t = g.pbr(tex)
    rough = None
    if "roughness" in t:
        bw = g.node("ShaderNodeRGBToBW")
        g.link(t["roughness"], bw.inputs[0])
        rough = bw.outputs[0]
    return g.out(t["albedo"], rough if rough is not None else 0.85, 0.0, t.get("normal"))


def pavers(rng, color, size=None, kind=None, tex: dict | None = None):
    """Trottoir : pavés, dalles ou béton coulé avec joints."""
    if tex:
        return _textured_simple("pavers_tex", tex)
    g = G("pavers")
    kind = kind or rng.choice(["tiles", "bricks", "concrete"], p=[0.45, 0.3, 0.25])
    base = np.array(color)
    dirt = g.noise(0.5, detail=4)
    if kind == "concrete":
        col = g.ramp(g.noise(30, detail=5), [(0.3, _c(base * 0.85)), (0.7, _c(base * 1.1))])
        x = g.math("FRACT", g.math("DIVIDE", g.axis("X"), float(rng.uniform(1.5, 3.0))))
        joint = g.math("LESS_THAN", x, 0.008)
        col = g.mix(joint, col, _c(base * 0.5))
        h = g.math("SUBTRACT", g.noise(30, detail=5), joint)
    else:
        sz = size or (float(rng.uniform(0.2, 0.35)) if kind == "bricks" else float(rng.uniform(0.3, 0.6)))
        br = g.node("ShaderNodeTexBrick", offset=0.5 if kind == "bricks" else float(rng.choice([0.0, 0.5])))
        br.inputs["Scale"].default_value = 1.0
        br.inputs["Brick Width"].default_value = sz * (2 if kind == "bricks" else 1)
        br.inputs["Row Height"].default_value = sz
        br.inputs["Mortar Size"].default_value = 0.008
        br.inputs["Bias"].default_value = 0.0
        br.inputs["Color1"].default_value = (*_c(base * 0.85), 1)
        br.inputs["Color2"].default_value = (*_c(base * 1.12), 1)
        br.inputs["Mortar"].default_value = (*_c(base * 0.45), 1)
        g.link(g.obj, br.inputs["Vector"])
        col = g.mix(g.math("MULTIPLY", g.noise(40, detail=4), 0.3), br.outputs["Color"], _c(base * 0.7))
        h = g.math("SUBTRACT", g.math("MULTIPLY", g.noise(40), 0.3), br.outputs["Factor"])
    col = g.mix(g.ramp(dirt, [(0.5, 0.0), (0.75, 0.45)]), col, _c(base * 0.55))
    return g.out(col, g.mixf(g.noise(3), 0.7, 0.92), 0.0, g.bump(h, 0.4, 0.01))


def grass(rng, tex: dict | None = None):
    if tex:
        return _textured_simple("grass_tex", tex)
    g = G("grass")
    hue = rng.uniform(-0.03, 0.03)
    dark, light = _c((0.04 + hue, 0.09, 0.025)), _c((0.12 + hue, 0.2, 0.05))
    dry = _c((0.35, 0.3, 0.14))
    clumps = g.voronoi(25, "F1")[0]
    fine = g.noise(120, detail=3)
    col = g.ramp(g.math("ADD", g.math("MULTIPLY", clumps, 0.5), g.math("MULTIPLY", fine, 0.6)),
                 [(0.25, dark), (0.75, light)])
    col = g.mix(g.ramp(g.noise(0.3, detail=3), [(0.6, 0.0), (0.8, float(rng.uniform(0.2, 0.7)))]), col, dry)
    return g.out(col, 0.95, 0.0, g.bump(g.math("ADD", fine, clumps), 0.8, 0.03))


def leaf_litter(rng, density: float = 0.5, base=None):
    """Sol couvert de feuilles mortes (allées de parc) : fond sombre, feuilles claires en taches.

    `density` : 0 = quelques feuilles éparses, 1 = tapis de feuilles. En N&B, les feuilles sèches
    ressortent nettement plus claires que la terre ou l'herbe en dessous.
    """
    g = G("leaves")
    base = np.array(base if base is not None else (0.05, 0.045, 0.035)) * rng.uniform(0.7, 1.3)
    leaf_a = _c(np.array((0.55, 0.45, 0.3)) * rng.uniform(0.8, 1.15))
    leaf_b = _c(np.array((0.35, 0.25, 0.14)) * rng.uniform(0.8, 1.15))
    # Coordonnées déformées par un bruit : feuilles de formes irrégulières, pas des disques réguliers
    warp = g.node("ShaderNodeVectorMath", operation="ADD")
    g.link(g.obj, warp.inputs[0])
    nz = g.node("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = float(rng.uniform(8, 14))
    g.link(g.obj, nz.inputs["Vector"])
    sc = g.node("ShaderNodeVectorMath", operation="SCALE")
    g.link(nz.outputs["Color"], sc.inputs[0])
    sc.inputs["Scale"].default_value = 0.04
    g.link(sc.outputs[0], warp.inputs[1])
    big = g.voronoi(float(rng.uniform(18, 30)), "F1", vec=warp.outputs[0])[0]     # feuilles (3-6 cm)
    small = g.voronoi(float(rng.uniform(45, 70)), "F1", vec=warp.outputs[0])[0]   # débris
    t = 0.08 + 0.22 * float(density)
    leaves = g.ramp(g.math("MINIMUM", big, g.math("ADD", small, 0.12)), [(t, 1.0), (t + 0.05, 0.0)])
    patches = g.ramp(g.noise(float(rng.uniform(0.15, 0.4)), detail=3), [(0.35, 0.15), (0.65, 1.0)])
    cover = g.math("MULTIPLY", leaves, patches)
    leaf_col = g.mix(g.ramp(g.noise(8, detail=2), [(0.45, 0.0), (0.55, 1.0)]), leaf_a, leaf_b)
    soil = g.ramp(g.noise(40, detail=4), [(0.3, _c(base * 0.7)), (0.7, _c(base * 1.3))])
    return g.out(g.mix(cover, soil, leaf_col), 0.9, 0.0, g.bump(cover, 0.5, 0.01))


def concrete(rng, color, tex: dict | None = None):
    if tex:
        return _textured_simple("concrete_tex", tex)
    g = G("concrete")
    base = np.array(color)
    col = g.ramp(g.noise(25, detail=6), [(0.3, _c(base * 0.8)), (0.7, _c(base * 1.1))])
    col = g.mix(g.ramp(g.noise(1.5, detail=4), [(0.55, 0.0), (0.8, 0.5)]), col, _c(base * 0.5))
    return g.out(col, 0.85, 0.0, g.bump(g.noise(60), 0.3, 0.005))


def worn_paint(rng, color=(0.85, 0.85, 0.82)):
    """Peinture routière usée : lacunes, salissures."""
    g = G("marking")
    wear = g.noise(float(rng.uniform(6, 14)), detail=6)
    keep = g.ramp(wear, [(float(rng.uniform(0.25, 0.45)), 0.0), (0.55, 1.0)])
    col = g.mix(keep, (0.12, 0.12, 0.12), _c(np.array(color) * rng.uniform(0.8, 1.0)))
    return g.out(col, 0.55, 0.0)


# ---------------------------------------------------------------------------
# Bâtiments, végétation
# ---------------------------------------------------------------------------

def facade(rng, wall, glass_tint, tex: dict | None = None):
    """Façade : grille de fenêtres vitrées (réfléchissantes) dans un mur sali, encadrements.

    Avec `tex`, le mur utilise une texture photo (enduit, briques...)."""
    g = G("facade")
    sep = g.node("ShaderNodeSeparateXYZ")
    g.link(g.obj, sep.inputs[0])
    comb = g.node("ShaderNodeCombineXYZ")
    g.link(g.math("ADD", sep.outputs["X"], sep.outputs["Y"]), comb.inputs["X"])
    g.link(sep.outputs["Z"], comb.inputs["Y"])
    v = comb.outputs[0]
    win_w, floor_h = float(rng.uniform(1.0, 1.8)), float(rng.uniform(2.9, 3.4))
    br = g.node("ShaderNodeTexBrick", offset=0.0)
    for k, val in (("Scale", 1.0), ("Brick Width", win_w * 1.7), ("Row Height", floor_h),
                   ("Mortar Size", float(rng.uniform(0.35, 0.6))), ("Mortar Smooth", 0.0), ("Bias", 0.0)):
        br.inputs[k].default_value = val
    br.inputs["Color1"].default_value = (*glass_tint, 1)
    br.inputs["Color2"].default_value = (*_c(np.array(glass_tint) * 1.6), 1)
    br.inputs["Mortar"].default_value = (1, 1, 1, 1)
    g.link(v, br.inputs["Vector"])
    is_wall = br.outputs["Factor"]
    base = np.array(wall)
    if tex:
        wall_col = g.pbr(tex, vec=v)["albedo"]
    else:
        wall_col = g.ramp(g.noise(8, detail=5, vec=v), [(0.3, _c(base * 0.85)), (0.7, _c(base * 1.08))])
    # Coulures et salissures verticales
    streak_v = g.scaled(3.0, 0.15, 1.0, vec=v)
    wall_col = g.mix(g.ramp(g.noise(4, detail=3, vec=streak_v), [(0.55, 0.0), (0.8, 0.45)]), wall_col, _c(base * 0.55))
    col = g.mix(is_wall, br.outputs["Color"], wall_col)
    rough = g.mixf(is_wall, 0.06, 0.85)
    metal = g.mixf(is_wall, 0.7, 0.0)
    return g.out(col, rough, metal, g.bump(g.math("MULTIPLY", is_wall, 1.0), 0.6, 0.05))


def foliage(rng):
    g = G("foliage")
    hue = rng.uniform(-0.04, 0.05)
    cell = g.voronoi(14, "F1")
    bw = g.node("ShaderNodeRGBToBW")
    g.link(cell[1], bw.inputs[0])
    col = g.ramp(g.math("ADD", g.math("MULTIPLY", bw.outputs[0], 0.6), g.math("MULTIPLY", g.noise(6), 0.5)),
                 [(0.2, _c((0.015, 0.035 + hue, 0.01))), (0.8, _c((0.06 + hue, 0.13, 0.03)))])
    m = g.out(col, 0.8, 0.0, g.bump(cell[0], 0.5, 0.05))
    g.bsdf.inputs["Subsurface Weight"].default_value = 0.15
    return m


def bark(rng):
    g = G("bark")
    v = g.scaled(6, 6, 0.6)
    col = g.ramp(g.noise(8, detail=6, vec=v), [(0.3, (0.05, 0.035, 0.025)), (0.7, (0.2, 0.15, 0.1))])
    return g.out(col, 0.9, 0.0, g.bump(g.noise(8, detail=6, vec=v), 0.8, 0.02))


# ---------------------------------------------------------------------------
# Objets
# ---------------------------------------------------------------------------

def car_paint(rng, color):
    """Peinture vernie avec salissures en bas de caisse."""
    g = G("car_paint")
    gen = g.node("ShaderNodeTexCoord").outputs["Generated"]  # 0 en bas de l'objet, 1 en haut
    sep = g.node("ShaderNodeSeparateXYZ")
    g.link(gen, sep.inputs[0])
    low = g.math("SUBTRACT", 1.0, g.math("MULTIPLY", sep.outputs["Z"], 3.0), clamp=True)  # tiers inférieur seulement
    dirt_mask = g.math("MULTIPLY", low, g.mixf(g.noise(3, detail=4), 0.2, float(rng.uniform(0.4, 0.9))))
    col = g.mix(dirt_mask, color, _c(np.array((0.18, 0.16, 0.13)) * rng.uniform(0.7, 1.3)))
    rough = g.mixf(dirt_mask, 0.18, 0.75)
    return g.out(col, rough, float(rng.uniform(0.3, 0.9)), coat=1.0)


def fabric(rng, color):
    g = G("fabric")
    base = np.array(color)
    weave = g.noise(300, detail=1)
    folds = g.noise(6, detail=3)
    col = g.ramp(g.math("ADD", g.math("MULTIPLY", weave, 0.3), g.math("MULTIPLY", folds, 0.7)),
                 [(0.25, _c(base * 0.7)), (0.75, _c(base * 1.15))])
    m = g.out(col, 0.9, 0.0, g.bump(folds, 0.4, 0.02))
    g.bsdf.inputs["Sheen Weight"].default_value = 0.3
    return m


def skin(rng, color):
    g = G("skin")
    col = g.ramp(g.noise(30), [(0.3, _c(np.array(color) * 0.92)), (0.7, _c(np.array(color) * 1.05))])
    m = g.out(col, 0.5, 0.0)
    g.bsdf.inputs["Subsurface Weight"].default_value = 0.2
    return m
