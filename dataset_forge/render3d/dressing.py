"""Habillage de la scène : ce qui rend un arrière-plan crédible à 160x120.

Appelé après la mise en place de la caméra : le détail n'est créé que dans la zone vue
(coût de rendu maîtrisé). Rien ici n'est annoté, et rien ne ressemble à un vélo
(un vélo visible non annoté serait un faux négatif).

- herbe en relief : brins (particules « hair ») sur pelouses, accotements, sols de parc ;
- buissons : massifs irréguliers (sphères déformées, feuillage moucheté) ;
- façades : encadrements, appuis, portes, balcons, auvents, gouttières, climatiseurs ;
- détails urbains : grilles d'arbre, plots, bacs, bornes, déchets, regards.
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import bl
from . import materials as mt


def view_window(cam, zones, reach: float = 45.0) -> tuple[float, float]:
    """Intervalle en X (le long de la rue) vu par la caméra : on habille [x0, x1] seulement."""
    c = cam.matrix_world.translation
    d = cam.matrix_world.to_3x3() @ Vector((0, 0, -1))
    xs = [c.x, c.x + d.x * reach]
    return min(xs) - 25.0, max(xs) + 25.0


class Batch:
    """Petits éléments (encadrements, appuis, déchets...) regroupés en UN maillage par matériau.

    Créer des centaines d'objets un par un (bpy.ops) ralentit Blender de façon quadratique ;
    un maillage unique par matériau se construit en quelques millisecondes et se rend aussi vite."""

    def __init__(self, name: str):
        self.name = name
        self.meshes: dict = {}

    def _bm(self, mat):
        if mat.name not in self.meshes:
            self.meshes[mat.name] = (bmesh.new(), mat)
        return self.meshes[mat.name][0]

    def box(self, size, loc, mat, rot=(0.0, 0.0, 0.0)):
        bm = self._bm(mat)
        m = (Matrix.Translation(loc) @ Matrix.Rotation(rot[2], 4, "Z") @ Matrix.Rotation(rot[0], 4, "X")
             @ Matrix.Diagonal((*size, 1.0)))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m)

    def cylinder(self, radius, depth, loc, mat, segments=10):
        bm = self._bm(mat)
        m = Matrix.Translation(loc)
        bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=radius, radius2=radius,
                              depth=depth, matrix=m)

    def build(self) -> int:
        n = 0
        for mname, (bm, mat) in self.meshes.items():
            me = bpy.data.meshes.new(f"{self.name}_{mname}")
            bm.to_mesh(me)
            bm.free()
            me.materials.append(mat)
            o = bpy.data.objects.new(f"{self.name}_{mname}", me)
            bpy.context.scene.collection.objects.link(o)
            n += len(me.polygons) // 6
        self.meshes.clear()
        return n


# ---------------------------------------------------------------------------
# Herbe
# ---------------------------------------------------------------------------

def _grass_material(rng):
    m = bpy.data.materials.new("grass_blades")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    info = nt.nodes.new("ShaderNodeHairInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    hue = float(rng.uniform(-0.02, 0.03))
    dry = float(rng.uniform(0.0, 0.6))  # herbe sèche (fin d'été) : plus claire, plus jaune
    base = np.array((0.05 + hue, 0.11, 0.03)) * (1 - dry) + np.array((0.25, 0.22, 0.1)) * dry
    tip = np.array((0.14 + hue, 0.24, 0.06)) * (1 - dry) + np.array((0.45, 0.4, 0.2)) * dry
    ramp.color_ramp.elements[0].color = (*base, 1)
    ramp.color_ramp.elements[1].color = (*tip, 1)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.6
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(info.outputs["Intercept"], ramp.inputs["Fac"])
    nt.links.new(noise.outputs["Fac"], mix.inputs[0])
    nt.links.new(ramp.outputs["Color"], mix.inputs[6])
    mix.inputs[7].default_value = (*(tip * 1.25), 1)
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    return m


def add_grass(zones, cam, rng, names=("verge",), density: float = 400.0, max_strands: int = 160_000,
              height=(0.04, 0.16)):
    """Brins d'herbe sur les zones `names`, dans la fenêtre vue par la caméra. `density` : brins / m²."""
    x0, x1 = view_window(cam, zones)
    mat = _grass_material(rng)
    targets = [z for z in zones if z.name in names]
    if not targets:
        return 0
    area = sum((x1 - x0) * (z.y1 - z.y0) for z in targets)
    dens = min(density, max_strands / max(area, 1.0))
    total = 0
    for z in targets:
        bpy.ops.mesh.primitive_plane_add(size=1, location=((x0 + x1) / 2, (z.y0 + z.y1) / 2, z.z + 0.002))
        em = bpy.context.active_object
        em.name = "grass_emitter"
        em.scale = (x1 - x0, z.y1 - z.y0, 1)
        bpy.ops.object.transform_apply(scale=True)
        em.data.materials.append(mat)
        n = int(dens * (x1 - x0) * (z.y1 - z.y0))
        if n < 10:
            continue
        psys = em.modifiers.new("grass", "PARTICLE_SYSTEM").particle_system
        psys.seed = int(rng.integers(1 << 30))
        ps = psys.settings
        ps.type = "HAIR"
        ps.count = n
        ps.hair_length = float(rng.uniform(*height))
        ps.use_advanced_hair = False  # longueur = hair_length (le mode avancé l'interprète comme une vitesse)
        ps.child_type = "NONE"
        ps.roughness_1, ps.roughness_1_size = 0.6, 1.0  # brins pas tous droits ni parallèles
        ps.roughness_endpoint = 0.4                     # pointes qui retombent
        ps.root_radius, ps.tip_radius = 1.0, 0.0
        ps.radius_scale = 0.003
        ps.material = 1
        em.show_instancer_for_render = False  # le plan émetteur ne se rend pas : le sol d'origine reste dessous
        total += n
    return total


def add_edge_weeds(zones, cam, rng, buildings, max_strands: int = 25_000):
    """Herbes folles dans les joints : le long des bordures (trottoir / chaussée, trottoir / piste) et au pied
    des façades. Bandes étroites, touffes clairsemées (densité modulée par un masque aléatoire)."""
    x0, x1 = view_window(cam, zones)
    strips = []
    for a, b in zip(zones, zones[1:]):
        if {a.name, b.name} & {"curb"} and rng.random() < 0.7:
            strips.append((a.y1, max(a.z, b.z)))
    for bx0, bx1, yf, side, h in buildings:
        if bx1 > x0 and bx0 < x1 and rng.random() < 0.6:
            strips.append((yf - side * 0.08, 0.12))
    if not strips:
        return 0
    mat = _grass_material(rng)
    per = max_strands // len(strips)
    total = 0
    from mathutils import noise
    for y, zc in strips:
        # Bande étroite en grille (construite directement : pas de mode édition), pondérée par un bruit :
        # touffes irrégulières, absentes sur de longues portions
        nx = int(min(400, (x1 - x0) / 0.25))
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=nx, y_segments=2, size=0.5,
                              matrix=Matrix.Translation(((x0 + x1) / 2, y, zc + 0.003)) @ Matrix.Diagonal((x1 - x0, 0.14, 1, 1)))
        me = bpy.data.meshes.new("weeds")
        bm.to_mesh(me)
        bm.free()
        em = bpy.data.objects.new("grass_emitter", me)
        bpy.context.scene.collection.objects.link(em)
        em.data.materials.append(mat)
        vg = em.vertex_groups.new(name="tufts")
        off = Vector(rng.uniform(-100, 100, 3))
        thr = float(rng.uniform(0.15, 0.35))
        for v in em.data.vertices:
            nval = noise.noise(Vector((v.co.x * 0.6, 0, 0)) + off) + 0.5 * noise.noise(Vector((v.co.x * 2.5, 0, 0)) + off)
            vg.add([v.index], max(0.0, nval - thr) ** 1.5 * 3, "REPLACE")
        psys = em.modifiers.new("weeds", "PARTICLE_SYSTEM").particle_system
        psys.seed = int(rng.integers(1 << 30))
        psys.vertex_group_density = "tufts"
        ps = psys.settings
        ps.type, ps.count = "HAIR", per
        ps.hair_length = float(rng.uniform(0.06, 0.22))
        ps.use_advanced_hair = False
        ps.child_type = "NONE"
        ps.roughness_1, ps.roughness_1_size, ps.roughness_endpoint = 0.8, 1.0, 0.5
        ps.root_radius, ps.tip_radius, ps.radius_scale = 1.0, 0.0, 0.003
        ps.material = 1
        em.show_instancer_for_render = False
        total += per
    return total


# ---------------------------------------------------------------------------
# Buissons
# ---------------------------------------------------------------------------

def _leaf_material(rng, name="bush"):
    """Feuillage moucheté : taches claires et sombres à l'échelle des feuilles, plus ombre interne."""
    g = mt.G(name)
    hue = float(rng.uniform(-0.03, 0.04))
    dark = mt._c(np.array((0.02 + hue, 0.06, 0.02)) * rng.uniform(0.7, 1.3))
    light = mt._c(np.array((0.09 + hue, 0.18, 0.05)) * rng.uniform(0.7, 1.3))
    leaves = g.voronoi(float(rng.uniform(35, 60)), "F1")[0]
    col = g.ramp(g.math("ADD", leaves, g.math("MULTIPLY", g.noise(6, detail=4), 0.6)), [(0.3, light), (0.75, dark)])
    return g.out(col, 0.75, 0.0, g.bump(leaves, 0.9, 0.04))


def bush(batch, x, y, z, size, mat, rng):
    """Massif : grappes de sphères déformées par un bruit 3D (déplacement le long de la normale), dans `batch`."""
    from mathutils import noise
    bm = batch._bm(mat)
    for _ in range(int(rng.integers(3, 7))):
        r = size * float(rng.uniform(0.35, 0.6))
        c = Vector((x + float(rng.normal(0, size * 0.35)), y + float(rng.normal(0, size * 0.35)),
                    z + r * float(rng.uniform(0.55, 0.85))))
        sq = float(rng.uniform(0.7, 1.0))
        seed = Vector(rng.uniform(-100, 100, 3))
        new = bmesh.ops.create_icosphere(bm, subdivisions=3, radius=r)["verts"]
        for v in new:
            nrm = v.co.normalized()
            d = noise.noise(nrm * 2.2 + seed) * 0.45 + noise.noise(nrm * 6.0 + seed) * 0.15
            v.co = nrm * r * (1 + d)
            v.co.z *= sq
            v.co += c
    for f in bm.faces:
        f.smooth = True


def add_bushes(zones, cam, rng, park: bool):
    """Massifs le long des accotements, au fond des trottoirs (pied de façade) et en lisière de parc."""
    x0, x1 = view_window(cam, zones)
    mats = [_leaf_material(rng, f"bush{i}") for i in range(3)]
    B = Batch("bush")
    n = 0
    for z in zones:
        if z.name not in ("verge", "sidewalk"):
            continue
        outer = abs(z.y1) > abs(z.y0)  # bord de la zone le plus éloigné de la chaussée
        edge = z.y1 if outer else z.y0
        inward = -1 if outer else 1
        step = float(rng.uniform(3.0, 9.0)) if (park or z.name == "verge") else float(rng.uniform(8.0, 20.0))
        for x in np.arange(x0, x1, step):
            if rng.random() < (0.75 if park else 0.5):
                size = float(rng.uniform(0.4, 1.3 if park else 0.9))
                yy = edge + inward * float(rng.uniform(0.4, max(0.5, min(2.5, (z.y1 - z.y0) * 0.4))))
                bush(B, float(x + rng.uniform(-1.5, 1.5)), yy, z.z, size, mats[rng.integers(3)], rng)
                n += 1
    B.build()
    return n


# ---------------------------------------------------------------------------
# Façades et détails urbains
# ---------------------------------------------------------------------------

def facade_details(buildings, cam, zones, rng):
    """`buildings` : [(x0, x1, y_face, side, h)] (y_face = plan de la façade côté rue, side = +-1 vers l'extérieur)."""
    x_lo, x_hi = view_window(cam, zones, reach=70)
    frame = bl.principled("frame", tuple(rng.uniform(0.6, 0.85, 3)), 0.6)
    dark = bl.principled("darkframe", (0.06, 0.06, 0.065), 0.5)
    metal = bl.principled("fmetal", (0.35, 0.36, 0.37), 0.4, metal=0.7)
    n = 0
    B = Batch("facade")
    for bx0, bx1, yf, side, h in buildings:
        if bx1 < x_lo or bx0 > x_hi:
            continue
        out = -side  # vers la rue
        fm = frame if rng.random() < 0.6 else dark
        floor_h = float(rng.uniform(2.9, 3.3))
        win_w = float(rng.uniform(1.0, 1.6))
        pitch = win_w * float(rng.uniform(1.6, 2.2))
        floors = max(1, int((h - 0.5) / floor_h))
        # rez-de-chaussée : porte(s), éventuellement auvent
        door_x = float(rng.uniform(bx0 + 1.5, max(bx0 + 1.6, bx1 - 1.5)))
        B.box((1.2, 0.12, 2.3), (door_x, yf + out * 0.03, 1.15), dark)
        if rng.random() < 0.4:
            aw = min(bx1 - bx0 - 1, float(rng.uniform(3, 8)))
            ax = float(rng.uniform(bx0 + aw / 2, max(bx0 + aw / 2 + 0.01, bx1 - aw / 2)))
            B.box((aw, 1.2, 0.08), (ax, yf + out * 0.6, 2.75),
                  bl.principled("awning", tuple(rng.uniform(0.1, 0.6, 3)), 0.8), rot=(math.radians(12) * out, 0, 0))
        # étages : encadrements, appuis, balcons, climatiseurs
        for f in range(1, floors):
            zc = f * floor_h + floor_h * 0.5
            for x in np.arange(bx0 + pitch / 2, bx1 - pitch / 3, pitch):
                if x < x_lo or x > x_hi:
                    continue
                B.box((win_w + 0.16, 0.08, 0.1), (x, yf + out * 0.04, zc - 0.85), fm)  # appui
                B.box((win_w + 0.16, 0.06, 0.08), (x, yf + out * 0.03, zc + 0.85), fm)  # linteau
                for sx in (-1, 1):
                    B.box((0.08, 0.06, 1.7), (x + sx * (win_w / 2 + 0.04), yf + out * 0.03, zc), fm)
                r = rng.random()
                if r < 0.12:  # balcon
                    B.box((win_w + 0.6, 0.9, 0.08), (x, yf + out * 0.45, zc - 0.9), fm)
                    B.box((win_w + 0.6, 0.03, 0.9), (x, yf + out * 0.9, zc - 0.45), metal)
                elif r < 0.18:  # climatiseur
                    B.box((0.8, 0.35, 0.55), (x + win_w * 0.7, yf + out * 0.2, zc - 0.5), frame)
                n += 1
        if rng.random() < 0.6:  # gouttière
            gx = bx0 + 0.2 if rng.random() < 0.5 else bx1 - 0.2
            B.cylinder(0.05, h, (gx, yf + out * 0.08, h / 2), metal)
    B.build()
    return n


def street_details(zones, cam, rng, park: bool):
    """Petits détails au sol : regards, plots, bacs, bornes, grilles d'arbre, papiers. Aucun deux-roues."""
    x0, x1 = view_window(cam, zones)
    iron = bl.principled("iron", (0.08, 0.075, 0.07), 0.55, metal=0.5)
    concrete = bl.principled("conc", tuple(rng.uniform(0.35, 0.55, 3)), 0.9)
    litter = [bl.principled(f"lit{i}", tuple(rng.uniform(0.3, 0.9, 3)), 0.7) for i in range(3)]
    n = 0
    B = Batch("street")
    for z in zones:
        if z.name not in ("sidewalk", "verge", "bike_lane", "road"):
            continue
        for _ in range(int(rng.integers(4, 14) * (x1 - x0) / 100)):  # papiers, canettes, mégots
            x, y = float(rng.uniform(x0, x1)), float(rng.uniform(z.y0, z.y1))
            s = float(rng.uniform(0.04, 0.15))
            B.box((s, s * float(rng.uniform(0.5, 1)), 0.01), (x, y, z.z + 0.006), litter[rng.integers(3)],
                  rot=(0, 0, float(rng.uniform(0, math.pi))))
            n += 1
        if z.name == "sidewalk" and not park:
            for x in np.arange(x0, x1, float(rng.uniform(12, 30))):
                r = rng.random()
                y = float(rng.uniform(z.y0 + 0.3, z.y1 - 0.3))
                if r < 0.35:  # regard / plaque
                    B.box((0.6, 0.6, 0.01), (float(x), y, z.z + 0.005), iron)
                elif r < 0.55:  # bac en béton
                    B.box((1.0, 0.6, 0.5), (float(x), y, z.z + 0.25), concrete)
                elif r < 0.7:  # borne basse
                    B.cylinder(0.15, 0.6, (float(x), y, z.z + 0.3), concrete)
                n += 1
    B.build()
    return n


def dress(p, rng, zones, cam, buildings, opts: dict):
    """Point d'entrée : options (`scene3d_options.dressing`) avec valeurs par défaut raisonnables."""
    park = p.get("environment") == "park"
    out = {}
    if opts.get("grass", True):
        names = ("verge",) if not park else ("verge",)
        out["grass_strands"] = add_grass(zones, cam, rng, names, density=float(opts.get("grass_density", 400)),
                                         max_strands=int(opts.get("grass_max_strands", 160_000)))
    if opts.get("edge_weeds", True):
        out["weed_strands"] = add_edge_weeds(zones, cam, rng, [b for b in buildings] if not park else [])
    if opts.get("bushes", True):
        out["bushes"] = add_bushes(zones, cam, rng, park)
    if opts.get("facades", True) and buildings:
        out["facade_parts"] = facade_details(buildings, cam, zones, rng)
    if opts.get("street_details", True):
        out["street_details"] = street_details(zones, cam, rng, park)
    return out
