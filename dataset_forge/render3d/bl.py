"""Petites briques Blender : matériaux, primitives, hiérarchie d'objets."""
from __future__ import annotations

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector


# ---------------------------------------------------------------------------
# Matériaux
# ---------------------------------------------------------------------------

def _new_material(name: str):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True  # implicite à partir de Blender 5
    except Exception:
        pass
    return m


def principled(name, color, rough=0.5, metal=0.0, coat=0.0, emission=0.0, transmission=0.0):
    m = _new_material(name)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if coat:
        b.inputs["Coat Weight"].default_value = coat
    if transmission:
        b.inputs["Transmission Weight"].default_value = transmission
    if emission:
        b.inputs["Emission Color"].default_value = (*color, 1.0)
        b.inputs["Emission Strength"].default_value = emission
    return m


def textured(name, c1, c2, scale=8.0, rough=0.8, bump=0.3, detail=6.0):
    """Matériau à texture de bruit (asphalte, béton, herbe...)."""
    m = _new_material(name)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = detail
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*c1, 1)
    ramp.color_ramp.elements[1].color = (*c2, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    if bump:
        bn = nt.nodes.new("ShaderNodeBump")
        bn.inputs["Strength"].default_value = bump
        nt.links.new(noise.outputs["Fac"], bn.inputs["Height"])
        nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    return m


def facade(name, wall, window, rng):
    """Façade d'immeuble : texture de briques détournée en grille de fenêtres."""
    m = _new_material(name)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.6
    coord = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Color1"].default_value = (*window, 1)
    brick.inputs["Color2"].default_value = (*(np.array(window) * 0.7), 1)
    brick.inputs["Mortar"].default_value = (*wall, 1)
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = float(rng.uniform(0.25, 0.45))
    brick.inputs["Brick Width"].default_value = float(rng.uniform(1.2, 2.2))
    brick.inputs["Row Height"].default_value = float(rng.uniform(2.8, 3.4))
    # Façade verticale : (horizontal = x + y, vertical = z) pour avoir des étages et des fenêtres
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    nt.links.new(coord.outputs["Object"], sep.inputs[0])
    nt.links.new(sep.outputs["X"], add.inputs[0])
    nt.links.new(sep.outputs["Y"], add.inputs[1])
    nt.links.new(add.outputs[0], comb.inputs["X"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Y"])
    nt.links.new(comb.outputs[0], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], b.inputs["Base Color"])
    return m


# ---------------------------------------------------------------------------
# Géométrie
# ---------------------------------------------------------------------------

def _finish(obj, mat, parent, smooth=False):
    if mat is not None:
        obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    if smooth:
        for p in obj.data.polygons:
            p.use_smooth = True
    return obj


def empty(name, location=(0, 0, 0)):
    e = bpy.data.objects.new(name, None)
    e.location = location
    bpy.context.scene.collection.objects.link(e)
    return e


# ---------------------------------------------------------------------------
# Primitives construites directement en maillage (bmesh) : les opérateurs bpy.ops.mesh.primitive_*
# coûtent ~50 ms chacun (mise à jour de la scène, sélection, mode objet) et ralentissent à mesure que
# la scène grossit. Même interface qu'avant : position / rotation / échelle portées par l'objet.
# ---------------------------------------------------------------------------

def _obj_from_bmesh(name, bm, location=(0, 0, 0)):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    o.location = location
    bpy.context.scene.collection.objects.link(o)
    return o


def box(size, location, mat=None, parent=None, bevel=0.0, name="box"):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((*size, 1.0)))
    o = _obj_from_bmesh(name, bm, location)
    if bevel:
        mod = o.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
    return _finish(o, mat, parent, smooth=bool(bevel))


def plane(size_xy, location, mat=None, parent=None, name="plane"):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5,
                          matrix=Matrix.Diagonal((size_xy[0], size_xy[1], 1.0, 1.0)))
    return _finish(_obj_from_bmesh(name, bm, location), mat, parent)


def sphere(radius, location, mat=None, parent=None, scale=(1, 1, 1), name="sphere"):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=radius)
    o = _obj_from_bmesh(name, bm, location)
    o.scale = scale
    return _finish(o, mat, parent, smooth=True)


def _cyl_bmesh(radius, depth, verts):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=verts, radius1=radius, radius2=radius, depth=depth)
    return bm


def cylinder(radius, depth, location, rotation=(0, 0, 0), mat=None, parent=None, verts=12, name="cyl"):
    o = _obj_from_bmesh(name, _cyl_bmesh(radius, depth, verts), location)
    o.rotation_euler = rotation
    return _finish(o, mat, parent, smooth=True)


def tube(p0, p1, radius, mat=None, parent=None, verts=8, name="tube"):
    """Cylindre reliant deux points (membres, cadre de vélo...)."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    if d.length < 1e-6:
        return None
    o = _obj_from_bmesh(name, _cyl_bmesh(radius, d.length, verts), (p0 + p1) / 2)
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = d.to_track_quat("Z", "Y")
    return _finish(o, mat, parent, smooth=True)


def torus(major, minor, location, rotation, mat=None, parent=None, name="torus", major_segments=24, minor_segments=6):
    u = np.linspace(0, 2 * np.pi, major_segments, endpoint=False)
    v = np.linspace(0, 2 * np.pi, minor_segments, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    r = major + minor * np.cos(vv)
    verts = np.stack([r * np.cos(uu), r * np.sin(uu), minor * np.sin(vv)], -1).reshape(-1, 3)
    faces = [(i * minor_segments + j, ((i + 1) % major_segments) * minor_segments + j,
              ((i + 1) % major_segments) * minor_segments + (j + 1) % minor_segments, i * minor_segments + (j + 1) % minor_segments)
             for i in range(major_segments) for j in range(minor_segments)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], faces)
    o = bpy.data.objects.new(name, me)
    o.location, o.rotation_euler = location, rotation
    bpy.context.scene.collection.objects.link(o)
    return _finish(o, mat, parent, smooth=True)


# ---------------------------------------------------------------------------
# Hiérarchies : Object.children de Blender parcourt TOUS les objets à chaque appel (O(n)) ;
# appelé en boucle, le parcours devient quadratique. On calcule une table parent -> enfants une fois.
# ---------------------------------------------------------------------------

def kids_map() -> dict:
    m: dict = {}
    for o in bpy.context.scene.objects:
        if o.parent is not None:
            m.setdefault(o.parent.name, []).append(o)
    return m


def descendants(root, kmap: dict | None = None, include_root: bool = True) -> list:
    kmap = kmap if kmap is not None else kids_map()
    out, stack = [], [root]
    while stack:
        o = stack.pop()
        out.append(o)
        stack.extend(kmap.get(o.name, ()))
    return out if include_root else out[1:]


def meshes_under(root, kmap: dict | None = None) -> list:
    """Tous les objets maillés descendant d'un objet racine."""
    return [o for o in descendants(root, kmap) if o.type == "MESH"]


def pick(rng, palette: dict):
    """Tire une valeur dans {valeur: poids}."""
    keys = list(palette)
    w = np.array([palette[k] for k in keys], float)
    return keys[rng.choice(len(keys), p=w / w.sum())]
