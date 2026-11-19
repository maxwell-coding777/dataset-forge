"""Petites briques Blender : matériaux, primitives, hiérarchie d'objets."""
from __future__ import annotations

import bpy
import numpy as np
from mathutils import Vector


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


def box(size, location, mat=None, parent=None, bevel=0.0, name="box"):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        mod = o.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
    return _finish(o, mat, parent, smooth=bool(bevel))


def plane(size_xy, location, mat=None, parent=None, name="plane"):
    bpy.ops.mesh.primitive_plane_add(size=1, location=location)
    o = bpy.context.active_object
    o.name = name
    o.scale = (size_xy[0], size_xy[1], 1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return _finish(o, mat, parent)


def sphere(radius, location, mat=None, parent=None, scale=(1, 1, 1), name="sphere"):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=location, segments=16, ring_count=8)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    return _finish(o, mat, parent, smooth=True)


def cylinder(radius, depth, location, rotation=(0, 0, 0), mat=None, parent=None, verts=12, name="cyl"):
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=depth, location=location,
                                        rotation=rotation, vertices=verts)
    o = bpy.context.active_object
    o.name = name
    return _finish(o, mat, parent, smooth=True)


def tube(p0, p1, radius, mat=None, parent=None, verts=8, name="tube"):
    """Cylindre reliant deux points (membres, cadre de vélo...)."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    if d.length < 1e-6:
        return None
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=d.length, location=(p0 + p1) / 2, vertices=verts)
    o = bpy.context.active_object
    o.name = name
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = d.to_track_quat("Z", "Y")
    return _finish(o, mat, parent, smooth=True)


def torus(major, minor, location, rotation, mat=None, parent=None, name="torus"):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor, location=location,
                                     rotation=rotation, major_segments=24, minor_segments=6)
    o = bpy.context.active_object
    o.name = name
    return _finish(o, mat, parent, smooth=True)


def meshes_under(root) -> list:
    """Tous les objets maillés descendant d'un objet racine."""
    out, stack = [], [root]
    while stack:
        o = stack.pop()
        if o.type == "MESH":
            out.append(o)
        stack.extend(o.children)
    return out


def pick(rng, palette: dict):
    """Tire une valeur dans {valeur: poids}."""
    keys = list(palette)
    w = np.array([palette[k] for k in keys], float)
    return keys[rng.choice(len(keys), p=w / w.sum())]
