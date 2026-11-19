"""Figure docs/riders.png : vrais scans riggés posés sur des vélos (réels et procéduraux), par le code du moteur.

    uv run python docs/make_rider_figure.py

Même chemin que le rendu (AssetLibrary3D.rider : pose analytique + contrôle qualité) ; seules les poses acceptées
apparaissent. Rendu propre, avant dégradation capteur, vue de profil.
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_forge.render3d.assets import AssetLibrary3D  # noqa: E402
from dataset_forge.render3d.objects3d import build_bicycle  # noqa: E402

DOCS = Path(__file__).resolve().parent
TMP = Path("output/rider_figure")


def scene(cam_loc=(0.5, -4.6, 1.3), target=(0.25, 0, 0.9)):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 24
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = 300, 300
    sc.view_settings.view_transform = "AgX"
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    bpy.ops.mesh.primitive_plane_add(size=60)
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.location = cam_loc
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    sun = bpy.data.objects.new("s", bpy.data.lights.new("s", "SUN"))
    sc.collection.objects.link(sun)
    sun.rotation_euler = (0.7, 0.2, 0.6)
    sun.data.energy = 3.0


def main(n=8, seed=4):
    lib = AssetLibrary3D("assets", ["bicycle"])
    rng = np.random.default_rng(seed)
    TMP.mkdir(parents=True, exist_ok=True)
    tiles, tries = [], 0
    while len(tiles) < n and tries < 40:
        tries += 1
        bpy.ops.wm.read_factory_settings(use_empty=True)
        got = {}
        ctx = {"rider_probability": 1.0, "rider_fn": lambda root, meta: got.setdefault("h", lib.rider(root, meta, rng, 1.0))}
        if tries % 2:  # alterner vélos réels et procéduraux
            built, _ = lib.build("bicycle", rng, ctx)
        else:
            built = build_bicycle(rng, ctx)
        if not got.get("h"):
            continue  # pose refusée par le contrôle qualité : cycliste procédural, pas montré ici
        scene()
        f = TMP / f"r{len(tiles)}.png"
        bpy.context.scene.render.filepath = str(f.resolve())
        bpy.ops.render.render(write_still=True)
        tiles.append(Image.open(f).convert("RGB"))
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    sheet = Image.new("RGB", (len(tiles) * 306 - 6, 300), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * 306, 0))
    ImageDraw.Draw(sheet).text((6, 4), "vrais scans, pose calculée sur le vélo (avant dégradation)", fill=(20, 20, 20), font=font)
    sheet.save(DOCS / "riders.png", optimize=True)
    print(f"docs/riders.png : {len(tiles)} cyclistes ({tries} essais)")


if __name__ == "__main__":
    main()
