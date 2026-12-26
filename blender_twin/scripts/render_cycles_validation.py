#!/usr/bin/env python3
"""Render Cycles ray-traced validation images (Daylight + Golden Hour) from Casablanca_TwinCenter_100m_Hero.blend."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Euler

ROOT = Path("/home/antigravity/casa3d-pipeline/blender_twin")
BLEND_PATH = ROOT / "output/Casablanca_TwinCenter_100m_Hero.blend"
HDRI_DIR = ROOT / "textures/hdri"
RENDER_DIR = ROOT / "renders"
RENDER_DIR.mkdir(parents=True, exist_ok=True)


def set_mood(scene, mood: str):
    world = scene.world
    nt = world.node_tree
    env = next((n for n in nt.nodes if n.type == "TEX_ENVIRONMENT"), None)
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
    mapping = next((n for n in nt.nodes if n.type == "MAPPING"), None)
    sun = bpy.data.objects.get("Sun_Casablanca")

    if mood == "golden":
        p = HDRI_DIR / "belfast_sunset_puresky_2k.exr"
        if env and p.exists():
            img = bpy.data.images.load(str(p), check_existing=True)
            img.colorspace_settings.name = "Linear Rec.709"
            env.image = img
        if mapping:
            mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(155.0))
        if bg:
            bg.inputs["Strength"].default_value = 1.15
        if sun:
            sun.data.energy = 4.6
            sun.data.color = (1.0, 0.68, 0.38)
            sun.rotation_euler = Euler((math.radians(76.0), 0.0, math.radians(248.0)), "XYZ")
        scene.view_settings.exposure = -0.10
    else:
        p = HDRI_DIR / "kloofendal_48d_partly_cloudy_puresky_2k.exr"
        if env and p.exists():
            img = bpy.data.images.load(str(p), check_existing=True)
            img.colorspace_settings.name = "Linear Rec.709"
            env.image = img
        if mapping:
            mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(65.0))
        if bg:
            bg.inputs["Strength"].default_value = 1.05
        if sun:
            sun.data.energy = 3.6
            sun.data.color = (1.0, 0.95, 0.86)
            sun.rotation_euler = Euler((math.radians(44.0), 0.0, math.radians(215.0)), "XYZ")
        scene.view_settings.exposure = -0.25


def main():
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    mode = args[0] if args else "draft"
    if mode == "final":
        res_x, res_y, samples = 1280, 720, 44
    else:
        res_x, res_y, samples = 960, 540, 28

    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.032 if mode == "draft" else 0.022
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92

    jobs = [
        ("Cam_01_Hero_Aller_TwinCenter", "day", "01_hero_aller_day.jpg"),
        ("Cam_02_North_Storefronts", "day", "02_north_storefronts.jpg"),
        ("Cam_03_Retour_Massira", "day", "03_retour_massira.jpg"),
        ("Cam_04_TwinCenter_Plaza", "day", "04_twincenter_plaza.jpg"),
        ("Cam_05_Chajarati_Pit_Closeup", "day", "05_chajarati_pit_closeup.jpg"),
        ("Cam_06_Drone_Mairie_Oblique", "day", "06_drone_mairie_oblique.jpg"),
        ("Cam_01_Hero_Aller_TwinCenter", "golden", "07_hero_golden_hour.jpg"),
    ]

    for cam_name, mood, out_name in jobs:
        cam = bpy.data.objects.get(cam_name)
        if not cam:
            print(f"[SKIP] Missing camera {cam_name}")
            continue
        t0 = time.time()
        set_mood(scene, mood)
        scene.camera = cam
        out_path = RENDER_DIR / out_name
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"RENDERED {out_name} ({res_x}x{res_y}, {samples}spp) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
