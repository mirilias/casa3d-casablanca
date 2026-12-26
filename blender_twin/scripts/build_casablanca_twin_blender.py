#!/usr/bin/env python3
"""Casa3D × Chajarati — Hero Architectural Digital Twin (Blender 4.2 LTS + UE5 Ready).

Builds a true 1:1 metric, gravity-flat (Z=0 ENU), modular ArchViz 3D scene of
Casablanca Twin Center <-> Boulevard Al Massira Al Khadra (120m hero corridor +
250m real OpenStreetMap context city) using:
  - Exact OpenStreetMap building footprints & road alignments
  - Faithful Ricardo Bofill Twin Center 115m Twin Towers & V-shaped shopping podium
  - Real 3D relief facades (recessed windows, balconies, shopfronts, crisp 2K signage)
  - Real CC0 2K Poly Haven PBR materials (asphalt, pavers, plaster, concrete, granite, palm bark)
  - 24 botanical Casablanca palms (Washingtonia robusta / Phoenix canariensis) + 3D Chajarati pits
  - Casablanca burgundy-red sawtooth crosswalks, streetlights, Moroccan flag & red Petit Taxis

Run inside Blender 4.2 LTS:
  /home/antigravity/tools/blender/blender -b --python build_casablanca_twin_blender.py
"""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

ROOT = Path("/home/antigravity/casa3d-pipeline/blender_twin")
OSM_PATH = ROOT / "refs/twin_center_osm.json"
PBR_DIR = ROOT / "textures/pbr"
SIGN_DIR = ROOT / "textures/signage"
HDRI_DIR = ROOT / "textures/hdri"
OUT_DIR = ROOT / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Origin (metric ENU, Z=0 flat) centered along Twin Center <-> Bd Al Massira
LAT0, LON0 = 33.58670, -7.63280
M_PER_LAT = 111132.0
M_PER_LON = 111320.0 * math.cos(math.radians(LAT0))


def latlon_to_xy(lat: float, lon: float) -> tuple[float, float]:
    return (lon - LON0) * M_PER_LON, (lat - LAT0) * M_PER_LAT


def xy_to_latlon(x: float, y: float) -> tuple[float, float]:
    return LAT0 + y / M_PER_LAT, LON0 + x / M_PER_LON


# Exact Bd Al Massira Al Khadra centerline function (verified from OSM polyline)
MASSIRA_PTS = [
    (-212.6, 2.2),
    (-183.6, 3.6),
    (-116.3, 9.5),
    (-79.6, 13.0),
    (-57.3, 15.6),
    (18.4, 25.2),
    (66.0, 32.7),
    (88.3, 34.8),
    (155.0, 41.0),
]


def massira_y_and_dir(x: float) -> tuple[float, Vector]:
    for i in range(len(MASSIRA_PTS) - 1):
        x0, y0 = MASSIRA_PTS[i]
        x1, y1 = MASSIRA_PTS[i + 1]
        if x0 <= x <= x1 or (i == 0 and x < x0) or (i == len(MASSIRA_PTS) - 2 and x > x1):
            t = (x - x0) / max(1e-6, x1 - x0)
            y = y0 + t * (y1 - y0)
            d = Vector((x1 - x0, y1 - y0, 0.0)).normalized()
            return y, d
    return 22.0, Vector((0.99, 0.13, 0.0)).normalized()


# ============================================================
# Scene Reset & Modular Collections (UE5-Ready Hierarchy)
# ============================================================
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 8

    # Cinema-grade AgX color management for natural sunlit Casablanca highlights
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.15
    scene.view_settings.gamma = 1.0
    return scene


COLLECTIONS: dict[str, bpy.types.Collection] = {}


def get_col(name: str) -> bpy.types.Collection:
    if name not in COLLECTIONS:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
        COLLECTIONS[name] = c
    return COLLECTIONS[name]


def link_obj(obj: bpy.types.Object, col_name: str):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    get_col(col_name).objects.link(obj)
    return obj


# ============================================================
# Image Loader & CC0 PBR Material Library
# ============================================================
_IMG_CACHE: dict[str, bpy.types.Image] = {}


def load_img(path: Path, colorspace: str = "sRGB") -> bpy.types.Image | None:
    key = f"{path}|{colorspace}"
    if key in _IMG_CACHE:
        return _IMG_CACHE[key]
    if not path.exists():
        print(f"[WARN] Missing texture: {path}")
        return None
    img = bpy.data.images.load(str(path), check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    _IMG_CACHE[key] = img
    return img


def make_pbr_mat(
    name: str,
    asset: str,
    *,
    uv_scale: float = 0.35,
    tint: tuple[float, float, float] | None = None,
    tint_fac: float = 0.35,
    rough_mult: float = 1.0,
    normal_strength: float = 0.8,
    metallic: float = 0.0,
    use_box_proj: bool = True,
) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    if use_box_proj:
        nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    else:
        nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    adir = PBR_DIR / asset
    diff_path = next(adir.glob(f"{asset}_Diffuse.*"), None)
    rough_path = next(adir.glob(f"{asset}_Rough.*"), None)
    nor_path = next(adir.glob(f"{asset}_nor_gl.*"), None)

    if diff_path:
        t_diff = nt.nodes.new("ShaderNodeTexImage")
        t_diff.image = load_img(diff_path, "sRGB")
        if use_box_proj:
            t_diff.projection = "BOX"
            t_diff.projection_blend = 0.2
        nt.links.new(mapping.outputs["Vector"], t_diff.inputs["Vector"])
        if tint:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MIX"
            mix.inputs["Factor"].default_value = tint_fac
            mix.inputs[7].default_value = (*tint, 1.0)
            nt.links.new(t_diff.outputs["Color"], mix.inputs[6])
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        else:
            nt.links.new(t_diff.outputs["Color"], bsdf.inputs["Base Color"])
    elif tint:
        bsdf.inputs["Base Color"].default_value = (*tint, 1.0)

    if rough_path:
        t_rough = nt.nodes.new("ShaderNodeTexImage")
        t_rough.image = load_img(rough_path, "Non-Color")
        if use_box_proj:
            t_rough.projection = "BOX"
            t_rough.projection_blend = 0.2
        nt.links.new(mapping.outputs["Vector"], t_rough.inputs["Vector"])
        if abs(rough_mult - 1.0) > 1e-3:
            m = nt.nodes.new("ShaderNodeMath")
            m.operation = "MULTIPLY"
            m.use_clamp = True
            m.inputs[1].default_value = rough_mult
            nt.links.new(t_rough.outputs["Color"], m.inputs[0])
            nt.links.new(m.outputs["Value"], bsdf.inputs["Roughness"])
        else:
            nt.links.new(t_rough.outputs["Color"], bsdf.inputs["Roughness"])

    if nor_path:
        t_nor = nt.nodes.new("ShaderNodeTexImage")
        t_nor.image = load_img(nor_path, "Non-Color")
        if use_box_proj:
            t_nor.projection = "BOX"
            t_nor.projection_blend = 0.2
        nt.links.new(mapping.outputs["Vector"], t_nor.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = normal_strength
        nt.links.new(t_nor.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_solid_mat(
    name: str,
    rgba: tuple[float, float, float, float],
    *,
    roughness: float = 0.45,
    metallic: float = 0.0,
    coat: float = 0.0,
    emission: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if coat > 0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if emission and emission_strength > 0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_glass_mat(
    name: str,
    tint: tuple[float, float, float] = (0.42, 0.62, 0.72),
    *,
    roughness: float = 0.04,
    alpha: float = 0.34,
) -> bpy.types.Material:
    """Architectural thin-pane glass with realistic sky reflections & see-through interior visibility."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (
        min(1.0, tint[0] + 0.35),
        min(1.0, tint[1] + 0.30),
        min(1.0, tint[2] + 0.25),
        1.0,
    )
    glossy = nt.nodes.new("ShaderNodeBsdfPrincipled")
    glossy.inputs["Base Color"].default_value = (*tint, 1.0)
    glossy.inputs["Metallic"].default_value = 0.25
    glossy.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in glossy.inputs:
        glossy.inputs["Coat Weight"].default_value = 1.0
        glossy.inputs["Coat Roughness"].default_value = 0.02

    fresnel = nt.nodes.new("ShaderNodeLayerWeight")
    fresnel.inputs["Blend"].default_value = alpha
    nt.links.new(fresnel.outputs["Facing"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(glossy.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_image_mat(
    name: str,
    img_path: Path,
    *,
    roughness: float = 0.28,
    metallic: float = 0.05,
    emission_strength: float = 0.0,
    alpha_clip: bool = False,
    subsurface: float = 0.0,
    uv_scale: float = 1.0,
) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if subsurface > 0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface
        bsdf.inputs["Subsurface Scale"].default_value = 0.05
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = load_img(img_path, "sRGB")
    if abs(uv_scale - 1.0) > 1e-4:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if emission_strength > 0:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if alpha_clip:
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    return mat


def init_material_library() -> dict[str, bpy.types.Material]:
    M = {}
    # Roadways, sidewalks & granite
    M["asphalt"] = make_pbr_mat("M_Road_Asphalt", "asphalt_02", uv_scale=0.18, tint=(0.14, 0.145, 0.155), tint_fac=0.30, rough_mult=1.08, normal_strength=0.95)
    M["sidewalk"] = make_pbr_mat("M_Sidewalk_Tiles", "pavement_02", uv_scale=0.35, tint=(0.76, 0.72, 0.66), tint_fac=0.45, rough_mult=0.95, normal_strength=0.75)
    M["sidewalk_red"] = make_pbr_mat("M_Sidewalk_Terracotta", "brick_pavement_03", uv_scale=0.45, tint=(0.56, 0.28, 0.24), tint_fac=0.52, rough_mult=1.0, normal_strength=0.8)
    M["plaza_granite"] = make_pbr_mat("M_TwinCenter_Plaza", "granite_tile", uv_scale=0.32, tint=(0.78, 0.75, 0.70), tint_fac=0.38, rough_mult=0.68, normal_strength=0.55)
    M["curb_granite"] = make_pbr_mat("M_Granite_Curb", "granite_tile", uv_scale=0.65, tint=(0.44, 0.44, 0.45), tint_fac=0.45, rough_mult=0.85, normal_strength=0.65)
    M["marble_cream"] = make_pbr_mat("M_Marble_Cream", "marble_01", uv_scale=0.38, tint=(0.88, 0.84, 0.76), tint_fac=0.35, rough_mult=0.42, normal_strength=0.35)
    M["marble_dark"] = make_pbr_mat("M_Marble_Dark", "marble_01", uv_scale=0.45, tint=(0.11, 0.12, 0.14), tint_fac=0.72, rough_mult=0.35, normal_strength=0.25)

    # Casablanca architectural walls
    M["twin_stone"] = make_pbr_mat("M_TwinCenter_Limestone", "concrete_layers_02", uv_scale=0.16, tint=(0.91, 0.88, 0.83), tint_fac=0.65, rough_mult=0.88, normal_strength=0.42)
    M["stucco_white"] = make_pbr_mat("M_Casa_Stucco_White", "white_plaster_02", uv_scale=0.25, tint=(0.92, 0.90, 0.86), tint_fac=0.48, rough_mult=0.95, normal_strength=0.45)
    M["stucco_cream"] = make_pbr_mat("M_Casa_Stucco_Cream", "beige_wall_001", uv_scale=0.25, tint=(0.86, 0.80, 0.70), tint_fac=0.45, rough_mult=0.95, normal_strength=0.50)
    M["stucco_sand"] = make_pbr_mat("M_Casa_Stucco_Sand", "beige_wall_001", uv_scale=0.22, tint=(0.79, 0.71, 0.59), tint_fac=0.52, rough_mult=0.95, normal_strength=0.50)
    M["stucco_grey"] = make_pbr_mat("M_Casa_Plaster_Grey", "plaster_grey_04", uv_scale=0.24, tint=(0.72, 0.73, 0.75), tint_fac=0.42, rough_mult=0.92, normal_strength=0.48)
    M["roof_concrete"] = make_pbr_mat("M_Roof_Concrete", "concrete_layers_02", uv_scale=0.20, tint=(0.56, 0.55, 0.53), tint_fac=0.50, rough_mult=1.05, normal_strength=0.6)
    M["context_facade"] = make_image_mat("M_Casa_Context_Facade", SIGN_DIR / "context_facade_casablanca.jpg", roughness=0.72, uv_scale=0.085)

    # Architectural glass & metals
    M["twin_glass"] = make_glass_mat("M_TwinCenter_Glass", (0.16, 0.36, 0.50), roughness=0.025, alpha=0.58)
    M["shop_glass"] = make_glass_mat("M_Shopfront_Glass", (0.82, 0.88, 0.92), roughness=0.02, alpha=0.18)
    M["window_glass"] = make_glass_mat("M_Apartment_Glass", (0.20, 0.30, 0.42), roughness=0.035, alpha=0.46)
    M["balcony_glass"] = make_glass_mat("M_Balcony_Glass", (0.34, 0.48, 0.54), roughness=0.04, alpha=0.34)

    M["mullion_white"] = make_solid_mat("M_Mullion_White", (0.88, 0.89, 0.90, 1.0), roughness=0.28, metallic=0.65)
    M["mullion_dark"] = make_solid_mat("M_Mullion_Anthracite", (0.09, 0.10, 0.12, 1.0), roughness=0.32, metallic=0.78)
    M["aldo_black"] = make_solid_mat("M_Aldo_MatteBlack", (0.045, 0.048, 0.055, 1.0), roughness=0.34, metallic=0.35, coat=0.25)
    M["planet_white"] = make_solid_mat("M_Planet_PanelWhite", (0.94, 0.95, 0.96, 1.0), roughness=0.26, metallic=0.12, coat=0.20)
    M["planet_orange"] = make_solid_mat("M_Planet_Orange", (0.86, 0.28, 0.08, 1.0), roughness=0.35)
    M["lcw_blue"] = make_solid_mat("M_LCW_RoyalBlue", (0.04, 0.22, 0.58, 1.0), roughness=0.30, metallic=0.15)
    M["gold_trim"] = make_solid_mat("M_Gold_Champagne", (0.76, 0.58, 0.28, 1.0), roughness=0.24, metallic=0.88)
    M["cast_iron"] = make_solid_mat("M_CastIron_Dark", (0.11, 0.12, 0.13, 1.0), roughness=0.48, metallic=0.82)
    M["steel_pole"] = make_solid_mat("M_Galvanized_Steel", (0.58, 0.61, 0.64, 1.0), roughness=0.30, metallic=0.88)
    M["soil_dark"] = make_solid_mat("M_TreePit_Soil", (0.14, 0.10, 0.07, 1.0), roughness=0.95)
    M["road_white"] = make_solid_mat("M_Road_PaintWhite", (0.86, 0.86, 0.84, 1.0), roughness=0.72)
    M["road_yellow"] = make_solid_mat("M_Road_PaintYellow", (0.85, 0.64, 0.12, 1.0), roughness=0.68)
    M["led_warm"] = make_solid_mat("M_LED_Warm", (1.0, 0.92, 0.78, 1.0), roughness=0.1, emission=(1.0, 0.90, 0.72), emission_strength=4.5)
    M["traffic_red"] = make_solid_mat("M_Traffic_Red", (0.95, 0.10, 0.06, 1.0), emission=(1.0, 0.08, 0.04), emission_strength=6.0)
    M["traffic_green"] = make_solid_mat("M_Traffic_Green", (0.08, 0.92, 0.32, 1.0), emission=(0.06, 1.0, 0.28), emission_strength=6.0)
    M["umbrella_cream"] = make_solid_mat("M_Cafe_Umbrella", (0.92, 0.87, 0.76, 1.0), roughness=0.78)
    M["umbrella_bordeaux"] = make_solid_mat("M_Cafe_Umbrella_Red", (0.42, 0.08, 0.10, 1.0), roughness=0.75)

    # Botanical palm materials
    M["palm_bark"] = make_pbr_mat("M_Palm_Bark", "palm_tree_bark", uv_scale=1.0, tint=(0.45, 0.37, 0.29), tint_fac=0.22, rough_mult=1.0, normal_strength=1.1, use_box_proj=False)
    M["palm_collar"] = make_solid_mat("M_Palm_DryCollar", (0.36, 0.27, 0.16, 1.0), roughness=0.92)
    M["palm_frond"] = make_image_mat("M_Palm_Frond", SIGN_DIR / "palm_frond_alpha.png", roughness=0.42, alpha_clip=True, subsurface=0.26)

    # Signage, interiors & street markings
    M["crosswalk"] = make_image_mat("M_Casa_Crosswalk", SIGN_DIR / "casablanca_crosswalk.jpg", roughness=0.82)
    M["flag_ma"] = make_image_mat("M_Morocco_Flag", SIGN_DIR / "morocco_flag.jpg", roughness=0.74, subsurface=0.18)
    M["int_office"] = make_image_mat("M_Interior_Office", SIGN_DIR / "office_interior_grid.jpg", roughness=0.75, emission_strength=0.14)
    M["int_twin_tower"] = make_image_mat("M_Interior_TwinTower", SIGN_DIR / "office_interior_grid.jpg", roughness=0.75, emission_strength=0.12, uv_scale=0.072)
    for k in ("fashion", "sport", "luxury", "cafe", "bank"):
        M[f"int_{k}"] = make_image_mat(f"M_Interior_{k}", SIGN_DIR / f"interior_{k}.jpg", roughness=0.58, emission_strength=1.18)
    for s in (
        "twin_center", "kenzi_tower", "aldo", "planet_sport", "lc_waikiki",
        "zara", "casablanca_center", "intimissimi", "venezia_ice", "sidi_ali",
        "attijariwafa", "maroc_telecom", "winxo",
    ):
        M[f"sign_{s}"] = make_image_mat(f"M_Sign_{s}", SIGN_DIR / f"sign_{s}.jpg", roughness=0.22, metallic=0.06, emission_strength=0.45)

    # Automotive paints (Casablanca red Petit Taxi + modern metallic cars)
    M["car_taxi_red"] = make_solid_mat("M_Car_PetitTaxi_Red", (0.72, 0.05, 0.045, 1.0), roughness=0.12, metallic=0.28, coat=1.0)
    M["car_white"] = make_solid_mat("M_Car_PearlWhite", (0.88, 0.89, 0.91, 1.0), roughness=0.12, metallic=0.18, coat=1.0)
    M["car_silver"] = make_solid_mat("M_Car_MetallicSilver", (0.60, 0.63, 0.68, 1.0), roughness=0.14, metallic=0.85, coat=1.0)
    M["car_navy"] = make_solid_mat("M_Car_DeepNavy", (0.04, 0.08, 0.20, 1.0), roughness=0.12, metallic=0.68, coat=1.0)
    M["car_black"] = make_solid_mat("M_Car_ObsidianBlack", (0.025, 0.028, 0.036, 1.0), roughness=0.10, metallic=0.48, coat=1.0)
    M["car_glass"] = make_solid_mat("M_Car_TintedGlass", (0.025, 0.04, 0.058, 1.0), roughness=0.02, metallic=0.18, coat=1.0)
    M["car_tire"] = make_solid_mat("M_Car_Rubber", (0.045, 0.045, 0.05, 1.0), roughness=0.84)
    M["car_headlight"] = make_solid_mat("M_Car_Headlight", (1.0, 0.97, 0.90, 1.0), emission=(1.0, 0.96, 0.88), emission_strength=4.5)
    M["car_taillight"] = make_solid_mat("M_Car_Taillight", (0.85, 0.03, 0.02, 1.0), emission=(1.0, 0.04, 0.02), emission_strength=4.0)
    return M


# ============================================================
# Clean BMesh Architectural Geometry Primitives
# ============================================================
def add_box(
    bm: bmesh.types.BMesh,
    center: Vector,
    size: Vector,
    mat_idx: int = 0,
    rot_z: float = 0.0,
    uv_unit: bool = False,
):
    """Add an oriented box into a bmesh with clean planar UVs & material index."""
    sx, sy, sz = size.x * 0.5, size.y * 0.5, size.z * 0.5
    local_pts = [
        Vector((-sx, -sy, -sz)), Vector((sx, -sy, -sz)),
        Vector((sx, sy, -sz)), Vector((-sx, sy, -sz)),
        Vector((-sx, -sy, sz)), Vector((sx, -sy, sz)),
        Vector((sx, sy, sz)), Vector((-sx, sy, sz)),
    ]
    R = Matrix.Rotation(rot_z, 3, "Z")
    verts = [bm.verts.new(center + R @ p) for p in local_pts]
    faces_idx = [
        (0, 3, 2, 1),  # bottom
        (4, 5, 6, 7),  # top
        (0, 1, 5, 4),  # front (-Y)
        (2, 3, 7, 6),  # back (+Y)
        (1, 2, 6, 5),  # right (+X)
        (3, 0, 4, 7),  # left (-X)
    ]
    uv_layer = bm.loops.layers.uv.verify()
    for fi, idxs in enumerate(faces_idx):
        f = bm.faces.new([verts[i] for i in idxs])
        f.material_index = mat_idx
        if uv_unit:
            uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        else:
            w = size.x if fi in (0, 1, 2, 3) else size.y
            h = size.y if fi in (0, 1) else size.z
            uvs = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
        for lp, uv in zip(f.loops, uvs):
            lp[uv_layer].uv = uv


def add_quad_uv(
    bm: bmesh.types.BMesh,
    p0: Vector,
    p1: Vector,
    p2: Vector,
    p3: Vector,
    mat_idx: int,
    uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
):
    uv_layer = bm.loops.layers.uv.verify()
    vs = [bm.verts.new(p) for p in (p0, p1, p2, p3)]
    f = bm.faces.new(vs)
    f.material_index = mat_idx
    for lp, uv in zip(f.loops, uvs):
        lp[uv_layer].uv = uv
    return f


def finalize_bmesh(name: str, bm: bmesh.types.BMesh, materials: list[bpy.types.Material], col_name: str, smooth: bool = False):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for mat in materials:
        mesh.materials.append(mat)
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    obj = bpy.data.objects.new(name, mesh)
    return link_obj(obj, col_name)


def extrude_polygon_prism(
    bm: bmesh.types.BMesh,
    pts_2d: list[tuple[float, float]],
    z0: float,
    z1: float,
    wall_mat: int,
    roof_mat: int,
):
    """Extrude a clean 2D polygon prism (CCW ensured) with proper wall & roof UVs."""
    if len(pts_2d) >= 2 and pts_2d[0] == pts_2d[-1]:
        pts_2d = pts_2d[:-1]
    if len(pts_2d) < 3:
        return
    # Ensure counter-clockwise winding
    area = 0.0
    for i in range(len(pts_2d)):
        x0, y0 = pts_2d[i]
        x1, y1 = pts_2d[(i + 1) % len(pts_2d)]
        area += x0 * y1 - x1 * y0
    if area < 0:
        pts_2d = list(reversed(pts_2d))

    uv_layer = bm.loops.layers.uv.verify()
    bot = [bm.verts.new(Vector((x, y, z0))) for x, y in pts_2d]
    top = [bm.verts.new(Vector((x, y, z1))) for x, y in pts_2d]
    n = len(pts_2d)
    for i in range(n):
        j = (i + 1) % n
        edge_len = math.hypot(pts_2d[j][0] - pts_2d[i][0], pts_2d[j][1] - pts_2d[i][1])
        f = bm.faces.new([bot[i], bot[j], top[j], top[i]])
        f.material_index = wall_mat
        uvs = [(0.0, 0.0), (edge_len, 0.0), (edge_len, z1 - z0), (0.0, z1 - z0)]
        for lp, uv in zip(f.loops, uvs):
            lp[uv_layer].uv = uv
    try:
        ft = bm.faces.new(top)
        ft.material_index = roof_mat
        for lp in ft.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 0.2, lp.vert.co.y * 0.2)
    except ValueError:
        pass


# ============================================================
# 1. Ground, Exact OSM Roads, Beveled Sidewalks & Crosswalks
# ============================================================
def add_road_strip(bm: bmesh.types.BMesh, pts: list[tuple[float, float]], half_w: float, z: float, mat_idx: int):
    """Build a continuous mitred road quad-strip ribbon with ZERO overlapping Z-fighting seams."""
    uv_layer = bm.loops.layers.uv.verify()
    if len(pts) < 2:
        return
    left_vs = []
    right_vs = []
    dists = [0.0]
    for i in range(len(pts)):
        p = Vector((pts[i][0], pts[i][1], z))
        if i == 0:
            d = (Vector((pts[1][0], pts[1][1], z)) - p).normalized()
        elif i == len(pts) - 1:
            d = (p - Vector((pts[i - 1][0], pts[i - 1][1], z))).normalized()
        else:
            d0 = (p - Vector((pts[i - 1][0], pts[i - 1][1], z))).normalized()
            d1 = (Vector((pts[i + 1][0], pts[i + 1][1], z))).normalized()
            d = (d0 + d1)
            d = d.normalized() if d.length > 1e-4 else d1
        n = Vector((-d.y, d.x, 0.0))
        right_vs.append(bm.verts.new(p - n * half_w))
        left_vs.append(bm.verts.new(p + n * half_w))
        if i > 0:
            dists.append(dists[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))

    for i in range(len(pts) - 1):
        f = bm.faces.new([right_vs[i], right_vs[i + 1], left_vs[i + 1], left_vs[i]])
        f.material_index = mat_idx
        uvs = [
            (dists[i] * 0.2, 0.0),
            (dists[i + 1] * 0.2, 0.0),
            (dists[i + 1] * 0.2, half_w * 0.4),
            (dists[i] * 0.2, half_w * 0.4),
        ]
        for lp, uv in zip(f.loops, uvs):
            lp[uv_layer].uv = uv


def build_roads_and_sidewalks(M: dict[str, bpy.types.Material]):
    # 1A. Extended urban ground deck & asphalt roadways
    bm = bmesh.new()
    mats = [M["sidewalk"], M["asphalt"], M["curb_granite"], M["sidewalk_red"], M["plaza_granite"], M["road_white"], M["road_yellow"], M["crosswalk"]]

    # Continuous base asphalt plane at Z = -0.02 covering ±480m (never shows horizon cutoff!)
    add_quad_uv(
        bm,
        Vector((-480, -480, -0.02)), Vector((480, -480, -0.02)),
        Vector((480, 480, -0.02)), Vector((-480, 480, -0.02)),
        mat_idx=1,
        uvs=[(0, 0), (160, 0), (160, 160), (0, 160)],
    )

    # Hero Boulevard Al Massira Al Khadra seamless welded asphalt ribbon at Z = 0.0
    add_road_strip(bm, MASSIRA_PTS, half_w=9.2, z=0.0, mat_idx=1)

    # Boulevard Mohamed Zerktouni (exact OSM diagonal corridor east of Twin Center)
    zerktouni_pts = [(-80.0, 210.0), (18.0, 92.0), (49.3, 46.8), (66.0, 32.7), (88.3, 34.8), (132.3, 6.4), (210.0, -48.0)]
    add_road_strip(bm, zerktouni_pts, half_w=11.5, z=0.002, mat_idx=1)

    # Rue El Messaoudi (North side street right by ALDO) & Rue Assad Ibn Zorara (South side street by Venezia Ice)
    add_road_strip(bm, [(-79.6, 13.0), (-80.9, 29.0), (-93.2, 45.4), (-145.0, 114.0)], half_w=5.5, z=0.003, mat_idx=1)
    add_road_strip(bm, [(-79.6, 13.0), (-85.6, -0.8), (-90.4, -9.3), (-118.0, -36.0)], half_w=5.5, z=0.003, mat_idx=1)

    # Raised beveled sidewalks (Z = 0.0 to 0.16m) along BOTH sides of Bd Al Massira!
    def build_sidewalk_strip(x_start: float, x_end: float, side: int, inner_off: float, outer_off: float, tile_mat: int = 0, border_mat: int = 3):
        steps = max(4, int((x_end - x_start) / 8.0))
        xs = [x_start + (x_end - x_start) * i / steps for i in range(steps + 1)]
        inner_pts = []
        outer_pts = []
        for x in xs:
            ym, d = massira_y_and_dir(x)
            n = Vector((-d.y, d.x, 0.0)) * side
            inner_pts.append((x + n.x * inner_off, ym + n.y * inner_off))
            outer_pts.append((x + n.x * outer_off, ym + n.y * outer_off))
        poly = inner_pts + list(reversed(outer_pts))
        extrude_polygon_prism(bm, poly, 0.0, 0.16, wall_mat=2, roof_mat=tile_mat)

        # Signature beveled dark granite curbstone along the street edge (0.34m wide, Z=0.172)
        curb_in = []
        curb_out = []
        for x in xs:
            ym, d = massira_y_and_dir(x)
            n = Vector((-d.y, d.x, 0.0)) * side
            curb_in.append((x + n.x * inner_off, ym + n.y * inner_off))
            curb_out.append((x + n.x * (inner_off + 0.34), ym + n.y * (inner_off + 0.34)))
        extrude_polygon_prism(bm, curb_in + list(reversed(curb_out)), 0.0, 0.172, wall_mat=2, roof_mat=2)

        # Decorative terracotta/red Casablanca promenade border stripe (0.9m wide near curb)
        b_in, b_out = [], []
        for x in xs:
            ym, d = massira_y_and_dir(x)
            n = Vector((-d.y, d.x, 0.0)) * side
            b_in.append((x + n.x * (inner_off + 0.55), ym + n.y * (inner_off + 0.55)))
            b_out.append((x + n.x * (inner_off + 1.45), ym + n.y * (inner_off + 1.45)))
        extrude_polygon_prism(bm, b_in + list(reversed(b_out)), 0.155, 0.168, wall_mat=border_mat, roof_mat=border_mat)

    build_sidewalk_strip(-195.0, -87.0, side=+1, inner_off=9.2, outer_off=95.0, tile_mat=0)
    build_sidewalk_strip(-73.5, 44.0, side=+1, inner_off=9.2, outer_off=95.0, tile_mat=0)
    build_sidewalk_strip(-195.0, -90.0, side=-1, inner_off=9.2, outer_off=95.0, tile_mat=0)
    build_sidewalk_strip(-74.0, -24.0, side=-1, inner_off=9.2, outer_off=85.0, tile_mat=0)
    build_sidewalk_strip(-24.0, 96.0, side=-1, inner_off=9.2, outer_off=105.0, tile_mat=4, border_mat=2)

    # Central Casablanca boulevard lane markings (dashed white lines + double center line)
    for x in range(-180, 110, 6):
        if -87 <= x <= -72 or 52 <= x <= 84:
            continue
        ym, d = massira_y_and_dir(float(x))
        ang = math.atan2(d.y, d.x)
        n = Vector((-d.y, d.x, 0.0))
        add_box(bm, Vector((x, ym, 0.012)) + n * 0.14, Vector((5.8, 0.12, 0.008)), mat_idx=5, rot_z=ang)
        add_box(bm, Vector((x, ym, 0.012)) - n * 0.14, Vector((5.8, 0.12, 0.008)), mat_idx=5, rot_z=ang)
        if (x // 6) % 2 == 0:
            add_box(bm, Vector((x, ym, 0.012)) + n * 4.4, Vector((3.2, 0.12, 0.008)), mat_idx=5, rot_z=ang)
            add_box(bm, Vector((x, ym, 0.012)) - n * 4.4, Vector((3.2, 0.12, 0.008)), mat_idx=5, rot_z=ang)

    # 2 Iconic Casablanca Burgundy-Red Sawtooth Pedestrian Crosswalks (white zebra bars aligned along traffic!)
    for cx_x in (-74.5, 48.0):
        ym, d = massira_y_and_dir(cx_x)
        ang = math.atan2(d.y, d.x)
        R = Matrix.Rotation(ang, 3, "Z")
        cw_w, cw_l = 4.6, 17.8
        p0 = Vector((cx_x, ym, 0.016)) + R @ Vector((-cw_w / 2, -cw_l / 2, 0))
        p1 = Vector((cx_x, ym, 0.016)) + R @ Vector((cw_w / 2, -cw_l / 2, 0))
        p2 = Vector((cx_x, ym, 0.016)) + R @ Vector((cw_w / 2, cw_l / 2, 0))
        p3 = Vector((cx_x, ym, 0.016)) + R @ Vector((-cw_w / 2, cw_l / 2, 0))
        add_quad_uv(bm, p0, p1, p2, p3, mat_idx=7, uvs=[(0.0, 0.0), (1.0, 0.0), (1.0, 2.5), (0.0, 2.5)])

    # Stop bars right before crosswalks
    for sx_x, off_y in ((-78.5, -4.5), (-70.2, 4.5), (43.8, -4.5)):
        ym, d = massira_y_and_dir(sx_x)
        ang = math.atan2(d.y, d.x)
        n = Vector((-d.y, d.x, 0.0))
        add_box(bm, Vector((sx_x, ym, 0.015)) + n * off_y, Vector((0.45, 8.2, 0.008)), mat_idx=5, rot_z=ang)

    finalize_bmesh("SM_Roads_Sidewalks_Massira", bm, mats, "01_Ground_Roads_Sidewalks")


# ============================================================
# 2. Ricardo Bofill's Iconic Casablanca Twin Center (115m Towers + Podium)
# ============================================================
def build_twin_center_tower(
    name: str,
    center_xy: tuple[float, float],
    width_x: float,
    depth_y: float,
    rot_z: float,
    height_m: float,
    M: dict[str, bpy.types.Material],
    crown_sign_mat: bpy.types.Material,
):
    """Faithful architectural model of Ricardo Bofill's Twin Center tower (28 levels, 115m):
    - Monumental limestone corner pylons & paired vertical pilasters
    - 4 stacked 5-story reflective curtain-wall tiers with crisp white mullions
    - Bofill's signature solid stone mezzanine spandrel bands punched with 3 square windows
    - Crown panoramic Bar-28 loggia, stepped cornice & mechanical penthouse
    """
    bm = bmesh.new()
    mats = [
        M["twin_stone"],     # 0
        M["twin_glass"],     # 1
        M["mullion_white"],  # 2
        M["int_twin_tower"], # 3 properly scaled office interior grid
        M["marble_dark"],    # 4
        M["gold_trim"],      # 5
        M["roof_concrete"],  # 6
        crown_sign_mat,      # 7
        M["mullion_dark"],   # 8
    ]

    z0 = 0.16
    H = height_m
    W, D = width_x, depth_y

    # Inner recessed core carrying office interior glow behind physical glass
    add_box(bm, Vector((0, 0, z0 + H * 0.5)), Vector((W - 1.1, D - 1.1, H - 0.5)), mat_idx=3)

    # Continuous reflective curtain glass recessed 0.42m inside the limestone piers
    add_box(bm, Vector((0, 0, z0 + H * 0.5)), Vector((W - 0.52, D - 0.52, H - 1.2)), mat_idx=1)

    # 4 Monumental corner limestone pylons (L-shaped architectural corner piers, proud of glass)
    pw = 3.45
    pt = 0.95
    for sx in (-1, 1):
        for sy in (-1, 1):
            add_box(bm, Vector((sx * (W * 0.5 - pw * 0.5 + 0.08), sy * (D * 0.5 - pt * 0.5 + 0.08), z0 + H * 0.5)),
                    Vector((pw, pt, H)), mat_idx=0)
            add_box(bm, Vector((sx * (W * 0.5 - pt * 0.5 + 0.08), sy * (D * 0.5 - pw * 0.5 + 0.08), z0 + H * 0.5)),
                    Vector((pt, pw, H)), mat_idx=0)
            add_box(bm, Vector((sx * (W * 0.5 + 0.06), sy * (D * 0.5 + 0.06), z0 + H * 0.5)),
                    Vector((0.35, 0.35, H + 0.4)), mat_idx=0)

    # Paired central vertical stone pilasters on all 4 facades (Bofill's 3 classical bays)
    for side in (-1, 1):
        for off in (-W * 0.165, W * 0.165):
            add_box(bm, Vector((off, side * (D * 0.5 - 0.18), z0 + H * 0.5)), Vector((1.25, 0.72, H)), mat_idx=0)
        for off in (-D * 0.165, D * 0.165):
            add_box(bm, Vector((side * (W * 0.5 - 0.18), off, z0 + H * 0.5)), Vector((0.72, 1.25, H)), mat_idx=0)

    # Floor-by-floor horizontal mullions & Bofill's iconic 5-story mezzanine bands with 3 square windows
    n_floors = 28
    fl_h = H / n_floors
    mezz_floors = {5, 11, 17, 23}

    for fl in range(n_floors):
        zf = z0 + fl * fl_h
        if fl in mezz_floors:
            add_box(bm, Vector((0, 0, zf + fl_h * 0.18)), Vector((W + 0.18, D + 0.18, fl_h * 0.38)), mat_idx=0)
            add_box(bm, Vector((0, 0, zf + fl_h * 0.84)), Vector((W + 0.18, D + 0.18, fl_h * 0.34)), mat_idx=0)
            for side in (-1, 1):
                for bx in (-W * 0.28, -W * 0.06, W * 0.06, W * 0.28):
                    add_box(bm, Vector((bx, side * (D * 0.5 - 0.12), zf + fl_h * 0.52)), Vector((0.72, 0.55, fl_h * 0.46)), mat_idx=0)
                for by in (-D * 0.28, -D * 0.06, D * 0.06, D * 0.28):
                    add_box(bm, Vector((side * (W * 0.5 - 0.12), by, zf + fl_h * 0.52)), Vector((0.55, 0.72, fl_h * 0.46)), mat_idx=0)
        else:
            add_box(bm, Vector((0, 0, zf)), Vector((W - 0.26, D - 0.26, 0.36)), mat_idx=2)
            add_box(bm, Vector((0, 0, zf + fl_h * 0.52)), Vector((W - 0.38, D - 0.38, 0.09)), mat_idx=2)

    # Fine vertical curtain-wall aluminum mullions across all 4 glass faces
    for side in (-1, 1):
        for k in range(-5, 6):
            vx = k * (W - 7.4) / 10.0
            add_box(bm, Vector((vx, side * (D * 0.5 - 0.21), z0 + H * 0.5)), Vector((0.11, 0.18, H - 1.2)), mat_idx=2)
            vy = k * (D - 7.4) / 10.0
            add_box(bm, Vector((side * (W * 0.5 - 0.21), vy, z0 + H * 0.5)), Vector((0.18, 0.11, H - 1.2)), mat_idx=2)

    # Monumental Ground Lobby Portal (3 stories tall dark granite + gold trim facing North plaza)
    add_box(bm, Vector((0, D * 0.5 + 0.12, z0 + 6.4)), Vector((11.2, 0.65, 12.8)), mat_idx=4)
    add_box(bm, Vector((0, D * 0.5 + 0.35, z0 + 12.5)), Vector((12.4, 1.8, 0.65)), mat_idx=4)
    add_box(bm, Vector((0, D * 0.5 + 0.42, z0 + 12.15)), Vector((12.4, 1.85, 0.12)), mat_idx=5)

    # Iconic Stepped Crown Parapet + mechanical penthouse + twin spires
    add_box(bm, Vector((0, 0, z0 + H + 1.1)), Vector((W + 0.55, D + 0.55, 2.2)), mat_idx=0)
    add_box(bm, Vector((0, 0, z0 + H + 2.35)), Vector((W + 0.85, D + 0.85, 0.55)), mat_idx=0)
    add_box(bm, Vector((0, 0, z0 + H + 0.8)), Vector((W - 1.6, D - 1.6, 0.4)), mat_idx=6)
    add_box(bm, Vector((0, 0, z0 + H + 4.4)), Vector((W * 0.56, D * 0.56, 4.4)), mat_idx=0)
    add_box(bm, Vector((0, 0, z0 + H + 6.8)), Vector((W * 0.58, D * 0.58, 0.45)), mat_idx=2)
    add_box(bm, Vector((0, 0, z0 + H + 12.5)), Vector((0.28, 0.28, 12.0)), mat_idx=2)

    # Illuminated luxury crown sign facing Boulevard Al Massira (+Y: +X is left, -X is right!) and West (-X: +Y is left, -Y is right!)
    sw, sh = 14.5, 3.0
    cz = z0 + H + 1.15
    y_f = D * 0.5 + 0.32
    add_quad_uv(bm, Vector((sw / 2, y_f, cz - sh / 2)), Vector((-sw / 2, y_f, cz - sh / 2)),
                Vector((-sw / 2, y_f, cz + sh / 2)), Vector((sw / 2, y_f, cz + sh / 2)), mat_idx=7)
    x_f = -W * 0.5 - 0.32
    add_quad_uv(bm, Vector((x_f, sw / 2, cz - sh / 2)), Vector((x_f, -sw / 2, cz - sh / 2)),
                Vector((x_f, -sw / 2, cz + sh / 2)), Vector((x_f, sw / 2, cz + sh / 2)), mat_idx=7)

    obj = finalize_bmesh(name, bm, mats, "02_TwinCenter_Complex")
    obj.location = Vector((center_xy[0], center_xy[1], 0.0))
    obj.rotation_euler = Euler((0.0, 0.0, rot_z), "XYZ")
    return obj


def build_twin_center_complex(M: dict[str, bpy.types.Material]):
    build_twin_center_tower(
        "SM_TwinCenter_WestTower",
        center_xy=(20.4, -13.8),
        width_x=26.6,
        depth_y=27.2,
        rot_z=math.radians(-6.1),
        height_m=115.0,
        M=M,
        crown_sign_mat=M["sign_twin_center"],
    )
    build_twin_center_tower(
        "SM_TwinCenter_EastTower",
        center_xy=(66.6, -12.2),
        width_x=28.0,
        depth_y=30.6,
        rot_z=math.radians(-7.8),
        height_m=115.0,
        M=M,
        crown_sign_mat=M["sign_kenzi_tower"],
    )

    bm = bmesh.new()
    mats = [
        M["twin_stone"],        # 0
        M["shop_glass"],        # 1
        M["mullion_dark"],      # 2
        M["int_luxury"],        # 3
        M["marble_dark"],       # 4
        M["gold_trim"],         # 5
        M["roof_concrete"],     # 6
        M["sign_twin_center"],  # 7
        M["sign_maroc_telecom"],# 8
        M["sign_attijariwafa"], # 9
    ]

    podium_polys = [
        [(99.67, -5.45), (104.92, -7.93), (104.92, -14.94), (69.27, -61.84), (54.79, -50.8), (63.63, -37.83), (70.93, -41.69)],
        [(47.05, -88.71), (69.27, -61.84), (54.79, -50.8), (46.49, -43.9), (34.46, -55.05), (23.29, -65.42)],
        [(-38.19, -2.97), (23.29, -65.42), (34.46, -55.05), (23.55, -43.35), (18.31, -47.21), (-26.86, -1.03)],
    ]
    for poly in podium_polys:
        extrude_polygon_prism(bm, poly, 0.16, 16.4, wall_mat=0, roof_mat=6)
        extrude_polygon_prism(bm, poly, 16.4, 17.3, wall_mat=0, roof_mat=6)

    # Grand Glazed Central Shopping Mall Atrium & Canopy bridging the two towers
    atrium_center = Vector((43.4, -8.5, 0.16))
    ang = math.radians(-6.8)
    R = Matrix.Rotation(ang, 3, "Z")

    def a_box(lx, ly, lz, sx, sy, sz, mi):
        add_box(bm, atrium_center + R @ Vector((lx, ly, lz)), Vector((sx, sy, sz)), mat_idx=mi, rot_z=ang)

    # Backlit luxury mall interior behind glass atrium (with clean single-tile UV!)
    p_int = [
        atrium_center + R @ Vector((10.4, 7.6, 0.3)),
        atrium_center + R @ Vector((-10.4, 7.6, 0.3)),
        atrium_center + R @ Vector((-10.4, 7.6, 15.8)),
        atrium_center + R @ Vector((10.4, 7.6, 15.8)),
    ]
    add_quad_uv(bm, *p_int, mat_idx=3)
    # Reflective atrium glass curtain wall facing North (+Y)
    a_box(0.0, 8.6, 8.2, 21.8, 0.20, 15.6, 1)
    # Monumental limestone colonnade pillars framing the mall plaza entrance
    for px in (-10.4, -5.2, 0.0, 5.2, 10.4):
        a_box(px, 9.1, 8.2, 0.95, 0.95, 16.4, 0)
    # Horizontal roof cornice & dark marble cantilevered entrance canopy
    a_box(0.0, 8.8, 16.6, 23.6, 2.2, 1.4, 0)
    a_box(0.0, 10.6, 5.6, 22.8, 4.2, 0.55, 4)
    a_box(0.0, 10.6, 5.30, 22.8, 4.25, 0.10, 5)
    for z_m in (2.8, 5.6, 9.2, 12.8):
        a_box(0.0, 8.8, z_m, 21.6, 0.16, 0.16, 2)

    # Hero illuminated signs facing North (+Y: +X is left, -X is right so text reads cleanly left-to-right!)
    def a_sign(lx, ly, lz, sw, sh, mi):
        p0 = atrium_center + R @ Vector((lx + sw / 2, ly, lz - sh / 2))
        p1 = atrium_center + R @ Vector((lx - sw / 2, ly, lz - sh / 2))
        p2 = atrium_center + R @ Vector((lx - sw / 2, ly, lz + sh / 2))
        p3 = atrium_center + R @ Vector((lx + sw / 2, ly, lz + sh / 2))
        add_quad_uv(bm, p0, p1, p2, p3, mat_idx=mi)

    # Dark sign backing frames + front crisp illuminated faces
    a_box(0.0, 12.52, 6.95, 11.7, 0.42, 2.55, 4)
    a_sign(0.0, 12.75, 6.95, 11.4, 2.35, 7)       # TWIN CENTER main plaza sign
    a_box(-17.0, 9.38, 5.1, 7.9, 0.40, 1.80, 4)
    a_sign(-17.0, 9.60, 5.1, 7.6, 1.65, 9)        # Attijariwafa bank podium wing
    a_box(18.5, 9.98, 5.1, 7.9, 0.40, 1.80, 4)
    a_sign(18.5, 10.20, 5.1, 7.6, 1.65, 8)        # Maroc Telecom East plaza boutique

    # Podium front retail display bays facing plaza under West & East towers
    for bx in (-17.5, 18.5):
        p_b = [
            atrium_center + R @ Vector((bx + 5.1, 8.1, 0.3)),
            atrium_center + R @ Vector((bx - 5.1, 8.1, 0.3)),
            atrium_center + R @ Vector((bx - 5.1, 8.1, 4.9)),
            atrium_center + R @ Vector((bx + 5.1, 8.1, 4.9)),
        ]
        add_quad_uv(bm, *p_b, mat_idx=3)
        a_box(bx, 8.8, 2.6, 10.4, 0.14, 4.8, 1)
        a_box(bx, 9.2, 5.1, 11.2, 1.8, 0.45, 4)

    finalize_bmesh("SM_TwinCenter_Podium", bm, mats, "02_TwinCenter_Complex")


# ============================================================
# 3. Hero Architectural Buildings Along Bd Al Massira (True 3D Relief!)
# ============================================================
def build_hero_commercial_building(
    name: str,
    col_name: str,
    center_xy: tuple[float, float],
    width: float,
    depth: float,
    rot_z: float,
    floors: int,
    M: dict[str, bpy.types.Material],
    *,
    wall_mat_key: str = "stucco_white",
    podium_mat_key: str = "marble_dark",
    sign_mat_key: str | None = None,
    interior_key: str = "fashion",
    facing_sign: int = -1,
    has_balconies: bool = True,
    balcony_style: str = "glass",
    double_height_retail: bool = True,
    roof_billboard_key: str | None = None,
    accent_panel_key: str | None = None,
):
    """Build a crisp, realistic multi-story Casablanca commercial/residential hero building
    with TRUE RECESSED GLOWING BOUTIQUE DISPLAY WINDOWS, recessed upper windows, aluminum mullions,
    projecting glass balconies, cantilevered signage canopies, and rooftop parapet."""
    bm = bmesh.new()
    mats = [
        M[wall_mat_key],     # 0 main facade stucco/stone
        M[podium_mat_key],   # 1 ground retail cladding
        M["shop_glass"],     # 2 ground display glass
        M["window_glass"],   # 3 upper window glass
        M["mullion_dark"],   # 4 dark aluminum frames & railings
        M["mullion_white"],  # 5 light sills/mullions
        M[f"int_{interior_key}"],  # 6 glowing boutique interior
        M["int_office"],     # 7 upper floor interior backing
        M["balcony_glass"],  # 8 balcony glass balustrade
        M["roof_concrete"],  # 9 roof terrace
        M[sign_mat_key] if sign_mat_key else M["marble_dark"],  # 10 shopfront fascia sign
        M[roof_billboard_key] if roof_billboard_key else M["mullion_dark"],  # 11 rooftop billboard
        M[accent_panel_key] if accent_panel_key else M["marble_cream"],  # 12 accent panel
    ]

    z0 = 0.16
    gf_h = 5.6 if double_height_retail else 4.2
    fl_h = 3.25
    upper_floors = max(1, floors - (2 if double_height_retail else 1))
    total_h = gf_h + upper_floors * fl_h
    W, D = width, depth
    fy = facing_sign * (D * 0.5)  # local Y of street-facing facade
    out_n = float(facing_sign)

    # 1A. Upper-floor building mass (starts cleanly ABOVE ground floor, recessed 0.28m from fy)
    add_box(bm, Vector((0, -out_n * 0.14, z0 + gf_h + (total_h - gf_h) * 0.5)), Vector((W - 0.10, D - 0.28, total_h - gf_h)), mat_idx=0)
    # 1B. Ground-floor structural core recessed 1.05m BEHIND the street facade so shopfront display cavities stay 100% OPEN!
    add_box(bm, Vector((0, -out_n * 0.58, z0 + gf_h * 0.5)), Vector((W - 0.10, D - 1.16, gf_h)), mat_idx=1)

    # 2. Ground-floor open recessed glowing boutique display windows + marble/cladding pilasters!
    # Solid fascia header band above the shopfront display windows
    add_box(bm, Vector((0, fy - out_n * 0.40, z0 + gf_h - 0.45)), Vector((W, 0.85, 0.92)), mat_idx=1)
    # Solid granite/cladding shopfront threshold plinth below display windows
    add_box(bm, Vector((0, fy - out_n * 0.40, z0 + 0.20)), Vector((W, 0.85, 0.40)), mat_idx=1)

    n_bays = max(2, min(6, int(round(W / 4.8))))
    bay_w = (W - 1.2) / n_bays
    for bi in range(n_bays):
        bx = -W * 0.5 + 0.6 + (bi + 0.5) * bay_w
        vw = bay_w - 0.56
        vh = gf_h - 1.30
        # Glowing boutique showcase interior recessed 0.62m behind facade (100% UNOBSTRUCTED!)
        y_int = fy - out_n * 0.62
        y_gls = fy - out_n * 0.14
        if facing_sign < 0:
            add_quad_uv(bm, Vector((bx - vw / 2, y_int, z0 + 0.38)), Vector((bx + vw / 2, y_int, z0 + 0.38)),
                        Vector((bx + vw / 2, y_int, z0 + 0.38 + vh)), Vector((bx - vw / 2, y_int, z0 + 0.38 + vh)), mat_idx=6)
            add_quad_uv(bm, Vector((bx - vw / 2, y_gls, z0 + 0.38)), Vector((bx + vw / 2, y_gls, z0 + 0.38)),
                        Vector((bx + vw / 2, y_gls, z0 + 0.38 + vh)), Vector((bx - vw / 2, y_gls, z0 + 0.38 + vh)), mat_idx=2)
        else:
            add_quad_uv(bm, Vector((bx + vw / 2, y_int, z0 + 0.38)), Vector((bx - vw / 2, y_int, z0 + 0.38)),
                        Vector((bx - vw / 2, y_int, z0 + 0.38 + vh)), Vector((bx + vw / 2, y_int, z0 + 0.38 + vh)), mat_idx=6)
            add_quad_uv(bm, Vector((bx + vw / 2, y_gls, z0 + 0.38)), Vector((bx - vw / 2, y_gls, z0 + 0.38)),
                        Vector((bx - vw / 2, y_gls, z0 + 0.38 + vh)), Vector((bx + vw / 2, y_gls, z0 + 0.38 + vh)), mat_idx=2)

        # Crisp dark aluminum shopfront frame bars & center vertical mullion
        add_box(bm, Vector((bx, fy - out_n * 0.12, z0 + 0.38)), Vector((vw + 0.12, 0.14, 0.12)), mat_idx=4)
        add_box(bm, Vector((bx, fy - out_n * 0.12, z0 + 0.38 + vh)), Vector((vw + 0.12, 0.14, 0.12)), mat_idx=4)
        add_box(bm, Vector((bx, fy - out_n * 0.12, z0 + 0.38 + vh * 0.5)), Vector((0.06, 0.12, vh)), mat_idx=4)

    # Structural cladding pilasters framing each recessed display window bay (full depth into reveal!)
    for bi in range(n_bays + 1):
        px = -W * 0.5 + 0.6 + bi * bay_w
        add_box(bm, Vector((px, fy - out_n * 0.25, z0 + gf_h * 0.5)), Vector((0.52, 0.72, gf_h)), mat_idx=1)

    # Cantilevered architectural fascia & backlit brand sign box!
    add_box(bm, Vector((0, fy + out_n * 0.55, z0 + gf_h - 0.12)), Vector((W + 0.3, 1.35, 0.32)), mat_idx=4)
    if sign_mat_key:
        sw = min(W * 0.78, 9.8)
        sh = 1.65
        sz_c = z0 + gf_h + 0.72
        add_box(bm, Vector((0, fy + out_n * 0.22, sz_c)), Vector((sw + 0.22, 0.44, sh + 0.18)), mat_idx=4)
        y_s = fy + out_n * 0.46
        if facing_sign < 0:
            add_quad_uv(bm, Vector((-sw / 2, y_s, sz_c - sh / 2)), Vector((sw / 2, y_s, sz_c - sh / 2)),
                        Vector((sw / 2, y_s, sz_c + sh / 2)), Vector((-sw / 2, y_s, sz_c + sh / 2)), mat_idx=10)
        else:
            add_quad_uv(bm, Vector((sw / 2, y_s, sz_c - sh / 2)), Vector((-sw / 2, y_s, sz_c - sh / 2)),
                        Vector((-sw / 2, y_s, sz_c + sh / 2)), Vector((sw / 2, y_s, sz_c + sh / 2)), mat_idx=10)

    # Optional architectural vertical accent panel (e.g., Planet Sport's vibrant orange side poster!)
    if accent_panel_key:
        add_box(bm, Vector((W * 0.5 - 1.35, fy + out_n * 0.18, z0 + gf_h + upper_floors * fl_h * 0.45)),
                Vector((2.2, 0.32, upper_floors * fl_h * 0.78)), mat_idx=12)

    # 3. Upper Floors: Real recessed windows, horizontal ledges & projecting balconies!
    n_win = max(3, min(7, int(round(W / 3.4))))
    win_step = (W - 1.6) / n_win
    for fl in range(upper_floors):
        zf = z0 + gf_h + fl * fl_h
        # Architectural floor cornice / stringcourse ledge
        add_box(bm, Vector((0, fy + out_n * 0.14, zf)), Vector((W + 0.16, 0.32, 0.24)), mat_idx=0)
        for wi in range(n_win):
            wx = -W * 0.5 + 0.8 + (wi + 0.5) * win_step
            ww = win_step * 0.66
            wh = fl_h * 0.58
            wz = zf + fl_h * 0.52
            # Recessed window opening (interior card + reflective glass + 4-sided aluminum frame)
            y_wi = fy - out_n * 0.22
            y_wg = fy - out_n * 0.06
            u0 = (wi % 4) * 0.25
            v0 = (fl % 4) * 0.25
            uvs = [(u0, v0), (u0 + 0.25, v0), (u0 + 0.25, v0 + 0.25), (u0, v0 + 0.25)]
            if facing_sign < 0:
                add_quad_uv(bm, Vector((wx - ww / 2, y_wi, wz - wh / 2)), Vector((wx + ww / 2, y_wi, wz - wh / 2)),
                            Vector((wx + ww / 2, y_wi, wz + wh / 2)), Vector((wx - ww / 2, y_wi, wz + wh / 2)), mat_idx=7, uvs=uvs)
                add_quad_uv(bm, Vector((wx - ww / 2, y_wg, wz - wh / 2)), Vector((wx + ww / 2, y_wg, wz - wh / 2)),
                            Vector((wx + ww / 2, y_wg, wz + wh / 2)), Vector((wx - ww / 2, y_wg, wz + wh / 2)), mat_idx=3)
            else:
                add_quad_uv(bm, Vector((wx + ww / 2, y_wi, wz - wh / 2)), Vector((wx - ww / 2, y_wi, wz - wh / 2)),
                            Vector((wx - ww / 2, y_wi, wz + wh / 2)), Vector((wx + ww / 2, y_wi, wz + wh / 2)), mat_idx=7, uvs=uvs)
                add_quad_uv(bm, Vector((wx + ww / 2, y_wg, wz - wh / 2)), Vector((wx - ww / 2, y_wg, wz - wh / 2)),
                            Vector((wx - ww / 2, y_wg, wz + wh / 2)), Vector((wx + ww / 2, y_wg, wz + wh / 2)), mat_idx=3)
            # Frame bars + center mullion + crisp white sill
            add_box(bm, Vector((wx, fy + out_n * 0.02, wz - wh / 2 - 0.05)), Vector((ww + 0.18, 0.26, 0.10)), mat_idx=5)
            add_box(bm, Vector((wx, fy - out_n * 0.02, wz + wh / 2 + 0.04)), Vector((ww + 0.12, 0.18, 0.08)), mat_idx=4)
            add_box(bm, Vector((wx - ww / 2, fy - out_n * 0.02, wz)), Vector((0.09, 0.18, wh)), mat_idx=4)
            add_box(bm, Vector((wx + ww / 2, fy - out_n * 0.02, wz)), Vector((0.09, 0.18, wh)), mat_idx=4)
            add_box(bm, Vector((wx, fy - out_n * 0.03, wz)), Vector((0.06, 0.14, wh)), mat_idx=4)

            # Projecting Casablanca balconies on alternating bays/floors
            if has_balconies and fl >= 1 and (wi % 2 == 0 or balcony_style == "continuous"):
                bal_d = 0.95
                bal_w = ww + 0.45
                by_c = fy + out_n * (bal_d * 0.5)
                # Balcony concrete floor slab
                add_box(bm, Vector((wx, by_c, zf + 0.12)), Vector((bal_w, bal_d, 0.20)), mat_idx=0)
                # Glass or dark-metal railing + top handrail
                rail_y = fy + out_n * (bal_d - 0.05)
                add_box(bm, Vector((wx, rail_y, zf + 0.65)), Vector((bal_w - 0.08, 0.05, 0.85)), mat_idx=8)
                add_box(bm, Vector((wx, rail_y, zf + 1.08)), Vector((bal_w + 0.04, 0.08, 0.07)), mat_idx=4)
                for rx in (-bal_w * 0.5 + 0.04, bal_w * 0.5 - 0.04):
                    add_box(bm, Vector((wx + rx, by_c, zf + 1.08)), Vector((0.07, bal_d, 0.07)), mat_idx=4)
                    add_box(bm, Vector((wx + rx, rail_y, zf + 0.64)), Vector((0.06, 0.06, 0.90)), mat_idx=4)

    # Also add realistic window bands on the 2 side walls so oblique/orbit views look 100% solid & detailed!
    n_side_w = max(2, min(4, int(round(D / 4.2))))
    sw_step = (D - 2.0) / n_side_w
    for sx_s in (-1, 1):
        xf = sx_s * (W * 0.5)
        for fl in range(upper_floors):
            zf = z0 + gf_h + fl * fl_h + fl_h * 0.52
            for si in range(n_side_w):
                wy = -D * 0.5 + 1.0 + (si + 0.5) * sw_step
                add_box(bm, Vector((xf - sx_s * 0.04, wy, zf)), Vector((0.12, sw_step * 0.55, fl_h * 0.52)), mat_idx=3)
                add_box(bm, Vector((xf + sx_s * 0.04, wy, zf - fl_h * 0.28)), Vector((0.18, sw_step * 0.60, 0.09)), mat_idx=5)

    # 4. Crisp Roof Parapet + Flat Concrete Terrace + Rooftop Stair/HVAC Penthouse
    rz = z0 + total_h
    add_box(bm, Vector((0, 0, rz - 0.05)), Vector((W - 0.6, D - 0.6, 0.20)), mat_idx=9)
    # 4 parapet rim walls
    add_box(bm, Vector((0, D * 0.5 - 0.22, rz + 0.55)), Vector((W + 0.14, 0.44, 1.1)), mat_idx=0)
    add_box(bm, Vector((0, -D * 0.5 + 0.22, rz + 0.55)), Vector((W + 0.14, 0.44, 1.1)), mat_idx=0)
    add_box(bm, Vector((W * 0.5 - 0.22, 0, rz + 0.55)), Vector((0.44, D - 0.4, 1.1)), mat_idx=0)
    add_box(bm, Vector((-W * 0.5 + 0.22, 0, rz + 0.55)), Vector((0.44, D - 0.4, 1.1)), mat_idx=0)
    # Rooftop elevator/staircase penthouse + AC units
    add_box(bm, Vector((-W * 0.15, -out_n * D * 0.15, rz + 1.45)), Vector((W * 0.28, D * 0.26, 2.7)), mat_idx=0)
    add_box(bm, Vector((W * 0.22, -out_n * D * 0.1, rz + 0.65)), Vector((1.8, 1.2, 1.1)), mat_idx=5)

    # Optional iconic Casablanca rooftop billboard (e.g., Sidi Ali billboard next to Twin Center!)
    if roof_billboard_key:
        bw, bh = min(W * 0.85, 11.2), 3.6
        bz = rz + 1.2 + bh * 0.5
        add_box(bm, Vector((0, fy - out_n * 0.45, bz)), Vector((bw + 0.35, 0.42, bh + 0.30)), mat_idx=4)
        # Steel support legs
        for lx in (-bw * 0.35, 0.0, bw * 0.35):
            add_box(bm, Vector((lx, fy - out_n * 0.55, rz + 0.9)), Vector((0.20, 0.20, 1.8)), mat_idx=4)
        yb = fy - out_n * 0.22
        if facing_sign < 0:
            add_quad_uv(bm, Vector((-bw / 2, yb, bz - bh / 2)), Vector((bw / 2, yb, bz - bh / 2)),
                        Vector((bw / 2, yb, bz + bh / 2)), Vector((-bw / 2, yb, bz + bh / 2)), mat_idx=11)
        else:
            add_quad_uv(bm, Vector((bw / 2, yb, bz - bh / 2)), Vector((-bw / 2, yb, bz - bh / 2)),
                        Vector((-bw / 2, yb, bz + bh / 2)), Vector((bw / 2, yb, bz + bh / 2)), mat_idx=11)

    obj = finalize_bmesh(name, bm, mats, col_name)
    obj.location = Vector((center_xy[0], center_xy[1], 0.0))
    obj.rotation_euler = Euler((0.0, 0.0, rot_z), "XYZ")
    return obj


def build_hero_corridor_buildings(M: dict[str, bpy.types.Material]):
    ang_m = math.radians(7.6)  # Boulevard Al Massira Al Khadra orientation

    # --- NORTH SIDE HERO BUILDINGS (facing South toward Bd Al Massira, facing_sign = -1) ---
    # 1. ZARA Flagship Corner (X = -108, Y = +38)
    build_hero_commercial_building(
        "SM_Bld_Zara_Flagship", "03_Hero_Buildings_North",
        center_xy=(-107.0, 41.5), width=23.0, depth=18.5, rot_z=ang_m, floors=6, M=M,
        wall_mat_key="stucco_white", podium_mat_key="marble_cream",
        sign_mat_key="sign_zara", interior_key="luxury", facing_sign=-1, has_balconies=True,
    )
    # 2. ALDO Corner Boutique (exact OSM 1340586755 right at Rue El Messaoudi corner!)
    build_hero_commercial_building(
        "SM_Bld_Aldo_Corner", "03_Hero_Buildings_North",
        center_xy=(-74.5, 44.5), width=14.8, depth=15.0, rot_z=ang_m, floors=6, M=M,
        wall_mat_key="stucco_white", podium_mat_key="aldo_black",
        sign_mat_key="sign_aldo", interior_key="fashion", facing_sign=-1, has_balconies=True,
    )
    # 3. PLANET SPORT Flagship (exact OSM 1340586754 — iconic crisp white architectural box + orange accent!)
    build_hero_commercial_building(
        "SM_Bld_PlanetSport", "03_Hero_Buildings_North",
        center_xy=(-59.0, 44.2), width=15.6, depth=14.2, rot_z=ang_m, floors=5, M=M,
        wall_mat_key="planet_white", podium_mat_key="planet_white",
        sign_mat_key="sign_planet_sport", interior_key="sport", facing_sign=-1,
        has_balconies=False, double_height_retail=True, accent_panel_key="planet_orange",
    )
    # 4. Boutique Infill between Planet Sport & LC Waikiki (OSM 1340586756)
    build_hero_commercial_building(
        "SM_Bld_Massira_Boutique", "03_Hero_Buildings_North",
        center_xy=(-47.2, 45.8), width=8.2, depth=13.0, rot_z=ang_m, floors=3, M=M,
        wall_mat_key="stucco_cream", podium_mat_key="marble_cream",
        sign_mat_key=None, interior_key="fashion", facing_sign=-1, has_balconies=False,
    )
    # 5. LC WAIKIKI Flagship (exact OSM 1340586757 — vivid blue & white LC Waikiki retail + 6 floors!)
    build_hero_commercial_building(
        "SM_Bld_LCWaikiki", "03_Hero_Buildings_North",
        center_xy=(-34.5, 46.8), width=16.5, depth=15.2, rot_z=ang_m, floors=6, M=M,
        wall_mat_key="stucco_white", podium_mat_key="lcw_blue",
        sign_mat_key="sign_lc_waikiki", interior_key="fashion", facing_sign=-1, has_balconies=True,
    )
    # 6. Les Belles Résidences (exact OSM 1340586758 right across from Twin Center West!)
    build_hero_commercial_building(
        "SM_Bld_BellesResidences", "03_Hero_Buildings_North",
        center_xy=(-17.5, 49.0), width=17.0, depth=15.5, rot_z=ang_m, floors=6, M=M,
        wall_mat_key="stucco_cream", podium_mat_key="marble_dark",
        sign_mat_key="sign_attijariwafa", interior_key="bank", facing_sign=-1, has_balconies=True,
    )

    # 7. Iconic WINXO Canopy Station (exact OSM 1312281231 at X=+14, Y=+53!)
    bm = bmesh.new()
    wmats = [M["sign_winxo"], M["mullion_white"], M["mullion_dark"], M["led_warm"], M["planet_orange"]]
    add_box(bm, Vector((0, 0, 5.4)), Vector((12.5, 16.5, 1.15)), mat_idx=1)
    add_box(bm, Vector((0, 0, 5.85)), Vector((12.8, 16.8, 0.25)), mat_idx=4)
    # Winxo sign on South-West canopy edge
    add_quad_uv(bm, Vector((-4.5, -8.32, 4.95)), Vector((4.5, -8.32, 4.95)),
                Vector((4.5, -8.32, 5.90)), Vector((-4.5, -8.32, 5.90)), mat_idx=0)
    # 4 sleek steel canopy columns + pump islands
    for sx in (-3.6, 3.6):
        for sy in (-4.8, 4.8):
            add_box(bm, Vector((sx, sy, 2.5)), Vector((0.55, 0.55, 5.0)), mat_idx=1)
            add_box(bm, Vector((sx, sy, 0.85)), Vector((1.1, 2.4, 1.4)), mat_idx=2)
    obj = finalize_bmesh("SM_Winxo_Station", bm, wmats, "03_Hero_Buildings_North")
    obj.location = Vector((14.2, 53.0, 0.16))
    obj.rotation_euler = Euler((0.0, 0.0, math.radians(-18.0)), "XYZ")

    # --- SOUTH SIDE HERO BUILDINGS (facing North toward Bd Al Massira, facing_sign = +1) ---
    # 8. VENEZIA ICE Corner Café & Residential Building (right at X = -64, Y = -9)
    build_hero_commercial_building(
        "SM_Bld_VeneziaIce", "04_Hero_Buildings_South",
        center_xy=(-64.0, -10.5), width=17.0, depth=16.0, rot_z=ang_m, floors=6, M=M,
        wall_mat_key="stucco_cream", podium_mat_key="marble_cream",
        sign_mat_key="sign_venezia_ice", interior_key="cafe", facing_sign=+1, has_balconies=True,
    )
    # 9. SIDI ALI Billboard & INTIMISSIMI Boutique Building (right beside Twin Center!)
    build_hero_commercial_building(
        "SM_Bld_SidiAli_Intimissimi", "04_Hero_Buildings_South",
        center_xy=(-46.2, -8.2), width=17.5, depth=16.0, rot_z=ang_m, floors=7, M=M,
        wall_mat_key="stucco_sand", podium_mat_key="marble_cream",
        sign_mat_key="sign_intimissimi", interior_key="luxury", facing_sign=+1,
        has_balconies=True, balcony_style="continuous", roof_billboard_key="sign_sidi_ali",
    )
    # 10. CASABLANCA CENTER Wing (bridging smoothly toward Twin Center West Podium!)
    build_hero_commercial_building(
        "SM_Bld_CasablancaCenter", "04_Hero_Buildings_South",
        center_xy=(-29.2, -6.2), width=15.0, depth=15.0, rot_z=ang_m, floors=6, M=M,
        wall_mat_key="stucco_white", podium_mat_key="marble_cream",
        sign_mat_key="sign_casablanca_center", interior_key="luxury", facing_sign=+1, has_balconies=False,
    )
    # 11. MAC Cosmetics / Sun Planet South-West Hero Block (West of Rue Assad Ibn Zorara)
    build_hero_commercial_building(
        "SM_Bld_MassiraSouth_MAC", "04_Hero_Buildings_South",
        center_xy=(-116.0, -14.5), width=26.0, depth=17.0, rot_z=ang_m, floors=6, M=M,
        wall_mat_key="stucco_white", podium_mat_key="marble_dark",
        sign_mat_key=None, interior_key="luxury", facing_sign=+1, has_balconies=True,
    )


# ============================================================
# 4. Real OpenStreetMap Surrounding City Skyline (Zero Horizon Void!)
# ============================================================
def build_osm_context_city(M: dict[str, bpy.types.Material]):
    osm = json.loads(OSM_PATH.read_text())
    nodes = {e["id"]: (e["lat"], e["lon"]) for e in osm["elements"] if e["type"] == "node"}

    hero_ids = {
        75698627, 97667268, 416499076, 416499077, 416499078,
        1312281231, 1319956074, 1340586754, 1340586755, 1340586756, 1340586757, 1340586758,
    }
    bm = bmesh.new()
    mats = [M["context_facade"], M["stucco_white"], M["stucco_cream"], M["roof_concrete"]]

    count = 0
    for e in osm["elements"]:
        if e["type"] != "way":
            continue
        tags = e.get("tags", {})
        if "building" not in tags and "building:part" not in tags:
            continue
        if e["id"] in hero_ids:
            continue
        pts = [latlon_to_xy(*nodes[nid]) for nid in e.get("nodes", []) if nid in nodes]
        if len(pts) < 3:
            continue
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        if abs(cx) > 260 or abs(cy) > 220:
            continue
        if -125 <= cx <= -20 and -26 <= cy <= 6:
            continue

        try:
            lvls = int(float(tags.get("building:levels", 5)))
        except Exception:
            lvls = 5
        h_m = float(tags.get("height", lvls * 3.35 + 1.2))
        h_m = max(6.5, min(68.0, h_m))
        cap_idx = 1 if (e["id"] % 2 == 0) else 2

        extrude_polygon_prism(bm, pts, 0.16, 0.16 + h_m, wall_mat=0, roof_mat=3)
        extrude_polygon_prism(bm, pts, 0.16 + h_m, 0.16 + h_m + 0.90, wall_mat=cap_idx, roof_mat=3)
        count += 1

    finalize_bmesh("SM_Context_Casablanca_OSM", bm, mats, "05_Context_City_Skyline")
    print(f"Built {count} real OSM Casablanca context buildings.")


# ============================================================
# 5. Hero Botanical Casablanca Palms & Sculpted Chajarati Tree Pits
# ============================================================
def create_palm_species_meshes(M: dict[str, bpy.types.Material]):
    """Build two lush high-detail reusable botanical Casablanca palm prototypes:
    - Washingtonia robusta (slender tall Mexican Fan Palm iconic along Bd Al Massira)
    - Phoenix canariensis (stouter Canary Island Date Palm around Twin Center Plaza)
    """
    protos = {}
    for species, height, r_base, r_top, n_fronds, frond_len, frond_w, lean in [
        ("Washingtonia_robusta", 11.4, 0.25, 0.145, 48, 2.55, 1.08, 0.30),
        ("Phoenix_canariensis", 9.6, 0.34, 0.23, 52, 3.25, 1.12, 0.16),
    ]:
        bm = bmesh.new()
        mats = [M["palm_bark"], M["palm_collar"], M["palm_frond"]]
        uv_layer = bm.loops.layers.uv.verify()

        n_rad = 14
        n_seg = 18
        rings = []
        trunk_h = height - 1.15
        for iz in range(n_seg + 1):
            t = iz / float(n_seg)
            z = t * trunk_h
            cx = lean * math.sin(t * math.pi * 0.85)
            cy = lean * 0.45 * math.sin(t * math.pi * 1.2)
            flare = 1.0 + 0.24 * max(0.0, 1.0 - t / 0.14) ** 2
            ring_bump = 1.0 + 0.03 * math.sin(iz * 2.6)
            r = (r_base * (1.0 - t) + r_top * t) * flare * ring_bump
            ring = []
            for ir in range(n_rad):
                a = ir / float(n_rad) * math.tau
                v = bm.verts.new(Vector((cx + r * math.cos(a), cy + r * math.sin(a), z)))
                ring.append(v)
            rings.append(ring)

        for iz in range(n_seg):
            v0 = iz * 0.55
            v1 = (iz + 1) * 0.55
            for ir in range(n_rad):
                ir2 = (ir + 1) % n_rad
                f = bm.faces.new([rings[iz][ir], rings[iz][ir2], rings[iz + 1][ir2], rings[iz + 1][ir]])
                f.material_index = 0
                f.smooth = True
                u0, u1 = ir / float(n_rad), (ir + 1) / float(n_rad)
                for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                    lp[uv_layer].uv = uv

        crown_origin = Vector((lean * math.sin(math.pi * 0.85), lean * 0.45 * math.sin(math.pi * 1.2), trunk_h))

        # Dry fibrous petiole collar beneath crown
        c_rings = []
        for iz in range(5):
            t = iz / 4.0
            z = crown_origin.z - 1.05 + t * 1.25
            r = r_top * (1.05 + 0.65 * math.sin(t * math.pi))
            c_rings.append([
                bm.verts.new(Vector((crown_origin.x + r * math.cos(a), crown_origin.y + r * math.sin(a), z)))
                for a in [k / 12.0 * math.tau for k in range(12)]
            ])
        for iz in range(4):
            for ir in range(12):
                ir2 = (ir + 1) % 12
                f = bm.faces.new([c_rings[iz][ir], c_rings[iz][ir2], c_rings[iz + 1][ir2], c_rings[iz + 1][ir]])
                f.material_index = 1
                f.smooth = True

        # 48-52 Lush, full, arched 3D botanical palm fronds
        rng = random.Random(hash(species) & 0xFFFF)
        for fi in range(n_fronds):
            tier = fi / float(n_fronds)
            az = fi * 2.39996 + rng.uniform(-0.12, 0.12)
            elev = math.radians(-18.0 + 84.0 * tier + rng.uniform(-5.0, 5.0))
            droop = 0.56 + 0.44 * (1.0 - tier)
            fl = frond_len * (0.82 + 0.26 * math.sin(tier * math.pi * 0.85 + 0.25)) * rng.uniform(0.92, 1.08)
            fw = frond_w * rng.uniform(0.90, 1.12)
            roll = rng.uniform(-0.20, 0.20)

            ca, sa = math.cos(az), math.sin(az)
            dir_xy = Vector((ca, sa, 0.0))
            side_v = Vector((-sa, ca, 0.0))

            segs = 6
            rows = []
            for s in range(segs + 1):
                u = s / float(segs)
                dist = u * fl
                z_arch = math.sin(elev) * dist - droop * (u ** 2.1) * (fl * 0.58)
                rad_d = math.cos(elev) * dist * (1.0 - 0.12 * (u ** 2))
                center_p = crown_origin + Vector((0, 0, 0.10 + 0.42 * tier)) + dir_xy * rad_d + Vector((0, 0, z_arch))
                half_w = fw * 0.5 * (0.48 + 0.52 * math.sin(min(1.0, u * 1.15) * math.pi * 0.85))
                v_fold = 0.12 * half_w
                tilt_v = side_v * math.cos(roll) + Vector((0, 0, math.sin(roll)))
                vl = bm.verts.new(center_p - tilt_v * half_w - Vector((0, 0, v_fold)))
                vm = bm.verts.new(center_p + Vector((0, 0, v_fold * 0.4)))
                vr = bm.verts.new(center_p + tilt_v * half_w - Vector((0, 0, v_fold)))
                rows.append((vl, vm, vr, u))

            for s in range(segs):
                l0, m0, r0, u0 = rows[s]
                l1, m1, r1, u1 = rows[s + 1]
                for quad, uvs in [
                    ([l0, m0, m1, l1], [(0.0, u0), (0.5, u0), (0.5, u1), (0.0, u1)]),
                    ([m0, r0, r1, m1], [(0.5, u0), (1.0, u0), (1.0, u1), (0.5, u1)]),
                ]:
                    f = bm.faces.new(quad)
                    f.material_index = 2
                    f.smooth = True
                    for lp, uv in zip(f.loops, uvs):
                        lp[uv_layer].uv = uv

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"Mesh_{species}")
        bm.to_mesh(mesh)
        bm.free()
        for mat in mats:
            mesh.materials.append(mat)
        protos[species] = mesh
    return protos


def create_tree_pit_mesh(M: dict[str, bpy.types.Material]) -> bpy.types.Mesh:
    """Sculpted 1.85x1.85m Casablanca Chajarati tree pit with beveled granite coping,
    dark cast-iron slotted protective grate, circular trunk collar & recessed soil bed."""
    bm = bmesh.new()
    mats = [M["curb_granite"], M["cast_iron"], M["soil_dark"]]
    S = 1.85
    bar = 0.16
    add_box(bm, Vector((0, -S * 0.5 + bar * 0.5, 0.03)), Vector((S, bar, 0.08)), mat_idx=0)
    add_box(bm, Vector((0, S * 0.5 - bar * 0.5, 0.03)), Vector((S, bar, 0.08)), mat_idx=0)
    add_box(bm, Vector((-S * 0.5 + bar * 0.5, 0, 0.03)), Vector((bar, S - 2 * bar, 0.08)), mat_idx=0)
    add_box(bm, Vector((S * 0.5 - bar * 0.5, 0, 0.03)), Vector((bar, S - 2 * bar, 0.08)), mat_idx=0)
    inner = S - 2 * bar
    add_box(bm, Vector((0, 0, 0.005)), Vector((inner, inner, 0.03)), mat_idx=2)
    for i in range(-5, 6):
        pos = i * (inner / 11.5)
        if abs(pos) < 0.34:
            seg_len = (inner * 0.5) - 0.34
            add_box(bm, Vector((pos, -0.34 - seg_len * 0.5, 0.032)), Vector((0.045, seg_len, 0.022)), mat_idx=1)
            add_box(bm, Vector((pos, 0.34 + seg_len * 0.5, 0.032)), Vector((0.045, seg_len, 0.022)), mat_idx=1)
        else:
            add_box(bm, Vector((pos, 0, 0.032)), Vector((0.045, inner - 0.04, 0.022)), mat_idx=1)
    for cy in (-0.34, 0.34):
        add_box(bm, Vector((0, cy, 0.034)), Vector((inner - 0.04, 0.055, 0.024)), mat_idx=1)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Mesh_Chajarati_TreePit")
    bm.to_mesh(mesh)
    bm.free()
    for mat in mats:
        mesh.materials.append(mat)
    return mesh


NORTH_PALM_XS = (-118, -104, -92, -68, -56, -44, -32, -18, -4, 10, 26)
SOUTH_PALM_XS = (-112, -98, -68, -54, -40, -26, -12, 4, 18, 34, 52, 68, 84)


def build_chajarati_trees_and_export(M: dict[str, bpy.types.Material]):
    protos = create_palm_species_meshes(M)
    pit_mesh = create_tree_pit_mesh(M)

    rng = random.Random(2026)
    records = []
    idx = 0

    def place_palm(x: float, y: float, species: str, zone_label: str, yaw_deg: float, rot_pit: float):
        nonlocal idx
        idx += 1
        tid = f"CAS-TWIN-{idx:03d}"
        scale_h = rng.uniform(0.90, 1.16)
        scale_r = rng.uniform(0.94, 1.08)

        t_obj = bpy.data.objects.new(f"SM_Chajarati_Tree_{idx:03d}", protos[species])
        t_obj.location = Vector((x, y, 0.16))
        t_obj.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ")
        t_obj.scale = Vector((scale_r, scale_r, scale_h))
        t_obj["chajarati_id"] = tid
        t_obj["species"] = species.replace("_", " ")
        link_obj(t_obj, "06_Chajarati_Trees_Pits")

        p_obj = bpy.data.objects.new(f"SM_Chajarati_Pit_{idx:03d}", pit_mesh)
        p_obj.location = Vector((x, y, 0.16))
        p_obj.rotation_euler = Euler((0.0, 0.0, rot_pit), "XYZ")
        p_obj["chajarati_id"] = tid
        link_obj(p_obj, "06_Chajarati_Trees_Pits")

        lat, lon = xy_to_latlon(x, y)
        base_h = 11.4 if "Washingtonia" in species else 9.6
        status = "sain" if idx % 6 not in (4, 5) else ("arroser" if idx % 6 == 4 else "elaguer")
        records.append({
            "id": tid,
            "mesh_name": t_obj.name,
            "pit_mesh_name": p_obj.name,
            "species": species.replace("_", " "),
            "common_name": "Palmier éventail (Washingtonia)" if "Washingtonia" in species else "Palmier des Canaries (Phoenix)",
            "x_enu_m": round(x, 2),
            "y_enu_m": round(y, 2),
            "z_enu_m": 0.16,
            "lat": round(lat, 7),
            "lon": round(lon, 7),
            "height_m": round(base_h * scale_h, 1),
            "trunk_cm": 38 if "Washingtonia" in species else 48,
            "pit_size_m": 1.85,
            "pit_type": "Bordure granit + grille fonte ajourée",
            "status": status,
            "zone": zone_label,
        })

    for x in NORTH_PALM_XS:
        ym, d = massira_y_and_dir(float(x))
        n = Vector((-d.y, d.x, 0.0))
        ang = math.atan2(d.y, d.x)
        place_palm(x + n.x * 11.7, ym + n.y * 11.7, "Washingtonia_robusta", "Bd Al Massira — Trottoir Nord", rng.uniform(0, 360), ang)

    for x in SOUTH_PALM_XS:
        ym, d = massira_y_and_dir(float(x))
        n = Vector((-d.y, d.x, 0.0))
        ang = math.atan2(d.y, d.x)
        off = 11.7 if x < -10 else 12.6
        sp = "Phoenix_canariensis" if x in (4, 34, 68) else "Washingtonia_robusta"
        place_palm(x - n.x * off, ym - n.y * off, sp, "Esplanade Twin Center & Trottoir Sud", rng.uniform(0, 360), ang)

    (OUT_DIR / "chajarati_trees_ue5.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
    with (OUT_DIR / "chajarati_trees_ue5.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    print(f"Placed {len(records)} botanical Casablanca palms + 3D Chajarati tree pits.")


# ============================================================
# 6. Street Furniture, Moroccan Flag, Café Terrace & Sleek Lofted Cars/Taxis
# ============================================================
def add_cyl(bm: bmesh.types.BMesh, center: Vector, r1: float, r2: float, h: float, mat_idx: int, segs: int = 12, rot_mat: Matrix | None = None):
    mat = Matrix.Translation(center)
    if rot_mat is not None:
        mat = mat @ rot_mat.to_4x4()
    res = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=h, matrix=mat)
    vset = set(res["verts"])
    for f in bm.faces:
        if all(v in vset for v in f.verts):
            f.material_index = mat_idx
            f.smooth = True


def build_street_furniture_and_vehicles(M: dict[str, bpy.types.Material]):
    bm_f = bmesh.new()
    fmats = [M["steel_pole"], M["cast_iron"], M["led_warm"], M["traffic_red"], M["traffic_green"], M["flag_ma"], M["umbrella_cream"], M["umbrella_bordeaux"]]

    def add_streetlight(x: float, y: float, aim_ang: float):
        R = Matrix.Rotation(aim_ang, 3, "Z")
        base = Vector((x, y, 0.16))
        # Tapered cylindrical Casablanca municipal lamp mast!
        add_cyl(bm_f, base + Vector((0, 0, 0.45)), 0.14, 0.11, 0.90, mat_idx=1, segs=14)
        add_cyl(bm_f, base + Vector((0, 0, 4.15)), 0.095, 0.06, 7.4, mat_idx=0, segs=14)
        # Sleek angled outreach arm + modern slim LED cobra-head luminaire
        arm_rot = R @ Matrix.Rotation(math.radians(82.0), 3, "Y")
        add_cyl(bm_f, base + R @ Vector((1.02, 0, 7.72)), 0.048, 0.036, 2.15, mat_idx=0, segs=10, rot_mat=arm_rot)
        add_box(bm_f, base + R @ Vector((2.05, 0, 7.86)), Vector((0.68, 0.28, 0.10)), mat_idx=1, rot_z=aim_ang)
        add_box(bm_f, base + R @ Vector((2.05, 0, 7.79)), Vector((0.54, 0.20, 0.03)), mat_idx=2, rot_z=aim_ang)

    for x in (-108, -86, -62, -38, -14, 12, 36, 62):
        ym, d = massira_y_and_dir(float(x))
        n = Vector((-d.y, d.x, 0.0))
        ang_n = math.atan2(-n.y, -n.x)
        ang_s = math.atan2(n.y, n.x)
        if not (-86 <= x <= -73):
            add_streetlight(x + n.x * 9.85, ym + n.y * 9.85, ang_n)
            add_streetlight(x - n.x * 9.85, ym - n.y * 9.85, ang_s)

    # Smooth cylindrical dark cast-iron bollards (kept cleanly away from every tree pit!)
    for x in range(-70, 82, 5):
        ym, d = massira_y_and_dir(float(x))
        n = Vector((-d.y, d.x, 0.0))
        if all(abs(x - px) > 2.2 for px in SOUTH_PALM_XS):
            add_cyl(bm_f, Vector((x - n.x * 9.65, ym - n.y * 9.65, 0.56)), 0.055, 0.052, 0.80, mat_idx=1, segs=12)
        if x < 38 and all(abs(x - px) > 2.2 for px in NORTH_PALM_XS):
            add_cyl(bm_f, Vector((x + n.x * 9.65, ym + n.y * 9.65, 0.56)), 0.055, 0.052, 0.80, mat_idx=1, segs=12)

    # Cylindrical traffic lights at intersections
    for tx, side in ((-72.0, +1), (-77.2, -1), (45.0, -1)):
        ym, d = massira_y_and_dir(tx)
        n = Vector((-d.y, d.x, 0.0)) * side
        ang = math.atan2(d.y, d.x)
        base = Vector((tx + n.x * 9.75, ym + n.y * 9.75, 0.16))
        add_cyl(bm_f, base + Vector((0, 0, 2.2)), 0.075, 0.065, 4.4, mat_idx=1, segs=12)
        add_box(bm_f, base + Vector((0, 0, 3.6)), Vector((0.30, 0.32, 0.92)), mat_idx=1, rot_z=ang)
        add_box(bm_f, base + Vector((0, 0, 3.85)) - d * 0.16, Vector((0.04, 0.16, 0.16)), mat_idx=3 if side > 0 else 4, rot_z=ang)
        add_box(bm_f, base + Vector((0, 0, 3.35)) + d * 0.16, Vector((0.04, 0.16, 0.16)), mat_idx=4 if side > 0 else 3, rot_z=ang)

    # Iconic Moroccan National Flag on sleek cylindrical flagpole outside Casablanca Center
    fp_x = -31.0
    ym_f, d_f = massira_y_and_dir(fp_x)
    n_f = Vector((-d_f.y, d_f.x, 0.0))
    fp_base = Vector((fp_x - n_f.x * 13.8, ym_f - n_f.y * 13.8, 0.16))
    add_cyl(bm_f, fp_base + Vector((0, 0, 5.5)), 0.08, 0.045, 11.0, mat_idx=0, segs=14)
    uv_l = bm_f.loops.layers.uv.verify()
    fw, fh = 3.2, 2.1
    f_cols = []
    for i in range(9):
        u = i / 8.0
        wave = 0.18 * math.sin(u * math.pi * 2.2) * u
        p_bot = fp_base + Vector((0.1 + u * fw, wave, 8.75 - 0.12 * u))
        p_top = fp_base + Vector((0.1 + u * fw, wave * 0.85, 8.75 + fh - 0.06 * u))
        f_cols.append((bm_f.verts.new(p_bot), bm_f.verts.new(p_top), u))
    for i in range(8):
        b0, t0, u0 = f_cols[i]
        b1, t1, u1 = f_cols[i + 1]
        f = bm_f.faces.new([b0, b1, t1, t0])
        f.material_index = 5
        f.smooth = True
        for lp, uv in zip(f.loops, [(u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)]):
            lp[uv_l].uv = uv

    # Venezia Ice Outdoor Café Terrace Umbrellas & Bistro Tables
    for ux in (-69.5, -64.5, -59.5):
        ym_u, d_u = massira_y_and_dir(ux)
        n_u = Vector((-d_u.y, d_u.x, 0.0))
        ub = Vector((ux - n_u.x * 14.8, ym_u - n_u.y * 14.8, 0.16))
        add_cyl(bm_f, ub + Vector((0, 0, 1.25)), 0.038, 0.035, 2.5, mat_idx=1, segs=10)
        um = 6 if int(abs(ux)) % 2 == 0 else 7
        apex = bm_f.verts.new(ub + Vector((0, 0, 2.68)))
        rim = [bm_f.verts.new(ub + Vector((1.45 * math.cos(k * math.tau / 8), 1.45 * math.sin(k * math.tau / 8), 2.22))) for k in range(8)]
        for k in range(8):
            f = bm_f.faces.new([rim[k], rim[(k + 1) % 8], apex])
            f.material_index = um
        add_cyl(bm_f, ub + Vector((0, 0, 0.74)), 0.48, 0.48, 0.05, mat_idx=6, segs=16)

    finalize_bmesh("SM_Street_Furniture_Massira", bm_f, fmats, "07_Street_Furniture_Props")

    # 6B. Sleek Lofted Aerodynamic Modern Sedans & Iconic Casablanca Red Petit Taxis!
    def build_sleek_car_mesh(paint_mat: bpy.types.Material, is_taxi: bool = False) -> bpy.types.Mesh:
        """Build a genuine smooth contoured aerodynamic sedan/hatchback coachwork using
        9 longitudinal cross-section stations (curved nose, raked windshield, fastback roofline,
        tumblehome sides, smooth wheel wells, mirrors, recessed glass & alloy wheels)."""
        bm = bmesh.new()
        cmats = [paint_mat, M["car_glass"], M["car_tire"], M["steel_pole"], M["car_headlight"], M["car_taillight"], M["mullion_dark"], M["road_white"]]

        # Longitudinal profile stations: (x, z_bot, z_belt, z_top, half_w_bot, half_w_belt, half_w_top)
        # x from -2.18 (rear bumper) to +2.18 (front bumper)
        stations = [
            (-2.18, 0.28, 0.62, 0.72, 0.78, 0.84, 0.76),  # rear bumper
            (-2.02, 0.24, 0.84, 0.94, 0.86, 0.91, 0.82),  # trunk tail
            (-1.55, 0.22, 0.88, 0.98, 0.90, 0.93, 0.84),  # rear deck
            (-1.12, 0.22, 0.90, 1.38, 0.91, 0.94, 0.70),  # C-pillar / rear glass top
            (-0.18, 0.22, 0.90, 1.44, 0.91, 0.94, 0.68),  # roof crown
            (0.62,  0.22, 0.89, 1.38, 0.91, 0.94, 0.71),  # A-pillar / windshield top
            (1.18,  0.22, 0.87, 0.91, 0.90, 0.93, 0.85),  # cowl / base of windshield
            (1.94,  0.24, 0.74, 0.78, 0.86, 0.89, 0.80),  # front hood nose
            (2.18,  0.26, 0.56, 0.64, 0.76, 0.82, 0.74),  # front bumper
        ]

        # Build 8-vertex closed cross-section ring at each station (CCW looking from +X)
        rings = []
        for x, zb, zm, zt, wb, wm, wt in stations:
            pts = [
                (x, -wb, zb),        # 0 right sill
                (x, -wm, zm),        # 1 right beltline
                (x, -wt, zt),        # 2 right roof rail
                (x,  0.0, zt + 0.03),# 3 centerline crown
                (x,  wt, zt),        # 4 left roof rail
                (x,  wm, zm),        # 5 left beltline
                (x,  wb, zb),        # 6 left sill
                (x,  0.0, zb - 0.02),# 7 underbody center
            ]
            rings.append([bm.verts.new(Vector(p)) for p in pts])

        # Loft quads between consecutive stations; assign car_glass cleanly to windshield, side & rear windows!
        for i in range(len(rings) - 1):
            for k in range(8):
                k2 = (k + 1) % 8
                f = bm.faces.new([rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]])
                f.smooth = True
                # Identify greenhouse glass faces:
                # - Front windshield: station 5->6, top faces k in (2, 3)
                # - Rear windshield: station 2->3, top faces k in (2, 3)
                # - Side windows: stations 3->4 and 4->5, side-upper faces k in (1, 4)
                is_windshield = (i == 5 and k in (2, 3)) or (i == 2 and k in (2, 3))
                is_side_glass = (i in (3, 4) and k in (1, 4))
                f.material_index = 1 if (is_windshield or is_side_glass) else 0

        # Cap rear (station 0) and front (station -1) noses
        fr = bm.faces.new(list(reversed(rings[0])))
        fr.material_index = 0
        fr.smooth = True
        ff = bm.faces.new(rings[-1])
        ff.material_index = 0
        ff.smooth = True

        # Lower front grille, headlights, taillights, side mirrors & Casablanca Taxi roof sign
        add_box(bm, Vector((2.17, 0.0, 0.42)), Vector((0.06, 1.24, 0.22)), mat_idx=6)
        add_box(bm, Vector((-2.17, 0.0, 0.40)), Vector((0.06, 1.38, 0.18)), mat_idx=6)
        for sy in (-0.64, 0.64):
            add_box(bm, Vector((2.14, sy, 0.60)), Vector((0.12, 0.34, 0.11)), mat_idx=4)
            add_box(bm, Vector((-2.15, sy, 0.72)), Vector((0.10, 0.38, 0.11)), mat_idx=5)
            # Sleek side wing mirrors
            add_box(bm, Vector((0.78, sy * 1.56, 0.96)), Vector((0.16, 0.18, 0.10)), mat_idx=0)
        if is_taxi:
            add_box(bm, Vector((-0.08, 0.0, 1.54)), Vector((0.20, 0.48, 0.14)), mat_idx=7)

        # 4 Sculpted cylindrical rubber tires + gleaming metallic alloy rims!
        for wx in (-1.34, 1.36):
            for wy in (-0.86, 0.86):
                rot_x = Matrix.Rotation(math.pi * 0.5, 3, "X")
                add_cyl(bm, Vector((wx, wy, 0.33)), 0.33, 0.33, 0.22, mat_idx=2, segs=20, rot_mat=rot_x)
                add_cyl(bm, Vector((wx, wy * 1.02, 0.33)), 0.21, 0.21, 0.23, mat_idx=3, segs=16, rot_mat=rot_x)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"Mesh_Car_{paint_mat.name}")
        bm.to_mesh(mesh)
        bm.free()
        for mat in cmats:
            mesh.materials.append(mat)
        return mesh

    car_meshes = {
        "taxi": build_sleek_car_mesh(M["car_taxi_red"], is_taxi=True),
        "white": build_sleek_car_mesh(M["car_white"]),
        "silver": build_sleek_car_mesh(M["car_silver"]),
        "navy": build_sleek_car_mesh(M["car_navy"]),
        "black": build_sleek_car_mesh(M["car_black"]),
    }

    vehicles = [
        (-52.0, -2.5, +1, "taxi"),
        (-30.0, -6.2, +1, "white"),
        (-8.0, -2.5, +1, "black"),
        (18.0, -6.0, +1, "taxi"),
        (36.0, -2.5, +1, "silver"),
        (-102.0, -2.5, +1, "navy"),
        (-60.0, +2.6, -1, "silver"),
        (-38.0, +6.2, -1, "taxi"),
        (-14.0, +2.6, -1, "white"),
        (10.0, +6.2, -1, "navy"),
        (28.0, +2.6, -1, "taxi"),
        (-95.0, +6.2, -1, "black"),
    ]
    for vi, (vx, lane_off, dir_sign, ctype) in enumerate(vehicles, 1):
        ym, d = massira_y_and_dir(vx)
        n = Vector((-d.y, d.x, 0.0))
        ang = math.atan2(d.y, d.x) + (0.0 if dir_sign > 0 else math.pi)
        obj = bpy.data.objects.new(f"SM_Vehicle_{vi:02d}_{ctype}", car_meshes[ctype])
        obj.location = Vector((vx + n.x * lane_off, ym + n.y * lane_off, 0.0))
        obj.rotation_euler = Euler((0.0, 0.0, ang), "XYZ")
        link_obj(obj, "07_Street_Furniture_Props")


# ============================================================
# 7. Photorealistic World HDRI Sky, Sun & Hero ArchViz Cameras
# ============================================================
def setup_lighting(scene: bpy.types.Scene, mood: str = "day"):
    world = bpy.data.worlds.get("Casablanca_World") or bpy.data.worlds.new("Casablanca_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    mapping = nt.nodes.new("ShaderNodeMapping")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    if mood == "golden":
        env.image = load_img(HDRI_DIR / "belfast_sunset_puresky_2k.exr", "Linear Rec.709")
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(155.0))
        bg.inputs["Strength"].default_value = 1.15
        sun_elev, sun_az = 14.0, 245.0
        sun_col, sun_energy = (1.0, 0.72, 0.44), 4.2
        scene.view_settings.exposure = -0.10
    else:
        env.image = load_img(HDRI_DIR / "kloofendal_48d_partly_cloudy_puresky_2k.exr", "Linear Rec.709")
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(65.0))
        bg.inputs["Strength"].default_value = 1.05
        sun_elev, sun_az = 46.0, 215.0
        sun_col, sun_energy = (1.0, 0.95, 0.86), 3.6
        scene.view_settings.exposure = -0.25

    nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    sun_obj = bpy.data.objects.get("Sun_Casablanca")
    if not sun_obj:
        sun_data = bpy.data.lights.new("Sun_Casablanca", type="SUN")
        sun_obj = bpy.data.objects.new("Sun_Casablanca", sun_data)
        link_obj(sun_obj, "00_Cameras_Lighting")
    sun_obj.data.energy = sun_energy
    sun_obj.data.color = sun_col
    sun_obj.data.angle = math.radians(0.85)
    el = math.radians(90.0 - sun_elev)
    az = math.radians(sun_az)
    sun_obj.rotation_euler = Euler((el, 0.0, az), "XYZ")


def add_camera(name: str, pos: tuple[float, float, float], target: tuple[float, float, float], lens_mm: float = 28.0):
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens_mm
    cam_data.clip_start = 0.2
    cam_data.clip_end = 2500.0
    cam_obj = bpy.data.objects.new(name, cam_data)
    cam_obj.location = Vector(pos)
    direction = Vector(target) - Vector(pos)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return link_obj(cam_obj, "00_Cameras_Lighting")


def setup_cameras():
    # 1. Hero Street-Level Aller -> Twin Center (red crosswalk + glowing boutiques + palms + BOTH Twin Towers!)
    c1 = add_camera("Cam_01_Hero_Aller_TwinCenter", (-86.0, 12.2, 2.0), (32.0, 6.0, 26.0), lens_mm=21.0)
    # 2. North Storefronts Close-Up (ALDO, PLANET SPORT, LC WAIKIKI glowing vitrines + lush palms!)
    add_camera("Cam_02_North_Storefronts", (-78.0, 12.5, 2.0), (-46.0, 39.0, 6.8), lens_mm=24.0)
    # 3. Retour <- Massira (from Twin Center Esplanade looking back West along palm-lined boulevard!)
    add_camera("Cam_03_Retour_Massira", (46.0, 22.0, 3.0), (-62.0, 15.0, 8.0), lens_mm=25.0)
    # 4. Twin Center Plaza & Bofill Towers Low-Angle Architectural Shot (upright TWIN CENTER canopy + towers!)
    add_camera("Cam_04_TwinCenter_Plaza", (22.0, 29.0, 2.2), (44.0, -10.0, 38.0), lens_mm=20.0)
    # 5. Chajarati Tree Pit & Palm Close-Up (granite curb + cast-iron grate + bark + glowing LC WAIKIKI showcase!)
    add_camera("Cam_05_Chajarati_Pit_Closeup", (-48.5, 23.0, 1.55), (-43.5, 30.0, 0.85), lens_mm=30.0)
    # 6. Drone Mairie 45° Oblique Overview (full 120m hero corridor + Twin Towers + OSM city skyline!)
    add_camera("Cam_06_Drone_Mairie_Oblique", (-122.0, 66.0, 56.0), (20.0, 4.0, 18.0), lens_mm=26.0)
    bpy.context.scene.camera = c1


def main():
    scene = reset_scene()
    M = init_material_library()

    build_roads_and_sidewalks(M)
    build_twin_center_complex(M)
    build_hero_corridor_buildings(M)
    build_osm_context_city(M)
    build_chajarati_trees_and_export(M)
    build_street_furniture_and_vehicles(M)
    setup_lighting(scene, mood="day")
    setup_cameras()

    # Pack all textures inside the .blend so it's 100% portable when the user opens it on their PC!
    bpy.ops.file.pack_all()
    blend_path = OUT_DIR / "Casablanca_TwinCenter_100m_Hero.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    # Print scene stats
    total_objs = len(bpy.data.objects)
    total_polys = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH")
    print(f"SAVED BLEND: {blend_path} ({blend_path.stat().st_size / 1e6:.1f} MB) | {total_objs} objects | {total_polys:,} polygons")


if __name__ == "__main__":
    main()
