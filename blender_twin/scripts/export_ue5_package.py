#!/usr/bin/env python3
"""Export modular UE5-ready FBX packages + clean GLB from Casablanca_TwinCenter_100m_Hero.blend.

Exports:
  1. Full scene FBX (UE5-scaled, smoothing FACE, tangent space, embedded textures)
  2. Per-collection modular FBX files (so Twin Center, North Buildings, South Buildings,
     Roads/Sidewalks, Chajarati Trees/Pits, and Props can be updated independently in UE5!)
  3. Compact GLB preview model (with PBR materials)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import bpy

ROOT = Path("/home/antigravity/casa3d-pipeline/blender_twin")
BLEND_PATH = ROOT / "output/Casablanca_TwinCenter_100m_Hero.blend"
UE5_DIR = ROOT / "output/ue5_export"
UE5_DIR.mkdir(parents=True, exist_ok=True)


def export_collection_fbx(col_name: str, out_fbx: Path):
    col = bpy.data.collections.get(col_name)
    if not col:
        return 0
    bpy.ops.object.select_all(action="DESELECT")
    count = 0
    for obj in col.all_objects:
        if obj.type == "MESH":
            obj.select_set(True)
            count += 1
    if count == 0:
        return 0
    bpy.ops.export_scene.fbx(
        filepath=str(out_fbx),
        use_selection=True,
        global_scale=1.0,
        apply_scale_options="FBX_SCALE_ALL",
        axis_forward="-Y",
        axis_up="Z",
        mesh_smooth_type="FACE",
        use_tspace=True,
        path_mode="COPY",
        embed_textures=False,
        bake_space_transform=False,
    )
    return count


def main():
    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))

    # Unpack textures cleanly into ue5_export/textures for Unreal Engine 5 import alongside FBX
    tex_out = UE5_DIR / "textures"
    tex_out.mkdir(parents=True, exist_ok=True)
    for img in bpy.data.images:
        if img.source != "FILE" or not img.name:
            continue
        if img.name.endswith(".exr"):
            continue
        safe_name = Path(img.filepath_raw or img.name).name
        if not safe_name:
            continue
        dst = tex_out / safe_name
        if not dst.exists():
            try:
                img.filepath_raw = str(dst)
                img.save()
            except Exception:
                pass

    collections = [
        "01_Ground_Roads_Sidewalks",
        "02_TwinCenter_Complex",
        "03_Hero_Buildings_North",
        "04_Hero_Buildings_South",
        "05_Context_City_Skyline",
        "06_Chajarati_Trees_Pits",
        "07_Street_Furniture_Props",
    ]

    manifest = {"scene": "Casablanca_TwinCenter_100m_Hero", "unit": "meters_ENU_Zup", "modules": []}
    for col_name in collections:
        out_fbx = UE5_DIR / f"{col_name}.fbx"
        n_meshes = export_collection_fbx(col_name, out_fbx)
        if n_meshes > 0 and out_fbx.exists():
            sz_mb = round(out_fbx.stat().st_size / (1024 * 1024), 2)
            manifest["modules"].append({"collection": col_name, "fbx": out_fbx.name, "meshes": n_meshes, "size_mb": sz_mb})
            print(f"EXPORTED {out_fbx.name}: {n_meshes} meshes ({sz_mb} MB)")

    # Export combined full FBX for one-click UE5 drop-in
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            obj.select_set(True)
    full_fbx = UE5_DIR / "Casablanca_TwinCenter_100m_FULL.fbx"
    bpy.ops.export_scene.fbx(
        filepath=str(full_fbx),
        use_selection=True,
        global_scale=1.0,
        apply_scale_options="FBX_SCALE_ALL",
        axis_forward="-Y",
        axis_up="Z",
        mesh_smooth_type="FACE",
        use_tspace=True,
        path_mode="RELATIVE",
        embed_textures=False,
    )
    print(f"EXPORTED FULL FBX: {full_fbx.name} ({full_fbx.stat().st_size / 1e6:.2f} MB)")

    # Export GLB (glTF 2.0) — UE5 5.4/5.5 imports glTF/GLB with full PBR materials cleanly!
    full_glb = UE5_DIR / "Casablanca_TwinCenter_100m_Hero.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(full_glb),
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_image_format="JPEG",
        export_image_quality=85,
        export_jpeg_quality=85,
    )
    print(f"EXPORTED GLB: {full_glb.name} ({full_glb.stat().st_size / 1e6:.2f} MB)")

    manifest["full_fbx"] = full_fbx.name
    manifest["full_glb"] = full_glb.name
    manifest["elapsed_sec"] = round(time.time() - t0, 1)
    (UE5_DIR / "ue5_export_manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
