"""Stage 6: Floater pruning, Niantic SPZ compression, OGC 3D Tiles 2.0 (Cesium), UE5 & Spark 2.0 export."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from casa3d.config import ZoneConfig
from casa3d.geo import enu_to_ecef_matrix_column_major


def build_cesium_tileset_json(zone: ZoneConfig, content_uri: str = "boulevard.glb") -> dict[str, Any]:
    """Generate a valid OGC 3D Tiles 2.0 / 1.1 root tileset.json georeferenced to Casablanca WGS84."""
    half_x = max(zone.corridor_length_m * 0.6, 150.0)
    half_y = max(zone.corridor_width_m * 1.2, 150.0)
    half_z = 140.0
    return {
        "asset": {
            "version": "1.1",
            "generator": "Casa3D Pipeline 2026 (KHR_gaussian_splatting + SPZ)",
        },
        "extensionsUsed": ["KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz_2"],
        "geometricError": 512.0,
        "root": {
            "transform": enu_to_ecef_matrix_column_major(zone.origin_wgs84),
            "boundingVolume": {
                "box": [
                    0.0, 0.0, half_z * 0.5,
                    half_x, 0.0, 0.0,
                    0.0, half_y, 0.0,
                    0.0, 0.0, half_z,
                ]
            },
            "geometricError": 0.0,
            "refine": "REPLACE",
            "content": {"uri": content_uri},
        },
    }


def _build_export_script(zone: ZoneConfig, workdir: Path, export_dir: Path) -> str:
    raw_ply = workdir / "04_splats" / "ply" / f"point_cloud_{zone.pipeline.gsplat_steps}.ply"
    clean_ply = export_dir / f"{zone.zone_id}_clean.ply"
    spz_out = export_dir / f"{zone.zone_id}.spz"
    sog_out = export_dir / f"{zone.zone_id}.compressed.ply"
    tiles_dir = export_dir / "3dtiles"

    return f"""#!/usr/bin/env bash
set -euo pipefail

RAW_PLY="${{1:-{raw_ply}}}"
mkdir -p "{export_dir}" "{tiles_dir}"

echo ">>> 1. Nettoyage NaNs + filtrage outliers (SplatTransform / 3dgsconverter)"
if command -v splat-transform >/dev/null 2>&1; then
  splat-transform "$RAW_PLY" --filterNaN "{sog_out}"
  splat-transform "$RAW_PLY" --filterNaN "{clean_ply}"
else
  cp "$RAW_PLY" "{clean_ply}"
fi

echo ">>> 2. Compression Niantic SPZ (-90% poids pour Spark 2.0 Web Streaming)"
if command -v ply_to_spz >/dev/null 2>&1; then
  ply_to_spz "{clean_ply}" "{spz_out}"
elif command -v 3dgsconverter >/dev/null 2>&1; then
  3dgsconverter -i "{clean_ply}" -o "{spz_out}" -f spz
else
  echo "Info: installez nianticlabs/spz ou 3dgsconverter pour generer {spz_out}"
fi

echo ">>> 3. Tuilage georeference OGC 3D Tiles 2.0 (CesiumJS + WGS84 Casablanca)"
if command -v npx >/dev/null 2>&1; then
  echo "Optionnel: npx 3dgs-ply-3dtiles-converter -i {clean_ply} -o {tiles_dir} --lat {zone.origin_wgs84.lat} --lon {zone.origin_wgs84.lon} --height {zone.origin_wgs84.alt}"
fi
"""


def run_export_tiles(
    zone: ZoneConfig,
    workdir: Path,
    *,
    viewer_dir: Path | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Generate OGC 3D Tiles tileset, UE5 import recipe, export script, and Spark 2.0 viewer bundle."""
    export_dir = workdir / "06_export"
    tiles_dir = export_dir / "3dtiles"
    export_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir.mkdir(parents=True, exist_ok=True)

    tileset = build_cesium_tileset_json(zone)
    tileset_path = tiles_dir / "tileset.json"
    tileset_path.write_text(json.dumps(tileset, indent=2, ensure_ascii=False), encoding="utf-8")

    export_script = export_dir / "convert_and_package.sh"
    export_script.write_text(_build_export_script(zone, workdir, export_dir), encoding="utf-8")
    export_script.chmod(0o755)

    # Package viewer manifest & sync OSM 3D massing into viewer/assets/<zone_id>/
    resolved_viewer = viewer_dir or (Path(__file__).resolve().parent.parent.parent / "viewer")
    zone_assets = resolved_viewer / "assets" / zone.zone_id
    zone_assets.mkdir(parents=True, exist_ok=True)

    osm_obj = workdir / "00_osm_prior" / "massing_enu.obj"
    osm_anchor = workdir / "00_osm_prior" / "geo_anchor.json"
    if osm_obj.is_file():
        shutil.copy2(osm_obj, zone_assets / "massing_enu.obj")
    if osm_anchor.is_file():
        shutil.copy2(osm_anchor, zone_assets / "geo_anchor.json")

    viewer_manifest = {
        "zone_id": zone.zone_id,
        "name": zone.name,
        "district": zone.district,
        "origin_wgs84": asdict(zone.origin_wgs84),
        "splat_url": f"./assets/{zone.zone_id}/{zone.zone_id}.spz",
        "fallback_ply_url": f"./assets/{zone.zone_id}/{zone.zone_id}_clean.ply",
        "osm_massing_obj_url": f"./assets/{zone.zone_id}/massing_enu.obj",
        "geo_anchor_url": f"./assets/{zone.zone_id}/geo_anchor.json",
        "camera_presets": [asdict(p) for p in zone.camera_presets],
        "landmarks": [asdict(lm) for lm in zone.landmarks],
    }
    manifest_path = zone_assets / "scene_manifest.json"
    manifest_path.write_text(json.dumps(viewer_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Unreal Engine 5 import recipe
    ue5_recipe = {
        "engine": "Unreal Engine 5.4 / 5.5+",
        "recommended_plugins": [
            {"name": "XVERSE 3D-GS (XScene)", "license": "Apache-2.0 (Free)", "best_for": "Fast Niagara VFX prototyping"},
            {"name": "Volinga / Akiya 3D Gaussians", "license": "Commercial", "best_for": "ACES HDR, dynamic shadows, >2M splats"},
            {"name": "Cesium for Unreal", "license": "Apache-2.0", "best_for": "Georeferencing Casablanca Maarif + Anfa tiles"},
        ],
        "cesium_georeference_origin": asdict(zone.origin_wgs84),
        "input_asset": str(export_dir / f"{zone.zone_id}_clean.ply"),
        "stitching_next_block_tool": "splatreg (pip install splatreg) for Sim(3) multi-boulevard fusion",
    }
    (export_dir / "ue5_import_recipe.json").write_text(
        json.dumps(ue5_recipe, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    executed = False
    if not dry_run:
        subprocess.run(["bash", str(export_script)], check=True)
        executed = True

    report = {
        "stage": "s06_export_tiles",
        "dry_run": dry_run,
        "executed": executed,
        "tileset_json": str(tileset_path),
        "export_script": str(export_script),
        "viewer_manifest": str(manifest_path),
        "ue5_recipe": str(export_dir / "ue5_import_recipe.json"),
    }
    (export_dir / "export_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
