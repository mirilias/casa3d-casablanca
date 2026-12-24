"""Stage 0: Fetch OpenStreetMap 3D footprints & generate Casablanca metric ENU anchor + OBJ massing."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from casa3d.config import ZoneConfig
from casa3d.geo import (
    build_massing_from_osm_or_landmarks,
    enu_to_ecef_matrix_column_major,
    export_buildings_to_obj,
    fetch_osm_overpass,
    wgs84_to_ecef,
    wgs84_to_enu,
)


def run_osm_prior(
    zone: ZoneConfig,
    workdir: Path,
    *,
    offline: bool = False,
) -> dict[str, Any]:
    """Generate GeoJSON footprints, metric 3D OBJ massing, and WGS84/ENU/ECEF anchor files."""
    out_dir = workdir / "00_osm_prior"
    out_dir.mkdir(parents=True, exist_ok=True)

    overpass = None if offline else fetch_osm_overpass(zone)
    geojson, enu_buildings = build_massing_from_osm_or_landmarks(zone, overpass)

    geojson_path = out_dir / "buildings.geojson"
    geojson_path.write_text(json.dumps(geojson, indent=2, ensure_ascii=False), encoding="utf-8")

    obj_path = out_dir / "massing_enu.obj"
    mesh_count = export_buildings_to_obj(enu_buildings, obj_path)

    # Precompute metric ENU coordinates for all hero landmarks & control points
    landmarks_enu = []
    for lm in zone.landmarks:
        e, n, u = wgs84_to_enu(lm.lat, lm.lon, zone.origin_wgs84.alt, zone.origin_wgs84)
        landmarks_enu.append(
            {
                "id": lm.id,
                "name": lm.name,
                "category": lm.category,
                "height_m": lm.height_m,
                "footprint_m": list(lm.footprint_m),
                "wgs84": {"lat": lm.lat, "lon": lm.lon},
                "enu_base_m": [round(e, 3), round(n, 3), round(u, 3)],
                "enu_roof_m": [round(e, 3), round(n, 3), round(u + lm.height_m, 3)],
            }
        )

    anchor = {
        "zone_id": zone.zone_id,
        "zone_name": zone.name,
        "district": zone.district,
        "data_source": geojson["properties"]["source"],
        "origin_wgs84": asdict(zone.origin_wgs84),
        "origin_ecef_m": [round(v, 4) for v in wgs84_to_ecef(
            zone.origin_wgs84.lat, zone.origin_wgs84.lon, zone.origin_wgs84.alt
        )],
        "cesium_enu_to_ecef_4x4": enu_to_ecef_matrix_column_major(zone.origin_wgs84),
        "landmarks_enu": landmarks_enu,
        "camera_presets": [asdict(p) for p in zone.camera_presets],
        "building_count": mesh_count,
    }
    anchor_path = out_dir / "geo_anchor.json"
    anchor_path.write_text(json.dumps(anchor, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "stage": "s00_osm_prior",
        "source": anchor["data_source"],
        "buildings_exported": mesh_count,
        "geojson": str(geojson_path),
        "obj_mesh": str(obj_path),
        "geo_anchor": str(anchor_path),
    }
