"""Geospatial mathematics (WGS84 <-> ECEF <-> ENU), Sim(3) alignment, and OSM 3D massing."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from casa3d.config import GeoOrigin, ZoneConfig

# WGS84 ellipsoid constants
WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def wgs84_to_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> tuple[float, float, float]:
    """Convert geodetic WGS84 (lat, lon, alt) to Earth-Centered Earth-Fixed (X, Y, Z) in meters."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)

    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (n + alt_m) * cos_lat * cos_lon
    y = (n + alt_m) * cos_lat * sin_lon
    z = (n * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return (x, y, z)


def wgs84_to_enu(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    origin: GeoOrigin,
) -> tuple[float, float, float]:
    """Convert WGS84 coordinates into local metric East-North-Up (meters) relative to origin."""
    x, y, z = wgs84_to_ecef(lat_deg, lon_deg, alt_m)
    x0, y0, z0 = wgs84_to_ecef(origin.lat, origin.lon, origin.alt)
    dx, dy, dz = x - x0, y - y0, z - z0

    lat0 = math.radians(origin.lat)
    lon0 = math.radians(origin.lon)
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)

    east = -sin_lon * dx + cos_lon * dy
    north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz
    return (east, north, up)


def enu_to_ecef_matrix_column_major(origin: GeoOrigin) -> list[float]:
    """Return the 16-element column-major 4x4 ENU->ECEF matrix required by OGC 3D Tiles / Cesium."""
    x0, y0, z0 = wgs84_to_ecef(origin.lat, origin.lon, origin.alt)
    lat0 = math.radians(origin.lat)
    lon0 = math.radians(origin.lon)
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)

    # Basis vectors (East, North, Up) in ECEF
    e = (-sin_lon, cos_lon, 0.0)
    n = (-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat)
    u = (cos_lat * cos_lon, cos_lat * sin_lon, sin_lat)

    # Column-major 4x4 matrix [col0, col1, col2, col3]
    return [
        e[0], e[1], e[2], 0.0,
        n[0], n[1], n[2], 0.0,
        u[0], u[1], u[2], 0.0,
        x0, y0, z0, 1.0,
    ]


@dataclass
class Sim3Transform:
    """Similarity transform: p_dst = scale * (R @ p_src) + translation."""

    scale: float
    rotation: list[list[float]]  # 3x3
    translation: tuple[float, float, float]
    rmse_m: float

    def apply(self, point: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, z = point
        r = self.rotation
        tx, ty, tz = self.translation
        s = self.scale
        return (
            s * (r[0][0] * x + r[0][1] * y + r[0][2] * z) + tx,
            s * (r[1][0] * x + r[1][1] * y + r[1][2] * z) + ty,
            s * (r[2][0] * x + r[2][1] * y + r[2][2] * z) + tz,
        )

    def to_matrix_4x4(self) -> list[list[float]]:
        s = self.scale
        r = self.rotation
        tx, ty, tz = self.translation
        return [
            [s * r[0][0], s * r[0][1], s * r[0][2], tx],
            [s * r[1][0], s * r[1][1], s * r[1][2], ty],
            [s * r[2][0], s * r[2][1], s * r[2][2], tz],
            [0.0, 0.0, 0.0, 1.0],
        ]


def _mat3_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _mat3_t(a: list[list[float]]) -> list[list[float]]:
    return [[a[j][i] for j in range(3)] for i in range(3)]


def _mat3_det(a: list[list[float]]) -> float:
    return (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )


def _jacobi_eigen_sym3(m: list[list[float]], iterations: int = 50) -> tuple[list[float], list[list[float]]]:
    """Jacobi eigenvalue solver for a 3x3 real symmetric matrix (pure stdlib)."""
    a = [row[:] for row in m]
    v = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]

    for _ in range(iterations):
        # Find largest off-diagonal element
        p, q = 0, 1
        max_val = abs(a[0][1])
        for i, j in ((0, 2), (1, 2)):
            if abs(a[i][j]) > max_val:
                max_val = abs(a[i][j])
                p, q = i, j
        if max_val < 1e-13:
            break

        diff = a[q][q] - a[p][p]
        if abs(diff) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * a[p][q], diff)
        c, s = math.cos(theta), math.sin(theta)

        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0

        for r in range(3):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq

        for r in range(3):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = c * vrp - s * vrq
            v[r][q] = s * vrp + c * vrq

    vals = [a[0][0], a[1][1], a[2][2]]
    # Sort descending
    order = sorted(range(3), key=lambda k: vals[k], reverse=True)
    sorted_vals = [vals[k] for k in order]
    sorted_vecs = [[v[r][k] for k in order] for r in range(3)]
    return sorted_vals, sorted_vecs


def _cross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(c * c for c in v))


def estimate_sim3_umeyama(
    src_points: list[tuple[float, float, float]],
    dst_points: list[tuple[float, float, float]],
) -> Sim3Transform:
    """Compute optimal Sim(3) similarity transform (s, R, t) mapping src_points -> dst_points.

    Uses Horn's quaternion/polar formulation via pure-Python 3x3 eigendecomposition so it runs
    even on minimal environments without NumPy, while maintaining exact double precision.
    """
    n = len(src_points)
    if n < 3 or n != len(dst_points):
        raise ValueError("Need at least 3 corresponding 3D points for Sim(3) alignment.")

    mu_s = [sum(p[k] for p in src_points) / n for k in range(3)]
    mu_d = [sum(p[k] for p in dst_points) / n for k in range(3)]

    s_centered = [[p[k] - mu_s[k] for k in range(3)] for p in src_points]
    d_centered = [[p[k] - mu_d[k] for k in range(3)] for p in dst_points]

    var_s = sum(sum(c * c for c in p) for p in s_centered) / n
    if var_s < 1e-12:
        raise ValueError("Degenerate source point set (zero variance).")

    # Cross-covariance H = (1/n) * sum(d_i * s_i^T)
    h = [[0.0] * 3 for _ in range(3)]
    for sc, dc in zip(s_centered, d_centered):
        for i in range(3):
            for j in range(3):
                h[i][j] += dc[i] * sc[j] / n

    # SVD of H via eigendecomposition of H^T H = V Sigma^2 V^T
    hth = _mat3_mul(_mat3_t(h), h)
    eigvals, v_mat = _jacobi_eigen_sym3(hth)
    sigmas = [math.sqrt(max(ev, 0.0)) for ev in eigvals]

    # Compute U columns u_k = (H v_k) / sigma_k
    u_cols: list[list[float]] = []
    for k in range(3):
        vk = [v_mat[r][k] for r in range(3)]
        if sigmas[k] > 1e-10:
            hv = [sum(h[r][c] * vk[c] for c in range(3)) for r in range(3)]
            u_cols.append([c / sigmas[k] for c in hv])
        else:
            u_cols.append([0.0, 0.0, 0.0])

    # Orthonormalize / complete third column if planar points (rank 2)
    if _norm(u_cols[2]) < 1e-6:
        c2 = _cross(u_cols[0], u_cols[1])
        c2_norm = _norm(c2)
        if c2_norm < 1e-9:
            raise ValueError("Collinear control points: cannot determine unique 3D rotation.")
        u_cols[2] = [x / c2_norm for x in c2]

    u_mat = [[u_cols[c][r] for c in range(3)] for r in range(3)]

    # Ensure proper rotation (det(R) = +1)
    r_cand = _mat3_mul(u_mat, _mat3_t(v_mat))
    sign_last = 1.0 if _mat3_det(r_cand) >= 0.0 else -1.0
    s_diag = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, sign_last]]
    r_mat = _mat3_mul(_mat3_mul(u_mat, s_diag), _mat3_t(v_mat))

    trace_ds = sigmas[0] + sigmas[1] + sign_last * sigmas[2]
    scale = trace_ds / var_s

    t = (
        mu_d[0] - scale * sum(r_mat[0][j] * mu_s[j] for j in range(3)),
        mu_d[1] - scale * sum(r_mat[1][j] * mu_s[j] for j in range(3)),
        mu_d[2] - scale * sum(r_mat[2][j] * mu_s[j] for j in range(3)),
    )

    prelim = Sim3Transform(scale=scale, rotation=r_mat, translation=t, rmse_m=0.0)
    sq_err = 0.0
    for sp, dp in zip(src_points, dst_points):
        pred = prelim.apply(sp)
        sq_err += sum((pred[k] - dp[k]) ** 2 for k in range(3))
    rmse = math.sqrt(sq_err / n)
    return Sim3Transform(scale=scale, rotation=r_mat, translation=t, rmse_m=rmse)


def fetch_osm_overpass(zone: ZoneConfig, timeout_s: int = 20) -> dict[str, Any] | None:
    """Query OpenStreetMap Overpass API for building footprints and roads inside zone bbox."""
    b = zone.bbox_wgs84
    bbox_str = f"{b.south},{b.west},{b.north},{b.east}"
    query = (
        f"[out:json][timeout:{timeout_s}];"
        "("
        f'way["building"]({bbox_str});'
        f'relation["building"]({bbox_str});'
        f'way["highway"~"primary|secondary|tertiary|residential|pedestrian|footway"]({bbox_str});'
        ");"
        "out body;>;out skel qt;"
    )
    req = urllib.request.Request(
        "https://overpass-api.de/api/interpreter",
        data=urllib.parse.urlencode({"data": query}).encode("utf-8"),
        headers={"User-Agent": "Casa3D-Pipeline/0.1 (Casablanca 3DGS Research)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _estimate_height_from_tags(tags: dict[str, Any]) -> float:
    raw_h = tags.get("height")
    if raw_h:
        cleaned = str(raw_h).lower().replace("m", "").strip()
        try:
            return max(3.0, float(cleaned))
        except ValueError:
            pass
    raw_lvl = tags.get("building:levels")
    if raw_lvl:
        try:
            return max(3.5, float(raw_lvl) * 3.4)
        except ValueError:
            pass
    return 18.0


def build_massing_from_osm_or_landmarks(
    zone: ZoneConfig,
    overpass_data: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert Overpass buildings (or curated Casablanca landmark footprints) into GeoJSON + ENU polygons."""
    features: list[dict[str, Any]] = []
    enu_buildings: list[dict[str, Any]] = []

    if overpass_data and overpass_data.get("elements"):
        nodes = {
            el["id"]: (el["lat"], el["lon"])
            for el in overpass_data["elements"]
            if el.get("type") == "node"
        }
        for el in overpass_data["elements"]:
            if el.get("type") != "way":
                continue
            tags = el.get("tags", {})
            coords = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
            if len(coords) < 2:
                continue
            if "building" in tags and len(coords) >= 4:
                h = _estimate_height_from_tags(tags)
                ring_wgs = [[lon, lat] for lat, lon in coords]
                if ring_wgs[0] != ring_wgs[-1]:
                    ring_wgs.append(ring_wgs[0])
                ring_enu = [
                    wgs84_to_enu(lat, lon, zone.origin_wgs84.alt, zone.origin_wgs84)
                    for lat, lon in coords[:-1]
                ]
                features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "osm_id": el["id"],
                            "name": tags.get("name", ""),
                            "height_m": h,
                            "kind": "building",
                        },
                        "geometry": {"type": "Polygon", "coordinates": [ring_wgs]},
                    }
                )
                enu_buildings.append(
                    {
                        "id": f"osm_{el['id']}",
                        "name": tags.get("name", ""),
                        "height_m": h,
                        "polygon_enu": [(p[0], p[1]) for p in ring_enu],
                    }
                )
            elif "highway" in tags:
                features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "osm_id": el["id"],
                            "name": tags.get("name", ""),
                            "highway": tags["highway"],
                            "kind": "road",
                        },
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[lon, lat] for lat, lon in coords],
                        },
                    }
                )

    # Always ensure curated landmarks are present (especially in offline mode)
    if not enu_buildings:
        deg_lat_per_m = 1.0 / 111_320.0
        deg_lon_per_m = 1.0 / (111_320.0 * math.cos(math.radians(zone.origin_wgs84.lat)))
        for lm in zone.landmarks:
            cx, cy, _ = wgs84_to_enu(lm.lat, lm.lon, zone.origin_wgs84.alt, zone.origin_wgs84)
            hw, hd = lm.footprint_m[0] * 0.5, lm.footprint_m[1] * 0.5
            poly_enu = [
                (cx - hw, cy - hd),
                (cx + hw, cy - hd),
                (cx + hw, cy + hd),
                (cx - hw, cy + hd),
            ]
            dlat = hd * deg_lat_per_m
            dlon = hw * deg_lon_per_m
            ring_wgs = [
                [lm.lon - dlon, lm.lat - dlat],
                [lm.lon + dlon, lm.lat - dlat],
                [lm.lon + dlon, lm.lat + dlat],
                [lm.lon - dlon, lm.lat + dlat],
                [lm.lon - dlon, lm.lat - dlat],
            ]
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "id": lm.id,
                        "name": lm.name,
                        "height_m": lm.height_m,
                        "category": lm.category,
                        "kind": "landmark",
                    },
                    "geometry": {"type": "Polygon", "coordinates": [ring_wgs]},
                }
            )
            enu_buildings.append(
                {
                    "id": lm.id,
                    "name": lm.name,
                    "height_m": lm.height_m,
                    "polygon_enu": poly_enu,
                }
            )

    geojson = {
        "type": "FeatureCollection",
        "name": zone.zone_id,
        "properties": {
            "origin_wgs84": {
                "lat": zone.origin_wgs84.lat,
                "lon": zone.origin_wgs84.lon,
                "alt": zone.origin_wgs84.alt,
            },
            "source": "osm_overpass" if (overpass_data and overpass_data.get("elements")) else "curated_casablanca_landmarks",
        },
        "features": features,
    }
    return geojson, enu_buildings


def export_buildings_to_obj(enu_buildings: list[dict[str, Any]], output_path: Path) -> int:
    """Extrude ENU building polygons into a clean metric Wavefront OBJ (Y-up for Three.js/Blender)."""
    lines = [
        "# Casa3D Metric Building Prior Mesh (meters, Three.js Y-up: X=East, Y=Up, Z=-North)",
    ]
    vertex_offset = 1
    mesh_count = 0

    for b in enu_buildings:
        poly = b["polygon_enu"]
        h = float(b["height_m"])
        n = len(poly)
        if n < 3:
            continue
        mesh_count += 1
        lines.append(f"o {b['id']}")
        # Base vertices (y = 0) and roof vertices (y = h)
        for east, north in poly:
            lines.append(f"v {east:.3f} 0.000 {-north:.3f}")
        for east, north in poly:
            lines.append(f"v {east:.3f} {h:.3f} {-north:.3f}")

        # Side wall quads
        for i in range(n):
            j = (i + 1) % n
            b0 = vertex_offset + i
            b1 = vertex_offset + j
            t1 = vertex_offset + n + j
            t0 = vertex_offset + n + i
            lines.append(f"f {b0} {b1} {t1} {t0}")

        # Roof fan
        roof_indices = [str(vertex_offset + n + i) for i in range(n)]
        lines.append("f " + " ".join(roof_indices))
        vertex_offset += 2 * n

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mesh_count
