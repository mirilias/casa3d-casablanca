"""Stage 6: Floater/sky pruning, ENU->RUB branching, SPZ v4, Spark 2.4 RAD LoD, OGC 3D Tiles 1.1 & UE 5.8 export."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from casa3d.config import ZoneConfig
from casa3d.geo import enu_to_ecef_matrix_column_major


TRANSFORM_ENU_TO_RUB_SCRIPT = r'''#!/usr/bin/env python3
"""Canonical Casa3D Stage 6 PLY pruner and ENU Z-up -> Three.js/Spark RUB Y-up transformer.

Performs:
  1. --mode prune_enu:
     - Drops splats with NaN/Inf in position, color, SH, opacity, rotation, or +Inf/NaN scale,
       plus zero-norm quaternions.
     - Crops to the corridor ENU bounding box (with ceiling height above ground) AND enforces
       |x|, |y|, |z| < max_abs_coord (default 2046.0 m) so Niantic SPZ 24-bit fixed-point
       encoding (fractionalBits=12, range [-2048, +2047]) never wraps distant floaters into
       the boulevard.
     - Filters low-opacity haze (sigmoid(opacity) > min_opacity, default 0.05).
     - Writes geospatial Z-up header comments (epsg=4979, offsetx/y/z=0) so
       3DGS-PLY-3DTiles-Converter recognizes source Z-up instead of defaulting to COLMAP Y-down.
  2. --mode enu_to_rub:
     - Applies exact rigid rotation Rx(-90 deg): (E, N, U) -> (E, U, -N) to:
         * positions (x, y, z) and normals (nx, ny, nz) if present,
         * quaternions (rot_0..rot_3 = w, x, y, z) via q' = q_rot * q,
         * spherical harmonics f_rest_* (bands l=1, 2, 3) via exact real Wigner-D matrices
           derived from the standard 3DGS / gsplat Condon-Shortley real SH polynomial basis.
     - Writes RUB Y-up PLY cleanly (without Z-up geospatial comments) for Spark 2.4 / SPZ v4 / RAD.
  3. --mode stamp_enu_header:
     - Preserves vertex payload unchanged while ensuring Z-up geospatial comments are present
       after external tools (3dgsconverter / splat-transform) rewrite the PLY header.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

PLY_TYPE_TO_DTYPE = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}

DTYPE_TO_PLY_TYPE = {
    np.dtype("i1"): "char",
    np.dtype("u1"): "uchar",
    np.dtype("i2"): "short",
    np.dtype("u2"): "ushort",
    np.dtype("i4"): "int",
    np.dtype("u4"): "uint",
    np.dtype("f4"): "float",
    np.dtype("f8"): "double",
}

# Standard INRIA 3DGS / gsplat real spherical harmonics constants
C1 = 0.4886025119029199
C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


def read_binary_ply(path: Path) -> tuple[np.ndarray, list[tuple[str, str]], list[str], str]:
    """Read a binary 3DGS PLY into a structured NumPy array."""
    with path.open("rb") as f:
        magic = f.readline().decode("ascii").strip()
        if magic != "ply":
            raise ValueError(f"Not a PLY file: {path}")

        endian = "<"
        vertex_count = 0
        in_vertex = False
        props: list[tuple[str, str]] = []
        comments: list[str] = []

        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Unexpected EOF in PLY header: {path}")
            line = raw.decode("ascii", errors="replace").strip()
            if line == "end_header":
                break
            if line.startswith("comment "):
                comments.append(line[len("comment "):])
            elif line.startswith("format "):
                parts = line.split()
                if parts[1] == "binary_little_endian":
                    endian = "<"
                elif parts[1] == "binary_big_endian":
                    endian = ">"
                else:
                    raise ValueError(f"Unsupported PLY format '{parts[1]}' (expected binary)")
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                if parts[1] == "list":
                    raise ValueError("List properties on vertex element are not supported in 3DGS PLY")
                props.append((parts[2], parts[1]))

        dtype = np.dtype([(name, endian + PLY_TYPE_TO_DTYPE[ptype]) for name, ptype in props])
        data = np.fromfile(f, dtype=dtype, count=vertex_count)

    if len(data) != vertex_count:
        raise ValueError(f"PLY truncated: expected {vertex_count} vertices, got {len(data)}")
    return data.copy(), props, comments, endian


def write_binary_ply(
    path: Path,
    data: np.ndarray,
    comments: list[str] | None = None,
) -> None:
    """Write a structured NumPy array as a binary little-endian 3DGS PLY."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Normalize to little-endian for universal compatibility
    le_fields = []
    header_props = []
    for name in data.dtype.names or ():
        sub = data.dtype.fields[name][0]
        base = np.dtype(sub.str.replace(">", "<").replace("=", "<"))
        le_fields.append((name, base))
        header_props.append((name, DTYPE_TO_PLY_TYPE[np.dtype(base.type)]))

    out = np.asarray(data, dtype=np.dtype(le_fields))
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
    ]
    for c in comments or []:
        header_lines.append(f"comment {c}")
    header_lines.append(f"element vertex {len(out)}")
    for name, ptype in header_props:
        header_lines.append(f"property {ptype} {name}")
    header_lines.append("end_header\n")

    with path.open("wb") as f:
        f.write("\n".join(header_lines).encode("ascii"))
        out.tofile(f)


def _eval_sh_band(band: int, dirs: np.ndarray) -> np.ndarray:
    """Evaluate real 3DGS SH basis functions for band l in {1, 2, 3} at unit vectors (M, 3)."""
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    if band == 1:
        return np.stack([-C1 * y, C1 * z, -C1 * x], axis=-1)
    if band == 2:
        xx, yy, zz = x * x, y * y, z * z
        return np.stack(
            [
                C2[0] * x * y,
                C2[1] * y * z,
                C2[2] * (2.0 * zz - xx - yy),
                C2[3] * x * z,
                C2[4] * (xx - yy),
            ],
            axis=-1,
        )
    if band == 3:
        xx, yy, zz = x * x, y * y, z * z
        return np.stack(
            [
                C3[0] * y * (3.0 * xx - yy),
                C3[1] * x * y * z,
                C3[2] * y * (4.0 * zz - xx - yy),
                C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
                C3[4] * x * (4.0 * zz - xx - yy),
                C3[5] * z * (xx - yy),
                C3[6] * x * (xx - 3.0 * yy),
            ],
            axis=-1,
        )
    raise ValueError(f"Unsupported SH band: {band}")


def compute_sh_rotation_matrix(band: int, rot_3x3: np.ndarray) -> np.ndarray:
    """Compute exact (2l+1)x(2l+1) real Wigner-D matrix M such that Y_l(d)^T (M c) = Y_l(R^T d)^T c."""
    # Deterministic Fibonacci sphere sample directions
    n_samples = 64
    idx = np.arange(n_samples, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_samples)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    dirs = np.stack(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)],
        axis=-1,
    )
    dirs_src = dirs @ rot_3x3  # (R^T @ d)^T = d^T @ R
    y_dst = _eval_sh_band(band, dirs)
    y_src = _eval_sh_band(band, dirs_src)
    # Solve y_dst @ M = y_src  =>  y_dst(d)^T (M c) = y_src(d)^T c
    mat, _, _, _ = np.linalg.lstsq(y_dst, y_src, rcond=None)
    # Clean numerical noise (<1e-13)
    mat[np.abs(mat) < 1e-12] = 0.0
    return mat.astype(np.float64)


def prune_enu(
    data: np.ndarray,
    *,
    bbox: tuple[float, float, float, float, float, float] | None,
    min_opacity: float,
    max_abs_coord: float,
) -> np.ndarray:
    """Filter NaNs, invalid scales/quats, sky/corridor outliers, SPZ wrap risks, and low-opacity haze."""
    names = set(data.dtype.names or ())
    n = len(data)
    keep = np.ones(n, dtype=bool)

    # 1. Finite check across all core numeric properties
    for field in data.dtype.names or ():
        arr = data[field]
        if np.issubdtype(arr.dtype, np.floating):
            if field.startswith("scale_"):
                # Allow -inf (zero-thickness 2DGS), reject NaN and +inf
                keep &= ~np.isnan(arr) & ~np.isposinf(arr)
            else:
                keep &= np.isfinite(arr)

    # 2. Non-zero quaternion norm
    if {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(names):
        qnorm2 = (
            data["rot_0"].astype(np.float64) ** 2
            + data["rot_1"].astype(np.float64) ** 2
            + data["rot_2"].astype(np.float64) ** 2
            + data["rot_3"].astype(np.float64) ** 2
        )
        keep &= qnorm2 > 1e-12

    # 3. Position bounds (corridor bbox + hard SPZ 24-bit fixed-point safety clamp)
    if {"x", "y", "z"}.issubset(names):
        x = data["x"].astype(np.float64)
        y = data["y"].astype(np.float64)
        z = data["z"].astype(np.float64)
        keep &= (np.abs(x) < max_abs_coord) & (np.abs(y) < max_abs_coord) & (np.abs(z) < max_abs_coord)
        if bbox is not None:
            min_e, max_e, min_n, max_n, min_u, max_u = bbox
            in_bbox = (
                (x >= min_e) & (x <= max_e)
                & (y >= min_n) & (y <= max_n)
                & (z >= min_u) & (z <= max_u)
            )
            base_n = int(keep.sum())
            kept_bbox_n = int((keep & in_bbox).sum())
            if base_n > 0 and kept_bbox_n >= max(1000, int(0.25 * base_n)):
                keep &= in_bbox
            elif base_n > 0:
                print(
                    f"[prune_enu] Fixed ENU bbox retained only {kept_bbox_n}/{base_n} splats "
                    "(non-metric/shifted SfM frame); applying robust percentile bounds instead."
                )
                for coord in (x, y, z):
                    p01, p99 = np.percentile(coord[keep], [1.0, 99.0])
                    pad = max(float(p99 - p01) * 0.5, 5.0)
                    keep &= (coord >= p01 - pad) & (coord <= p99 + pad)

    # 4. Opacity cutoff (handles both standard logit 'opacity' and SplatTransform 'opacity_linear')
    if min_opacity > 0.0:
        if "opacity_linear" in names:
            keep &= data["opacity_linear"].astype(np.float64) >= min_opacity
        elif "opacity" in names:
            logit = np.clip(data["opacity"].astype(np.float64), -30.0, 30.0)
            alpha = 1.0 / (1.0 + np.exp(-logit))
            keep &= alpha >= min_opacity

    return data[keep].copy()


def transform_enu_to_rub(data: np.ndarray) -> np.ndarray:
    """Transform canonical ENU Z-up splats to Three.js / Spark RUB Y-up via Rx(-90 deg): (E, N, U) -> (E, U, -N)."""
    out = data.copy()
    names = set(out.dtype.names or ())

    # Exact rotation matrix R = Rx(-90 deg): p_rub = R @ p_enu
    rot_3x3 = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )

    # 1. Positions: (E, N, U) -> (E, U, -N)
    if {"x", "y", "z"}.issubset(names):
        e = out["x"].copy()
        n = out["y"].copy()
        u = out["z"].copy()
        out["x"] = e
        out["y"] = u
        out["z"] = -n

    # 2. Normals (if present): same Rx(-90 deg)
    if {"nx", "ny", "nz"}.issubset(names):
        nx = out["nx"].copy()
        ny = out["ny"].copy()
        nz = out["nz"].copy()
        out["nx"] = nx
        out["ny"] = nz
        out["nz"] = -ny

    # 3. Quaternions (w, x, y, z): q' = q_rot * q, where q_rot = (cos(-45), sin(-45), 0, 0) = (s2, -s2, 0, 0)
    if {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(names):
        w = out["rot_0"].astype(np.float64)
        qx = out["rot_1"].astype(np.float64)
        qy = out["rot_2"].astype(np.float64)
        qz = out["rot_3"].astype(np.float64)
        inv_s2 = math.sqrt(0.5)
        nw = inv_s2 * (w + qx)
        nx = inv_s2 * (qx - w)
        ny = inv_s2 * (qy + qz)
        nz = inv_s2 * (qz - qy)
        norm = np.sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
        norm = np.where(norm > 1e-12, norm, 1.0)
        out["rot_0"] = (nw / norm).astype(out["rot_0"].dtype)
        out["rot_1"] = (nx / norm).astype(out["rot_1"].dtype)
        out["rot_2"] = (ny / norm).astype(out["rot_2"].dtype)
        out["rot_3"] = (nz / norm).astype(out["rot_3"].dtype)

    # 4. Spherical harmonics f_rest_* (channel-major: [R_0..R_{K-1}, G_0..G_{K-1}, B_0..B_{K-1}])
    f_rest_names = sorted(
        (name for name in names if name.startswith("f_rest_")),
        key=lambda s: int(s.split("_")[-1]),
    )
    num_rest = len(f_rest_names)
    if num_rest > 0 and num_rest % 3 == 0:
        per_ch = num_rest // 3
        band_slices: list[tuple[int, int, int]] = []
        if per_ch >= 3:
            band_slices.append((1, 0, 3))
        if per_ch >= 8:
            band_slices.append((2, 3, 8))
        if per_ch >= 15:
            band_slices.append((3, 8, 15))

        sh_mats = {band: compute_sh_rotation_matrix(band, rot_3x3) for band, _, _ in band_slices}
        for ch in range(3):
            base = ch * per_ch
            for band, start, end in band_slices:
                cols = [f"f_rest_{base + k}" for k in range(start, end)]
                block = np.stack([out[c].astype(np.float64) for c in cols], axis=-1)  # (N, 2l+1)
                rotated = block @ sh_mats[band].T
                for idx_c, col_name in enumerate(cols):
                    out[col_name] = rotated[:, idx_c].astype(out[col_name].dtype)

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Casa3D Stage 6 ENU PLY pruner & ENU->RUB converter")
    parser.add_argument("--mode", choices=["prune_enu", "enu_to_rub", "stamp_enu_header"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=6,
        metavar=("MIN_E", "MAX_E", "MIN_N", "MAX_N", "MIN_U", "MAX_U"),
        default=None,
        help="Corridor ENU bounding box crop (meters)",
    )
    parser.add_argument("--min-opacity", type=float, default=0.05, help="Minimum linear alpha (0..1)")
    parser.add_argument(
        "--max-abs-coord",
        type=float,
        default=2046.0,
        help="Hard |x|,|y|,|z| clamp (meters) to avoid SPZ 24-bit fixed-point wrap at +-2048m",
    )
    args = parser.parse_args()

    data, _, comments, _ = read_binary_ply(args.input)
    in_count = len(data)

    if args.mode == "prune_enu":
        out = prune_enu(
            data,
            bbox=tuple(args.bbox) if args.bbox else None,
            min_opacity=args.min_opacity,
            max_abs_coord=args.max_abs_coord,
        )
        enu_comments = [
            "Casa3D canonical ENU Z-up Gaussian Splat PLY",
            "coordinate_system=enu_z_up",
            "epsg=4979",
            "offsetx=0 offsety=0 offsetz=0",
        ]
        write_binary_ply(args.output, out, comments=enu_comments)
        print(f"[prune_enu] {in_count} -> {len(out)} splats ({args.output})")
    elif args.mode == "enu_to_rub":
        out = transform_enu_to_rub(data)
        # Explicitly omit epsg/offsetx so downstream web viewers treat as RUB Y-up
        rub_comments = [
            "Casa3D Web Spark 2.4 RUB Y-up Gaussian Splat PLY (X=East, Y=Up, Z=-North)",
            "coordinate_system=rub_y_up",
        ]
        write_binary_ply(args.output, out, comments=rub_comments)
        print(f"[enu_to_rub] Transformed {len(out)} splats ENU Z-up -> RUB Y-up ({args.output})")
    elif args.mode == "stamp_enu_header":
        filtered = [
            c for c in comments
            if not any(k in c.lower() for k in ("coordinate_system=", "epsg=", "offsetx="))
        ]
        filtered.extend(
            [
                "coordinate_system=enu_z_up",
                "epsg=4979",
                "offsetx=0 offsety=0 offsetz=0",
            ]
        )
        write_binary_ply(args.output, data, comments=filtered)
        print(f"[stamp_enu_header] Stamped Z-up geospatial header on {len(data)} splats ({args.output})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def resolve_input_ply(zone: ZoneConfig, workdir: Path) -> tuple[Path, str]:
    """Resolve best available upstream PLY: Stage 5 refined -> Stage 4 latest -> Stage 4 final step (steps-1)."""
    refined_meta = workdir / "05_difix_refine" / "refined_splat.json"
    if refined_meta.is_file():
        try:
            payload = json.loads(refined_meta.read_text(encoding="utf-8"))
            ply_str = payload.get("ply_path")
            if ply_str:
                return Path(ply_str), str(payload.get("coordinate_frame", "enu_z_up"))
        except (json.JSONDecodeError, OSError):
            pass

    latest_meta = workdir / "04_splats" / "latest_splat.json"
    if latest_meta.is_file():
        try:
            payload = json.loads(latest_meta.read_text(encoding="utf-8"))
            ply_str = payload.get("ply_path")
            if ply_str:
                return Path(ply_str), str(payload.get("coordinate_frame", "enu_z_up"))
        except (json.JSONDecodeError, OSError):
            pass

    # gsplat simple_trainer.py uses 0-indexed steps (0 .. max_steps - 1)
    final_step = max(0, int(zone.pipeline.gsplat_steps) - 1)
    return workdir / "04_splats" / "ply" / f"point_cloud_{final_step}.ply", "enu_z_up"


def build_cesium_tileset_json(zone: ZoneConfig, content_uri: str = "tiles/0/0/0/0.glb") -> dict[str, Any]:
    """Generate a spec-valid OGC 3D Tiles 1.1 root tileset.json georeferenced to Casablanca WGS84.

    Declares glTF extensions (KHR_gaussian_splatting + KHR_gaussian_splatting_compression_spz_2)
    inside extensions.3DTILES_content_gltf as required by CesiumJS 1.139+ and Cesium for Unreal v2.x.
    """
    half_x = max(zone.corridor_length_m * 0.6, 150.0)
    half_y = max(zone.corridor_width_m * 1.2, 150.0)
    half_z = 135.0
    return {
        "asset": {
            "version": "1.1",
            "generator": "Casa3D Pipeline 2026 (OGC 3D Tiles 1.1 + KHR_gaussian_splatting + SPZ)",
        },
        "extensionsUsed": ["3DTILES_content_gltf"],
        "extensions": {
            "3DTILES_content_gltf": {
                "extensionsUsed": [
                    "KHR_gaussian_splatting",
                    "KHR_gaussian_splatting_compression_spz_2",
                ],
                "extensionsRequired": [
                    "KHR_gaussian_splatting",
                    "KHR_gaussian_splatting_compression_spz_2",
                ],
            }
        },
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


def _build_export_script(
    zone: ZoneConfig,
    workdir: Path,
    export_dir: Path,
    zone_assets: Path,
    transform_script: Path,
) -> str:
    resolved_ply, _ = resolve_input_ply(zone, workdir)
    final_step = max(0, int(zone.pipeline.gsplat_steps) - 1)
    half_extent = max(zone.corridor_length_m * 0.85, 320.0)
    ceiling_m = 135.0  # 20m above Twin Center 115m roof; trims distant sky floaters

    enu_bbox_ply = export_dir / f"{zone.zone_id}_enu_bbox.ply"
    enu_sor_ply = export_dir / f"{zone.zone_id}_enu_sor.ply"
    enu_clean_ply = export_dir / f"{zone.zone_id}_enu_clean.ply"
    rub_ply = export_dir / f"{zone.zone_id}_rub.ply"
    spz_out = export_dir / f"{zone.zone_id}.spz"
    sog_out = export_dir / f"{zone.zone_id}.sog"
    glb_out = export_dir / f"{zone.zone_id}.glb"
    rad_out = export_dir / f"{zone.zone_id}-lod.rad"
    tiles_dir = export_dir / "3dtiles"
    tileset_backup = export_dir / "tileset_baseline.json"

    return f"""#!/usr/bin/env bash
set -euo pipefail

export NODE_OPTIONS="${{NODE_OPTIONS:---max-old-space-size=65536}}"

WORKDIR="{workdir}"
EXPORT_DIR="{export_dir}"
VIEWER_ASSETS="{zone_assets}"
TILES_DIR="{tiles_dir}"
TRANSFORM_PY="{transform_script}"
mkdir -p "$EXPORT_DIR" "$TILES_DIR" "$VIEWER_ASSETS"

# 0. Resolution dynamique du PLY d'entree (Stage 5 refined -> Stage 4 latest -> point_cloud_{{steps-1}}.ply)
if [ -n "${{1:-}}" ]; then
  RAW_PLY="$1"
else
  RAW_PLY="$(python3 - <<'PY'
import json
from pathlib import Path

workdir = Path({str(workdir)!r})
candidates = [
    workdir / "05_difix_refine" / "refined_splat.json",
    workdir / "04_splats" / "latest_splat.json",
]
for meta in candidates:
    if meta.is_file():
        try:
            p = json.loads(meta.read_text(encoding="utf-8")).get("ply_path")
            if p and Path(p).is_file():
                print(p)
                raise SystemExit(0)
        except Exception:
            pass

fallback = workdir / "04_splats" / "ply" / "point_cloud_{final_step}.ply"
if fallback.is_file():
    print(fallback)
    raise SystemExit(0)

ply_dir = workdir / "04_splats" / "ply"
if ply_dir.is_dir():
    plys = sorted(ply_dir.glob("point_cloud_*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
    if plys:
        print(plys[0])
        raise SystemExit(0)

print({str(resolved_ply)!r})
PY
)"
fi

if [ ! -f "$RAW_PLY" ]; then
  echo "ERREUR: PLY source introuvable: $RAW_PLY" >&2
  exit 1
fi
echo ">>> Source PLY canonique (ENU Z-up): $RAW_PLY"

echo ">>> 1. Nettoyage multi-etapes (BBox corridor ceiling={ceiling_m}m + |xyz|<2046m + opacity>0.05 + SOR + --filter-nan)"
python3 "$TRANSFORM_PY" \\
  --mode prune_enu \\
  --input "$RAW_PLY" \\
  --output "{enu_bbox_ply}" \\
  --bbox -{half_extent:.1f} {half_extent:.1f} -{half_extent:.1f} {half_extent:.1f} -12.0 {ceiling_m:.1f} \\
  --min-opacity 0.05 \\
  --max-abs-coord 2046.0

ENU_STAGE="{enu_bbox_ply}"
if command -v 3dgsconverter >/dev/null 2>&1; then
  if 3dgsconverter --force -i "$ENU_STAGE" -o "{enu_sor_ply}" -f 3dgs --min_opacity 13 --sor_intensity 6 --keep_multicluster; then
    ENU_STAGE="{enu_sor_ply}"
  else
    echo "Warn: 3dgsconverter SOR a echoue; poursuite avec le PLY deja filtre par prune_enu."
  fi
fi

if command -v splat-transform >/dev/null 2>&1; then
  if splat-transform -w "$ENU_STAGE" --filter-nan "{enu_clean_ply}.tmp.ply"; then
    python3 "$TRANSFORM_PY" --mode stamp_enu_header --input "{enu_clean_ply}.tmp.ply" --output "{enu_clean_ply}"
    rm -f "{enu_clean_ply}.tmp.ply"
  else
    echo "Warn: splat-transform --filter-nan a echoue; poursuite directe sur $ENU_STAGE (deja filtre par prune_enu)."
    rm -f "{enu_clean_ply}.tmp.ply"
    python3 "$TRANSFORM_PY" --mode stamp_enu_header --input "$ENU_STAGE" --output "{enu_clean_ply}"
  fi
else
  python3 "$TRANSFORM_PY" --mode stamp_enu_header --input "$ENU_STAGE" --output "{enu_clean_ply}"
fi

echo ">>> 2. Branche A (Web Spark 2.4): ENU Z-up -> RUB Y-up (Rx -90 deg pos + quat + Wigner-D SH)"
python3 "$TRANSFORM_PY" \\
  --mode enu_to_rub \\
  --input "{enu_clean_ply}" \\
  --output "{rub_ply}"

echo ">>> 2b. Compression Niantic SPZ v3 (Spark 2.4 natif) + SOG v3 + glTF KHR_gaussian_splatting (.glb) sur RUB Y-up"
SPZ_OK=0
if command -v splat-transform >/dev/null 2>&1; then
  if splat-transform -w "{rub_ply}" --filter-nan --spz-version 3 "{spz_out}"; then
    SPZ_OK=1
  else
    echo "Warn: splat-transform SPZ a echoue; bascule sur ply_to_spz / 3dgsconverter."
  fi
  splat-transform -w "{rub_ply}" --filter-nan "{sog_out}" || timeout 180 splat-transform -w -g cpu "{rub_ply}" --filter-nan "{sog_out}" || true
  splat-transform -w "{rub_ply}" --filter-nan "{glb_out}" || true
fi
if [ "$SPZ_OK" -eq 0 ]; then
  if command -v ply_to_spz >/dev/null 2>&1; then
    ply_to_spz "{rub_ply}" "{spz_out}"
  elif command -v 3dgsconverter >/dev/null 2>&1; then
    3dgsconverter --force -i "{rub_ply}" -o "{spz_out}" -f spz
  else
    echo "Info: installez @playcanvas/splat-transform (Node 22+), nianticlabs/spz ou 3dgsconverter pour generer {spz_out}"
  fi
fi

echo ">>> 2c. Generation LoD Spark 2.4 chunked .RAD (bhatt-lod --quality --rad-chunked)"
BUILD_LOD_BIN=""
if command -v build-lod >/dev/null 2>&1; then
  BUILD_LOD_BIN="$(command -v build-lod)"
elif [ -x "/opt/spark/rust/build-lod/target/release/build-lod" ]; then
  BUILD_LOD_BIN="/opt/spark/rust/build-lod/target/release/build-lod"
fi

if [ -n "$BUILD_LOD_BIN" ]; then
  if [ -f "{spz_out}" ]; then
    "$BUILD_LOD_BIN" --quality --rad-chunked "{spz_out}"
  else
    ln -sfn "{rub_ply}" "$EXPORT_DIR/{zone.zone_id}.ply"
    "$BUILD_LOD_BIN" --quality --rad-chunked "$EXPORT_DIR/{zone.zone_id}.ply"
  fi
else
  echo "Info: build-lod (sparkjsdev/spark rust/build-lod) non trouve — le viewer chargera .spz avec LoD WebWorker."
fi

echo ">>> 2d. Synchronisation automatique des assets vers le viewer ($VIEWER_ASSETS)"
[ -f "{spz_out}" ] && cp -f "{spz_out}" "$VIEWER_ASSETS/{zone.zone_id}.spz"
[ -f "{rub_ply}" ] && cp -f "{rub_ply}" "$VIEWER_ASSETS/{zone.zone_id}_clean.ply"
[ -f "{sog_out}" ] && cp -f "{sog_out}" "$VIEWER_ASSETS/{zone.zone_id}.sog"
if [ -f "{rad_out}" ]; then
  cp -f "{rad_out}" "$VIEWER_ASSETS/"
  for chunk in "$EXPORT_DIR/{zone.zone_id}-lod-"*.radc; do
    [ -f "$chunk" ] && cp -f "$chunk" "$VIEWER_ASSETS/"
  done
fi

echo ">>> 3. Branche B (Cesium OGC 3D Tiles 1.1): Tuilage georeference sur ENU Z-up (PAS RUB!)"
if [ -f "$TILES_DIR/tileset.json" ]; then
  cp -f "$TILES_DIR/tileset.json" "{tileset_backup}"
fi
if command -v npx >/dev/null 2>&1; then
  if ! npx --yes 3dgs-ply-3dtiles-converter \\
    --coordinate "[{zone.origin_wgs84.lat},{zone.origin_wgs84.lon},{zone.origin_wgs84.alt}]" \\
    --no-open-inspector \\
    --memory-budget 8 \\
    "{enu_clean_ply}" \\
    "$TILES_DIR"; then
    echo "Warn: 3dgs-ply-3dtiles-converter a echoue (mode hors-ligne?); conservation du tileset.json 1.1 de base."
    [ -f "{tileset_backup}" ] && cp -f "{tileset_backup}" "$TILES_DIR/tileset.json"
  fi
else
  echo "Info: Node.js/npx introuvable; conservation du tileset.json 1.1 spec-valid dans $TILES_DIR"
fi
"""


def _sync_viewer_assets(zone: ZoneConfig, export_dir: Path, zone_assets: Path) -> list[str]:
    """Copy any existing Stage 6 web artifacts (.rad/.radc/.spz/.sog/_rub.ply) into viewer/assets/<zone_id>/."""
    synced: list[str] = []
    pairs = [
        (export_dir / f"{zone.zone_id}.spz", zone_assets / f"{zone.zone_id}.spz"),
        (export_dir / f"{zone.zone_id}_rub.ply", zone_assets / f"{zone.zone_id}_clean.ply"),
        (export_dir / f"{zone.zone_id}.sog", zone_assets / f"{zone.zone_id}.sog"),
        (export_dir / f"{zone.zone_id}-lod.rad", zone_assets / f"{zone.zone_id}-lod.rad"),
    ]
    for src, dst in pairs:
        if src.is_file():
            shutil.copy2(src, dst)
            synced.append(str(dst))
    for chunk in sorted(export_dir.glob(f"{zone.zone_id}-lod-*.radc")):
        dst = zone_assets / chunk.name
        shutil.copy2(chunk, dst)
        synced.append(str(dst))
    return synced


def run_export_tiles(
    zone: ZoneConfig,
    workdir: Path,
    *,
    viewer_dir: Path | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Generate OGC 3D Tiles 1.1 tileset, ENU->RUB transformer, UE 5.8 recipe, export script, and Spark 2.4 bundle."""
    export_dir = workdir / "06_export"
    tiles_dir = export_dir / "3dtiles"
    export_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir.mkdir(parents=True, exist_ok=True)

    resolved_viewer = viewer_dir or (Path(__file__).resolve().parent.parent.parent / "viewer")
    zone_assets = resolved_viewer / "assets" / zone.zone_id
    zone_assets.mkdir(parents=True, exist_ok=True)

    # Write standalone ENU pruner & ENU->RUB (Rx -90 deg + Wigner-D SH) transformer
    transform_script = export_dir / "transform_enu_to_rub_ply.py"
    transform_script.write_text(TRANSFORM_ENU_TO_RUB_SCRIPT, encoding="utf-8")
    transform_script.chmod(0o755)

    # Spec-valid OGC 3D Tiles 1.1 baseline tileset (overwritten with hierarchical multi-LOD tiles by converter on --live)
    tileset = build_cesium_tileset_json(zone)
    tileset_path = tiles_dir / "tileset.json"
    tileset_path.write_text(json.dumps(tileset, indent=2, ensure_ascii=False), encoding="utf-8")

    export_script = export_dir / "convert_and_package.sh"
    export_script.write_text(
        _build_export_script(zone, workdir, export_dir, zone_assets, transform_script),
        encoding="utf-8",
    )
    export_script.chmod(0o755)

    # Sync OSM 3D massing & geo anchor into viewer/assets/<zone_id>/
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
        "coordinate_frame": "rub_y_up",
        "corridor_length_m": zone.corridor_length_m,
        "corridor_width_m": zone.corridor_width_m,
        "origin_wgs84": asdict(zone.origin_wgs84),
        "rad_lod_url": f"./assets/{zone.zone_id}/{zone.zone_id}-lod.rad",
        "spz_url": f"./assets/{zone.zone_id}/{zone.zone_id}.spz",
        "splat_url": f"./assets/{zone.zone_id}/{zone.zone_id}.spz",
        "sog_url": f"./assets/{zone.zone_id}/{zone.zone_id}.sog",
        "fallback_ply_url": f"./assets/{zone.zone_id}/{zone.zone_id}_clean.ply",
        "osm_massing_obj_url": f"./assets/{zone.zone_id}/massing_enu.obj",
        "geo_anchor_url": f"./assets/{zone.zone_id}/geo_anchor.json",
        "camera_presets": [asdict(p) for p in zone.camera_presets],
        "landmarks": [asdict(lm) for lm in zone.landmarks],
    }
    manifest_path = zone_assets / "scene_manifest.json"
    manifest_path.write_text(json.dumps(viewer_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Branch C: Unreal Engine 5.5–5.8+ Cinema Recipe
    ue5_recipe = {
        "engine": "Unreal Engine 5.5 – 5.8+ (UE 5.9 Preview experimental native Gaussian Splat Asset plugin)",
        "coordinate_frame": "enu_z_up",
        "recommended_plugins": [
            {
                "name": "Cesium for Unreal v2.x",
                "license": "Apache-2.0",
                "min_ue_version": "5.5+",
                "best_for": "Native KHR_gaussian_splatting + SPZ hierarchical 3D Tiles streaming georeferenced to Casablanca WGS84",
                "input_uri": str(tileset_path),
            },
            {
                "name": "XGRIDS LCC Plugin for UE",
                "license": "Free + Pro",
                "min_ue_version": "5.5+",
                "best_for": "PLY/SPZ/SOG/LCC2 billion-scale LoD streaming, dynamic relighting, Cesium & nDisplay cinema",
                "input_uri": str(export_dir / f"{zone.zone_id}_enu_clean.ply"),
            },
            {
                "name": "Volinga Plugin 0.11+",
                "license": "Commercial",
                "min_ue_version": "5.5+",
                "best_for": "ACES HDR final-pixel production, PBR normals, and Lumen dynamic light/shadow proxy-mesh relighting",
                "input_uri": str(export_dir / f"{zone.zone_id}_enu_clean.ply"),
            },
            {
                "name": "XVERSE 3D-GS (XScene)",
                "license": "Apache-2.0 (Free)",
                "min_ue_version": "5.4+",
                "best_for": "Open-source hybrid UE5 prototyping and Niagara VFX experiments",
                "input_uri": str(export_dir / f"{zone.zone_id}_enu_clean.ply"),
            },
        ],
        "cesium_georeference_origin": asdict(zone.origin_wgs84),
        "input_asset": str(export_dir / f"{zone.zone_id}_enu_clean.ply"),
        "tileset_uri": str(tileset_path),
        "gltf_asset": str(export_dir / f"{zone.zone_id}.glb"),
        "proxy_mesh_for_lumen_shadows": str(osm_obj),
        "stitching_next_block_tool": "splatreg (pip install splatreg) for Sim(3) multi-boulevard fusion",
    }
    (export_dir / "ue5_import_recipe.json").write_text(
        json.dumps(ue5_recipe, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    executed = False
    if not dry_run:
        subprocess.run(["bash", str(export_script)], check=True)
        executed = True

    synced_assets = _sync_viewer_assets(zone, export_dir, zone_assets)
    resolved_ply, resolved_frame = resolve_input_ply(zone, workdir)

    report = {
        "stage": "s06_export_tiles",
        "dry_run": dry_run,
        "executed": executed,
        "resolved_input_ply": str(resolved_ply),
        "resolved_input_frame": resolved_frame,
        "transform_script": str(transform_script),
        "tileset_json": str(tileset_path),
        "export_script": str(export_script),
        "viewer_manifest": str(manifest_path),
        "viewer_assets_synced": synced_assets,
        "ue5_recipe": str(export_dir / "ue5_import_recipe.json"),
    }
    (export_dir / "export_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
