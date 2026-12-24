"""Geospatial mathematics (WGS84 <-> ECEF <-> ENU), Sim(3) alignment, COLMAP sparse transforms, and OSM 3D massing."""

from __future__ import annotations

import itertools
import json
import math
import random
import shutil
import struct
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

# Approximate EGM2008 geoid undulation N (ellipsoidal_h = orthometric_msl_H + N)
# for Casablanca / Maarif (33.586N, -7.632W), in meters.
CASABLANCA_EGM2008_GEOID_N_M = 43.3


def msl_to_ellipsoidal_wgs84(
    alt_msl_m: float,
    geoid_undulation_m: float = CASABLANCA_EGM2008_GEOID_N_M,
) -> float:
    """Convert orthometric MSL height (meters) to WGS84 ellipsoidal height using EGM2008 N."""
    return float(alt_msl_m) + float(geoid_undulation_m)


def ellipsoidal_to_msl_wgs84(
    alt_ellipsoidal_m: float,
    geoid_undulation_m: float = CASABLANCA_EGM2008_GEOID_N_M,
) -> float:
    """Convert WGS84 ellipsoidal height (meters) to orthometric MSL height using EGM2008 N."""
    return float(alt_ellipsoidal_m) - float(geoid_undulation_m)


def wgs84_to_ecef(
    lat_deg: float,
    lon_deg: float,
    alt_m: float = 0.0,
    *,
    alt_is_msl: bool = False,
    geoid_undulation_m: float = CASABLANCA_EGM2008_GEOID_N_M,
) -> tuple[float, float, float]:
    """Convert geodetic WGS84 (lat, lon, alt) to Earth-Centered Earth-Fixed (X, Y, Z) in meters."""
    h_ellip = msl_to_ellipsoidal_wgs84(alt_m, geoid_undulation_m) if alt_is_msl else alt_m
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)

    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (n + h_ellip) * cos_lat * cos_lon
    y = (n + h_ellip) * cos_lat * sin_lon
    z = (n * (1.0 - WGS84_E2) + h_ellip) * sin_lat
    return (x, y, z)


def wgs84_to_enu(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    origin: GeoOrigin,
    *,
    alt_is_msl: bool = False,
    geoid_undulation_m: float = CASABLANCA_EGM2008_GEOID_N_M,
) -> tuple[float, float, float]:
    """Convert WGS84 coordinates into local metric East-North-Up (meters) relative to origin."""
    x, y, z = wgs84_to_ecef(
        lat_deg, lon_deg, alt_m, alt_is_msl=alt_is_msl, geoid_undulation_m=geoid_undulation_m
    )
    x0, y0, z0 = wgs84_to_ecef(
        origin.lat, origin.lon, origin.alt, alt_is_msl=alt_is_msl, geoid_undulation_m=geoid_undulation_m
    )
    dx, dy, dz = x - x0, y - y0, z - z0

    lat0 = math.radians(origin.lat)
    lon0 = math.radians(origin.lon)
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)

    east = -sin_lon * dx + cos_lon * dy
    north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz
    return (east, north, up)


def enu_to_ecef_matrix_column_major(
    origin: GeoOrigin,
    *,
    alt_is_msl: bool = False,
    geoid_undulation_m: float = CASABLANCA_EGM2008_GEOID_N_M,
) -> list[float]:
    """Return the 16-element column-major 4x4 ENU->ECEF matrix required by OGC 3D Tiles / Cesium."""
    x0, y0, z0 = wgs84_to_ecef(
        origin.lat, origin.lon, origin.alt, alt_is_msl=alt_is_msl, geoid_undulation_m=geoid_undulation_m
    )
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
    *,
    ransac: bool = False,
    inlier_threshold_m: float = 2.0,
    max_iterations: int = 500,
    seed: int = 42,
) -> Sim3Transform:
    """Compute optimal Sim(3) similarity transform (s, R, t) mapping src_points -> dst_points.

    Uses Horn's quaternion/polar formulation via pure-Python 3x3 eigendecomposition so it runs
    even on minimal environments without NumPy, while maintaining exact double precision.
    When ``ransac=True`` and ``len(src_points) >= 4``, performs robust outlier rejection
    before refitting on the consensus inlier set.
    """
    if ransac and len(src_points) >= 4:
        tf, _ = estimate_sim3_ransac(
            src_points,
            dst_points,
            inlier_threshold_m=inlier_threshold_m,
            max_iterations=max_iterations,
            seed=seed,
        )
        return tf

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


def estimate_sim3_ransac(
    src_points: list[tuple[float, float, float]],
    dst_points: list[tuple[float, float, float]],
    *,
    inlier_threshold_m: float = 2.0,
    max_iterations: int = 500,
    seed: int = 42,
) -> tuple[Sim3Transform, list[int]]:
    """Robust RANSAC Sim(3) estimator returning (refitted_transform, inlier_indices).

    Uses exhaustive 3-point minimal subsets when C(n, 3) <= max_iterations (exact for small
    GCP sets up to n=15), and deterministic random sampling for larger GPS anchor clouds.
    """
    n = len(src_points)
    if n < 3 or n != len(dst_points):
        raise ValueError("Need at least 3 corresponding 3D points for RANSAC Sim(3) alignment.")
    if n == 3:
        return estimate_sim3_umeyama(src_points, dst_points), [0, 1, 2]

    total_triplets = math.comb(n, 3)
    if total_triplets <= max_iterations:
        triplets = list(itertools.combinations(range(n), 3))
    else:
        rng = random.Random(seed)
        triplets = [tuple(rng.sample(range(n), 3)) for _ in range(max_iterations)]

    thresh_sq = inlier_threshold_m * inlier_threshold_m
    best_inliers: list[int] = []
    best_sse = float("inf")

    for i0, i1, i2 in triplets:
        sub_s = [src_points[i0], src_points[i1], src_points[i2]]
        sub_d = [dst_points[i0], dst_points[i1], dst_points[i2]]
        try:
            cand = estimate_sim3_umeyama(sub_s, sub_d)
        except ValueError:
            continue
        if cand.scale <= 0.0 or not math.isfinite(cand.scale):
            continue

        inliers: list[int] = []
        sse = 0.0
        for idx, (sp, dp) in enumerate(zip(src_points, dst_points)):
            pred = cand.apply(sp)
            err_sq = (pred[0] - dp[0]) ** 2 + (pred[1] - dp[1]) ** 2 + (pred[2] - dp[2]) ** 2
            if err_sq <= thresh_sq:
                inliers.append(idx)
                sse += err_sq

        if len(inliers) > len(best_inliers) or (
            len(inliers) == len(best_inliers) and sse < best_sse
        ):
            best_inliers = inliers
            best_sse = sse

    if len(best_inliers) < 3:
        # Fallback to full-set Umeyama if threshold was too tight for all triplets
        return estimate_sim3_umeyama(src_points, dst_points), list(range(n))

    inlier_src = [src_points[i] for i in best_inliers]
    inlier_dst = [dst_points[i] for i in best_inliers]
    refined = estimate_sim3_umeyama(inlier_src, inlier_dst)
    return refined, best_inliers


def _qvec_to_rotmat(qvec: tuple[float, float, float, float]) -> list[list[float]]:
    """Convert COLMAP Hamilton quaternion (qw, qx, qy, qz) to 3x3 rotation matrix."""
    qw, qx, qy, qz = qvec
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return [
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
        [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
        [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
    ]


def _rotmat_to_qvec(r: list[list[float]]) -> tuple[float, float, float, float]:
    """Convert 3x3 proper rotation matrix to COLMAP unit quaternion (qw, qx, qy, qz)."""
    r00, r01, r02 = r[0]
    r10, r11, r12 = r[1]
    r20, r21, r22 = r[2]
    trace = r00 + r11 + r22
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (r21 - r12) / s
        qy = (r02 - r20) / s
        qz = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = 2.0 * math.sqrt(1.0 + r00 - r11 - r22)
        qw = (r21 - r12) / s
        qx = 0.25 * s
        qy = (r01 + r10) / s
        qz = (r02 + r20) / s
    elif r11 > r22:
        s = 2.0 * math.sqrt(1.0 + r11 - r00 - r22)
        qw = (r02 - r20) / s
        qx = (r01 + r10) / s
        qy = 0.25 * s
        qz = (r12 + r21) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r22 - r00 - r11)
        qw = (r10 - r01) / s
        qx = (r02 + r20) / s
        qy = (r12 + r21) / s
        qz = 0.25 * s
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    return (qw, qx, qy, qz)


def _transform_colmap_extrinsics(
    qvec: tuple[float, float, float, float],
    tvec: tuple[float, float, float],
    sim3: Sim3Transform,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float]]:
    """Transform COLMAP world-to-camera (qvec, tvec) under world Sim(3): X' = s * R @ X + t.

    Derives R'_cw = R_cw @ R^T and t'_cw = s * t_cw - R'_cw @ t so that the new
    camera center C'_w = -(R'_cw)^T t'_cw equals s * R @ C_w + t identically.
    """
    r_cw = _qvec_to_rotmat(qvec)
    r_new = _mat3_mul(r_cw, _mat3_t(sim3.rotation))
    tx, ty, tz = sim3.translation
    s = sim3.scale
    t_new = (
        s * tvec[0] - (r_new[0][0] * tx + r_new[0][1] * ty + r_new[0][2] * tz),
        s * tvec[1] - (r_new[1][0] * tx + r_new[1][1] * ty + r_new[1][2] * tz),
        s * tvec[2] - (r_new[2][0] * tx + r_new[2][1] * ty + r_new[2][2] * tz),
    )
    return _rotmat_to_qvec(r_new), t_new


def apply_sim3_to_colmap_sparse(
    sparse_dir: Path,
    sim3: Sim3Transform,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Apply a metric Sim(3) transform directly to a COLMAP sparse model (.bin or .txt).

    When ``pycolmap`` is available (GPU VM / COLMAP 4.x), uses ``pycolmap.Reconstruction.transform``
    so COLMAP 4.2+ ``frames.bin`` and ``rigs.bin`` stay atomically synchronized with ``images.bin``
    and ``points3D.bin``. Otherwise falls back to exact pure-Python binary/text rewriting and
    removes any stale COLMAP 4.x ``frames.bin``/``rigs.bin`` sidecars that would desync poses.
    """
    src = Path(sparse_dir)
    dst = Path(output_dir) if output_dir is not None else src
    dst.mkdir(parents=True, exist_ok=True)

    is_bin = (src / "images.bin").is_file() and (src / "points3D.bin").is_file()
    is_txt = (src / "images.txt").is_file() and (src / "points3D.txt").is_file()
    if not is_bin and not is_txt:
        raise FileNotFoundError(
            f"No COLMAP sparse model (.bin or .txt) found in {src}"
        )

    # Prefer native COLMAP 4.x pycolmap.Reconstruction.transform when installed so frames.bin/rigs.bin stay aligned
    try:
        import numpy as np  # type: ignore
        import pycolmap  # type: ignore

        rec = pycolmap.Reconstruction(str(src))
        mat34 = np.asarray(sim3.to_matrix_4x4(), dtype=np.float64)[:3, :4]
        rec.transform(pycolmap.Sim3d(mat34))
        if is_bin:
            rec.write_binary(str(dst))
            fmt = "bin_pycolmap"
        else:
            rec.write_text(str(dst))
            fmt = "txt_pycolmap"
        return {
            "format": fmt,
            "source_dir": str(src),
            "output_dir": str(dst),
            "images_transformed": int(rec.num_reg_images()),
            "points3d_transformed": int(rec.num_points3D()),
            "scale": sim3.scale,
            "coordinate_frame": "enu_z_up",
        }
    except ImportError:
        pass

    images_transformed = 0
    points_transformed = 0

    if is_bin:
        if (src / "cameras.bin").is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src / "cameras.bin", dst / "cameras.bin")
        # Remove stale COLMAP 4.x frames.bin/rigs.bin when rewriting legacy images.bin without pycolmap
        for sidecar in ("frames.bin", "rigs.bin"):
            sc_path = dst / sidecar
            if sc_path.is_file():
                sc_path.unlink()

        # 1. Transform images.bin
        raw_img = (src / "images.bin").read_bytes()
        offset = 0
        (num_images,) = struct.unpack_from("<Q", raw_img, offset)
        offset += 8
        out_img = bytearray(struct.pack("<Q", num_images))
        for _ in range(num_images):
            image_id, qw, qx, qy, qz, tx, ty, tz, cam_id = struct.unpack_from("<I4d3dI", raw_img, offset)
            offset += 64
            name_end = raw_img.index(b"\x00", offset)
            name_bytes = raw_img[offset : name_end + 1]
            offset = name_end + 1
            (num_pts2d,) = struct.unpack_from("<Q", raw_img, offset)
            offset += 8
            pts2d_bytes_len = num_pts2d * 24  # double x, double y, int64 point3D_id
            pts2d_blob = raw_img[offset : offset + pts2d_bytes_len]
            offset += pts2d_bytes_len

            q_new, t_new = _transform_colmap_extrinsics((qw, qx, qy, qz), (tx, ty, tz), sim3)
            out_img.extend(
                struct.pack(
                    "<I4d3dI",
                    image_id,
                    q_new[0], q_new[1], q_new[2], q_new[3],
                    t_new[0], t_new[1], t_new[2],
                    cam_id,
                )
            )
            out_img.extend(name_bytes)
            out_img.extend(struct.pack("<Q", num_pts2d))
            out_img.extend(pts2d_blob)
            images_transformed += 1
        (dst / "images.bin").write_bytes(bytes(out_img))

        # 2. Transform points3D.bin
        raw_pts = (src / "points3D.bin").read_bytes()
        offset = 0
        (num_pts3d,) = struct.unpack_from("<Q", raw_pts, offset)
        offset += 8
        out_pts = bytearray(struct.pack("<Q", num_pts3d))
        for _ in range(num_pts3d):
            pt_id, px, py, pz, r_c, g_c, b_c, err, track_len = struct.unpack_from(
                "<Q3d3BdQ", raw_pts, offset
            )
            offset += 51
            track_bytes_len = track_len * 8  # uint32 image_id, uint32 point2D_idx
            track_blob = raw_pts[offset : offset + track_bytes_len]
            offset += track_bytes_len

            nx, ny, nz = sim3.apply((px, py, pz))
            out_pts.extend(
                struct.pack("<Q3d3BdQ", pt_id, nx, ny, nz, r_c, g_c, b_c, err, track_len)
            )
            out_pts.extend(track_blob)
            points_transformed += 1
        (dst / "points3D.bin").write_bytes(bytes(out_pts))
        fmt = "bin"
    else:
        if (src / "cameras.txt").is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src / "cameras.txt", dst / "cameras.txt")
        for sidecar in ("frames.txt", "rigs.txt"):
            sc_path = dst / sidecar
            if sc_path.is_file():
                sc_path.unlink()

        # 1. Transform images.txt (header lines alternate with 2D-point lines)
        img_lines = (src / "images.txt").read_text(encoding="utf-8").splitlines()
        out_img_lines: list[str] = []
        expect_points_line = False
        for line in img_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                out_img_lines.append(line)
                continue
            if expect_points_line:
                out_img_lines.append(line)
                expect_points_line = False
                continue
            parts = stripped.split(maxsplit=9)
            image_id = parts[0]
            qvec = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            tvec = (float(parts[5]), float(parts[6]), float(parts[7]))
            cam_id = parts[8]
            name = parts[9]
            q_new, t_new = _transform_colmap_extrinsics(qvec, tvec, sim3)
            out_img_lines.append(
                f"{image_id} {q_new[0]:.12g} {q_new[1]:.12g} {q_new[2]:.12g} {q_new[3]:.12g} "
                f"{t_new[0]:.12g} {t_new[1]:.12g} {t_new[2]:.12g} {cam_id} {name}"
            )
            images_transformed += 1
            expect_points_line = True
        (dst / "images.txt").write_text("\n".join(out_img_lines) + "\n", encoding="utf-8")

        # 2. Transform points3D.txt
        pt_lines = (src / "points3D.txt").read_text(encoding="utf-8").splitlines()
        out_pt_lines: list[str] = []
        for line in pt_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                out_pt_lines.append(line)
                continue
            parts = stripped.split()
            pt_id = parts[0]
            nx, ny, nz = sim3.apply((float(parts[1]), float(parts[2]), float(parts[3])))
            rest = " ".join(parts[4:])
            out_pt_lines.append(f"{pt_id} {nx:.12g} {ny:.12g} {nz:.12g} {rest}")
            points_transformed += 1
        (dst / "points3D.txt").write_text("\n".join(out_pt_lines) + "\n", encoding="utf-8")
        fmt = "txt"

    return {
        "format": fmt,
        "source_dir": str(src),
        "output_dir": str(dst),
        "images_transformed": images_transformed,
        "points3d_transformed": points_transformed,
        "scale": sim3.scale,
        "coordinate_frame": "enu_z_up",
    }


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
        headers={"User-Agent": "Casa3D-Pipeline/1.1 (https://github.com/mirilias/casa3d-casablanca; Casablanca 3DGS Research)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _estimate_height_from_tags(tags: dict[str, Any]) -> float:
    raw_h = tags.get("height")
    if raw_h:
        cleaned = str(raw_h).lower().replace(",", ".").split(";")[0].strip()
        is_feet = cleaned.endswith("ft") or cleaned.endswith("'")
        cleaned = cleaned.replace("ft", "").replace("'", "").replace("m", "").strip()
        try:
            val = float(cleaned)
            if is_feet:
                val *= 0.3048
            return max(3.0, val)
        except ValueError:
            pass
    raw_lvl = tags.get("building:levels")
    if raw_lvl:
        try:
            return max(3.5, float(str(raw_lvl).replace(",", ".").split(";")[0].strip()) * 3.4)
        except ValueError:
            pass
    return 18.0


def _stitch_osm_rings(segments: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    """Stitch ordered OSM way coordinate lists belonging to a multipolygon into open rings."""
    rings: list[list[tuple[float, float]]] = []
    open_segs: list[list[tuple[float, float]]] = []

    for seg in segments:
        if len(seg) < 2:
            continue
        if seg[0] == seg[-1]:
            if len(seg) >= 4:
                rings.append(seg[:-1])
        else:
            open_segs.append(list(seg))

    while open_segs:
        chain = open_segs.pop(0)
        progressed = True
        while progressed and chain[0] != chain[-1]:
            progressed = False
            for idx, cand in enumerate(open_segs):
                if cand[0] == chain[-1]:
                    chain.extend(cand[1:])
                    open_segs.pop(idx)
                    progressed = True
                    break
                if cand[-1] == chain[-1]:
                    chain.extend(reversed(cand[:-1]))
                    open_segs.pop(idx)
                    progressed = True
                    break
                if cand[-1] == chain[0]:
                    chain = cand[:-1] + chain
                    open_segs.pop(idx)
                    progressed = True
                    break
                if cand[0] == chain[0]:
                    chain = list(reversed(cand[1:])) + chain
                    open_segs.pop(idx)
                    progressed = True
                    break
        open_ring = chain[:-1] if chain[0] == chain[-1] else chain
        if len(open_ring) >= 3:
            rings.append(open_ring)
    return rings


def build_massing_from_osm_or_landmarks(
    zone: ZoneConfig,
    overpass_data: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert Overpass buildings (ways + multipolygon relations) or curated landmarks into GeoJSON + ENU."""
    features: list[dict[str, Any]] = []
    enu_buildings: list[dict[str, Any]] = []

    if overpass_data and overpass_data.get("elements"):
        elements = overpass_data["elements"]
        nodes = {
            el["id"]: (el["lat"], el["lon"])
            for el in elements
            if el.get("type") == "node"
        }
        ways_by_id: dict[int, list[tuple[float, float]]] = {}
        for el in elements:
            if el.get("type") == "way":
                coords = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
                if len(coords) >= 2:
                    ways_by_id[el["id"]] = coords

        def _append_building_ring(
            osm_id: str,
            tags: dict[str, Any],
            open_coords: list[tuple[float, float]],
            inner_rings_wgs: list[list[list[float]]] | None = None,
        ) -> None:
            if len(open_coords) < 3:
                return
            h = _estimate_height_from_tags(tags)
            outer_wgs = [[lon, lat] for lat, lon in open_coords]
            outer_wgs.append(outer_wgs[0])
            coords_geojson = [outer_wgs] + (inner_rings_wgs or [])
            ring_enu = [
                wgs84_to_enu(lat, lon, zone.origin_wgs84.alt, zone.origin_wgs84)
                for lat, lon in open_coords
            ]
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "osm_id": osm_id,
                        "name": tags.get("name", ""),
                        "height_m": h,
                        "kind": "building",
                    },
                    "geometry": {"type": "Polygon", "coordinates": coords_geojson},
                }
            )
            enu_buildings.append(
                {
                    "id": osm_id,
                    "name": tags.get("name", ""),
                    "height_m": h,
                    "polygon_enu": [(p[0], p[1]) for p in ring_enu],
                }
            )

        for el in elements:
            el_type = el.get("type")
            tags = el.get("tags", {})
            if el_type == "way":
                coords = ways_by_id.get(el["id"], [])
                if len(coords) < 2:
                    continue
                if "building" in tags:
                    open_coords = coords[:-1] if coords[0] == coords[-1] else coords
                    _append_building_ring(f"osm_{el['id']}", tags, open_coords)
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
            elif el_type == "relation" and "building" in tags:
                members = el.get("members", [])
                outer_segs: list[list[tuple[float, float]]] = []
                inner_segs: list[list[tuple[float, float]]] = []
                for m in members:
                    if m.get("type") != "way":
                        continue
                    w_coords = ways_by_id.get(m.get("ref"))
                    if not w_coords:
                        continue
                    role = (m.get("role") or "").strip().lower()
                    if role == "inner":
                        inner_segs.append(w_coords)
                    else:
                        outer_segs.append(w_coords)
                outer_rings = _stitch_osm_rings(outer_segs)
                inner_rings = _stitch_osm_rings(inner_segs)
                inner_wgs = [
                    [[lon, lat] for lat, lon in r] + [[r[0][1], r[0][0]]]
                    for r in inner_rings
                ]
                for r_idx, outer in enumerate(outer_rings):
                    suffix = "" if r_idx == 0 else f"_{r_idx}"
                    _append_building_ring(
                        f"osm_rel_{el['id']}{suffix}",
                        tags,
                        outer,
                        inner_rings_wgs=inner_wgs if r_idx == 0 else None,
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
