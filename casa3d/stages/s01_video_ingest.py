"""Stage 1: 4K YouTube HDR-safe video harvesting, Mapillary/Wikimedia HD stills, and weighted sharpness QA filtering."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import urllib.parse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps, ImageStat

from casa3d.config import ZoneConfig

NORMALIZED_SHARPNESS_MAX_W = 1920


@dataclass
class FrameScore:
    path: str
    camera_group: str
    modality: str
    sharpness: float
    mean_luma: float
    clipped_ratio: float
    keep: bool
    is_static_duplicate: bool = False
    motion_mad: float | None = None
    shot_index: int = 0


def build_mapillary_v4_query_url(zone: ZoneConfig) -> str:
    """Build Mapillary Graph API v4 bbox query URL with is_pano=false, min_megapixels, altitude, and sequence."""
    b = zone.bbox_wgs84
    params = urllib.parse.urlencode(
        {
            "bbox": f"{b.west},{b.south},{b.east},{b.north}",
            "is_pano": "false",
            "min_megapixels": f"{zone.pipeline.mapillary_min_megapixels:.1f}",
            "fields": (
                "id,captured_at,compass_angle,geometry,altitude,sequence,"
                "camera_type,make,model,quality_score,thumb_2048_url,thumb_original_url"
            ),
            "limit": "2000",
        }
    )
    return f"https://graph.mapillary.com/images?{params}"


def build_wikimedia_geosearch_url(zone: ZoneConfig, radius_m: int = 450) -> str:
    """Build keyless Wikimedia Commons GeoSearch API URL for high-res DSLR architectural stills."""
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "generator": "geosearch",
            "ggsnamespace": "6",
            "ggscoord": f"{zone.origin_wgs84.lat}|{zone.origin_wgs84.lon}",
            "ggsradius": str(min(10000, max(100, radius_m))),
            "ggslimit": "100",
            "prop": "imageinfo|coordinates",
            "iiprop": "url|size|mime",
        }
    )
    return f"https://commons.wikimedia.org/w/api.php?{params}"


def build_kartaview_v2_query_url(zone: ZoneConfig, radius_m: int = 500) -> str:
    """Build keyless KartaView API v2.0 query URL for perspective (PLANE) street-level imagery."""
    b = zone.bbox_wgs84
    params = urllib.parse.urlencode(
        {
            "lat": f"{zone.origin_wgs84.lat:.6f}",
            "lng": f"{zone.origin_wgs84.lon:.6f}",
            "zoomLevel": "16",
            "radius": str(min(500, max(50, radius_m))),
            "nwLat": f"{b.north:.6f}",
            "nwLng": f"{b.west:.6f}",
            "seLat": f"{b.south:.6f}",
            "seLng": f"{b.east:.6f}",
            "projection": "PLANE",
            "join": "sequence",
            "orderBy": "id",
            "orderDirection": "desc",
        }
    )
    return f"https://api.kartaview.org/2.0/photo/?{params}"


STILLS_HARVESTER_SCRIPT = '''#!/usr/bin/env python3
"""Harvest high-resolution zero-video-compression stills from Mapillary API v4 & Wikimedia Commons.

Injects razor-sharp perspective architectural photos (clamped to max-width, EXIF-transposed)
plus WGS84 & Casablanca local ENU GPS priors alongside 4K YouTube frames.
Set MAPILLARY_TOKEN in your environment to enable Mapillary API v4 downloads (free at mapillary.com/developer).
"""
import argparse
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

WIKIMEDIA_UA = (
    "Casa3D-Pipeline/1.1 "
    "(https://github.com/mirilias/casa3d-casablanca; contact: research@casa3d.local) "
    "Python-urllib/3"
)


def wgs84_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> tuple[float, float, float]:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    return (
        (n + alt_m) * cos_lat * cos_lon,
        (n + alt_m) * cos_lat * sin_lon,
        (n * (1.0 - WGS84_E2) + alt_m) * sin_lat,
    )


def wgs84_to_enu(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    origin_lat: float,
    origin_lon: float,
    origin_alt: float,
) -> tuple[float, float, float]:
    x, y, z = wgs84_to_ecef(lat_deg, lon_deg, alt_m)
    x0, y0, z0 = wgs84_to_ecef(origin_lat, origin_lon, origin_alt)
    dx, dy, dz = x - x0, y - y0, z - z0
    lat0 = math.radians(origin_lat)
    lon0 = math.radians(origin_lon)
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)
    east = -sin_lon * dx + cos_lon * dy
    north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz
    return (east, north, up)


def fetch_json(url: str, headers: dict | None = None) -> dict:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": WIKIMEDIA_UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_and_clamp(url: str, dst: Path, max_width: int) -> bool:
    if dst.exists():
        return True
    req = urllib.request.Request(url, headers={"User-Agent": WIKIMEDIA_UA})
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = resp.read()
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_bytes(raw)
    try:
        with Image.open(tmp) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            w, h = im.size
            if w > max_width or h > max_width:
                im.thumbnail((max_width, max_width), Image.Resampling.LANCZOS)
                if dst.suffix.lower() == ".png":
                    im.save(dst, format="PNG", optimize=True)
                else:
                    im.convert("RGB").save(dst, format="JPEG", quality=95, subsampling=0)
            else:
                tmp.replace(dst)
                return True
    except Exception:
        tmp.unlink(missing_ok=True)
        return False
    tmp.unlink(missing_ok=True)
    return True


def _safe_slug(val: str, limit: int = 12) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", str(val))
    return (cleaned or "misc")[:limit]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frames-raw", required=True)
    p.add_argument("--mapillary-url", required=True)
    p.add_argument("--wikimedia-url", required=True)
    p.add_argument("--kartaview-url", default="")
    p.add_argument("--gps-out", required=True)
    p.add_argument("--gps-enu-out", default="")
    p.add_argument("--origin-lat", type=float, default=33.58658)
    p.add_argument("--origin-lon", type=float, default=-7.63221)
    p.add_argument("--origin-alt", type=float, default=52.0)
    p.add_argument("--max-width", type=int, default=3840)
    p.add_argument("--max-stills", type=int, default=250)
    args = p.parse_args()

    raw_root = Path(args.frames_raw)
    gps_wgs_lines: list[str] = []
    gps_enu_lines: list[str] = []

    def record_gps(rel_path: str, lat: float, lon: float, alt: float) -> None:
        gps_wgs_lines.append(f"{rel_path} {lat:.7f} {lon:.7f} {alt:.3f}")
        e, n, u = wgs84_to_enu(lat, lon, alt, args.origin_lat, args.origin_lon, args.origin_alt)
        gps_enu_lines.append(f"{rel_path} {e:.4f} {n:.4f} {u:.4f}")

    # 1. Mapillary API v4 (requires free MAPILLARY_TOKEN; perspective-only, grouped by sequence)
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if token:
        try:
            data = fetch_json(
                args.mapillary_url,
                headers={"Authorization": f"OAuth {token}", "User-Agent": WIKIMEDIA_UA},
            )
            saved_mly = 0
            for item in data.get("data", [])[: args.max_stills]:
                cam_type = str(item.get("camera_type") or "").lower()
                if cam_type in {"spherical", "equirectangular"} or item.get("is_pano") is True:
                    continue
                img_url = item.get("thumb_original_url") or item.get("thumb_2048_url")
                if not img_url:
                    continue
                seq_raw = item.get("sequence") or item.get("sequence_id") or "default"
                folder_name = f"cam_stills_mapillary_{_safe_slug(seq_raw)}"
                mly_dir = raw_root / folder_name
                mly_dir.mkdir(parents=True, exist_ok=True)
                fname = f"mly_{item['id']}.jpg"
                if not download_and_clamp(img_url, mly_dir / fname, args.max_width):
                    continue
                saved_mly += 1
                coords = (item.get("geometry") or {}).get("coordinates")
                if coords and len(coords) >= 2:
                    raw_alt = item.get("altitude")
                    alt = float(raw_alt) if raw_alt is not None else args.origin_alt
                    record_gps(f"{folder_name}/{fname}", float(coords[1]), float(coords[0]), alt)
            print(f"[Mapillary] Downloaded {saved_mly} HD perspective street stills (grouped by sequence).")
        except Exception as exc:
            print(f"[Mapillary] Skipped ({exc})")
    else:
        print("[Mapillary] Set MAPILLARY_TOKEN to also pull HD geotagged street stills (optional).")

    # 2. Wikimedia Commons (free, keyless DSLR architectural stills, clamped to max_width)
    wm_dir = raw_root / "cam_stills_wikimedia"
    wm_dir.mkdir(parents=True, exist_ok=True)
    try:
        wm = fetch_json(args.wikimedia_url)
        pages = (wm.get("query") or {}).get("pages") or {}
        saved_wm = 0
        for pid, page in pages.items():
            title_lower = str(page.get("title") or "").lower()
            if any(tok in title_lower for tok in ("night", "nuit", "interior", "interieur", "logo", "map", "plan")):
                continue
            info_list = page.get("imageinfo") or []
            if not info_list:
                continue
            info = info_list[0]
            if info.get("mime") not in {"image/jpeg", "image/png"}:
                continue
            if int(info.get("width", 0)) < 1600:
                continue
            ext = ".png" if info.get("mime") == "image/png" else ".jpg"
            fname = f"wm_{pid}{ext}"
            if download_and_clamp(info["url"], wm_dir / fname, args.max_width):
                saved_wm += 1
                coords = (page.get("coordinates") or [None])[0]
                if coords:
                    record_gps(
                        f"cam_stills_wikimedia/{fname}",
                        float(coords["lat"]),
                        float(coords["lon"]),
                        args.origin_alt,
                    )
            time.sleep(0.15)
        print(f"[Wikimedia] Downloaded {saved_wm} high-res DSLR stills (>=1600px, clamped <={args.max_width}px).")
    except Exception as exc:
        print(f"[Wikimedia] Skipped ({exc})")

    # 3. KartaView API v2.0 (free, keyless open street-level perspective stills, grouped by sequence)
    if args.kartaview_url:
        try:
            kv = fetch_json(args.kartaview_url)
            items = (kv.get("result") or {}).get("data") or []
            if isinstance(items, dict):
                items = [items]
            saved_kv = 0
            for idx, item in enumerate(items[: args.max_stills]):
                if not isinstance(item, dict):
                    continue
                proj = str(item.get("projection") or "PLANE").upper()
                try:
                    fov = float(item.get("fieldOfView") or 0.0)
                except (TypeError, ValueError):
                    fov = 0.0
                if proj == "SPHERE" or fov >= 180.0:
                    continue
                if str(item.get("autoImgProcessingResult") or "").upper() == "BLURRED":
                    continue
                img_url = item.get("fileurlProc") or item.get("fileurl") or ""
                if not img_url:
                    continue
                if "[[sizeprefix]]" in img_url:
                    img_url = img_url.replace("[[sizeprefix]]", "proc")
                seq_obj = item.get("sequence") if isinstance(item.get("sequence"), dict) else {}
                seq_raw = seq_obj.get("id") or item.get("sequenceId") or "default"
                folder_name = f"cam_stills_kartaview_{_safe_slug(seq_raw)}"
                kv_dir = raw_root / folder_name
                kv_dir.mkdir(parents=True, exist_ok=True)
                pid = _safe_slug(item.get("id") or item.get("sequenceIndex") or str(idx), limit=20)
                fname = f"kv_{pid}.jpg"
                if not download_and_clamp(img_url, kv_dir / fname, args.max_width):
                    continue
                saved_kv += 1
                lat_v = item.get("lat")
                lng_v = item.get("lng")
                if lat_v is not None and lng_v is not None:
                    record_gps(
                        f"{folder_name}/{fname}",
                        float(lat_v),
                        float(lng_v),
                        args.origin_alt,
                    )
                time.sleep(0.08)
            print(f"[KartaView] Downloaded {saved_kv} keyless perspective street stills.")
        except Exception as exc:
            print(f"[KartaView] Skipped ({exc})")

    if gps_wgs_lines:
        Path(args.gps_out).write_text("\\n".join(gps_wgs_lines) + "\\n", encoding="utf-8")
        print(f"[GPS Priors] Wrote {len(gps_wgs_lines)} WGS84 anchors to {args.gps_out}")
    if gps_enu_lines and args.gps_enu_out:
        Path(args.gps_enu_out).write_text("\\n".join(gps_enu_lines) + "\\n", encoding="utf-8")
        print(f"[GPS Priors ENU] Wrote {len(gps_enu_lines)} local ENU anchors to {args.gps_enu_out}")


if __name__ == "__main__":
    main()
'''


def compute_image_metrics(image_path: Path) -> tuple[float, float, float]:
    """Compute (sharpness, mean_luma, clipped_ratio) normalized to fixed <=1920px (1080p) scale.

    Normalizing 4K frames to 1080p prevents YouTube 4K bitrate smoothing and smooth Twin Center
    glass/sky patches from artificially depressing Laplacian variance relative to 1080p thresholds,
    while keeping OpenCV and PIL fallback scores on a consistent scale.
    """
    try:
        import cv2  # type: ignore

        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            h, w = img.shape[:2]
            if w > NORMALIZED_SHARPNESS_MAX_W:
                scale = NORMALIZED_SHARPNESS_MAX_W / float(w)
                img = cv2.resize(
                    img,
                    (NORMALIZED_SHARPNESS_MAX_W, max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            sharpness = float(cv2.Laplacian(img, cv2.CV_64F).var())
            mean_luma = float(img.mean())
            clipped = float(((img <= 4) | (img >= 251)).mean())
            return (round(sharpness, 2), round(mean_luma, 2), round(clipped, 4))
    except ImportError:
        pass

    with Image.open(image_path) as im:
        gray = im.convert("L")
        if gray.width > NORMALIZED_SHARPNESS_MAX_W:
            ratio = NORMALIZED_SHARPNESS_MAX_W / float(gray.width)
            gray = gray.resize(
                (NORMALIZED_SHARPNESS_MAX_W, max(1, int(round(gray.height * ratio)))),
                Image.Resampling.BILINEAR,
            )
        lap_kernel = ImageFilter.Kernel(
            size=(3, 3),
            kernel=(0, 1, 0, 1, -4, 1, 0, 1, 0),
            scale=1,
            offset=128,
        )
        lap = gray.filter(lap_kernel)
        if lap.width > 4 and lap.height > 4:
            lap = lap.crop((2, 2, lap.width - 2, lap.height - 2))
        sharpness = float(ImageStat.Stat(lap).var[0])
        mean_luma = float(ImageStat.Stat(gray).mean[0])
        hist = gray.histogram()
        total = max(1, sum(hist))
        clipped = (sum(hist[:5]) + sum(hist[251:])) / total
        return (round(sharpness, 2), round(mean_luma, 2), round(clipped, 4))


def _load_thumb_gray(image_path: Path, size: tuple[int, int] = (160, 90)) -> Any:
    """Load a compact 160x90 grayscale thumbnail for fast static dedup & shot-cut analysis."""
    try:
        import cv2  # type: ignore

        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    except ImportError:
        pass

    with Image.open(image_path) as im:
        resized = im.convert("L").resize(size, Image.Resampling.BILINEAR)
        if hasattr(resized, "get_flattened_data"):
            return list(resized.get_flattened_data())
        return list(resized.getdata())


def _frame_pair_motion(prev_thumb: Any, curr_thumb: Any) -> tuple[float, float, float | None]:
    """Return (mad_0_255, hist_corr_0_1, optional_median_flow_1080p_px) between consecutive frames."""
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        if isinstance(prev_thumb, np.ndarray) and isinstance(curr_thumb, np.ndarray):
            mad = float(np.abs(curr_thumb.astype(np.float32) - prev_thumb.astype(np.float32)).mean())
            h1 = cv2.calcHist([prev_thumb], [0], None, [32], [0, 256])
            h2 = cv2.calcHist([curr_thumb], [0], None, [32], [0, 256])
            cv2.normalize(h1, h1)
            cv2.normalize(h2, h2)
            corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
            flow_1080p: float | None = None
            if mad < 14.0:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_thumb, curr_thumb, None, 0.5, 2, 9, 2, 5, 1.1, 0
                )
                mag = np.hypot(flow[..., 0], flow[..., 1])
                # Scale 160px thumbnail displacement up to 1920px reference width (12x)
                flow_1080p = float(np.median(mag) * 12.0)
            return (round(mad, 3), round(corr, 4), round(flow_1080p, 2) if flow_1080p is not None else None)
    except ImportError:
        pass

    # Pure-Python fallback on PIL thumbnail pixel lists
    n = max(1, min(len(prev_thumb), len(curr_thumb)))
    mad = sum(abs(a - b) for a, b in zip(prev_thumb, curr_thumb)) / float(n)
    b1 = [0.0] * 16
    b2 = [0.0] * 16
    for a in prev_thumb:
        b1[min(15, a // 16)] += 1.0
    for b in curr_thumb:
        b2[min(15, b // 16)] += 1.0
    m1 = sum(b1) / 16.0
    m2 = sum(b2) / 16.0
    num = sum((x - m1) * (y - m2) for x, y in zip(b1, b2))
    den = math.sqrt(sum((x - m1) ** 2 for x in b1) * sum((y - m2) ** 2 for y in b2))
    corr = (num / den) if den > 1e-9 else 1.0
    return (round(mad, 3), round(corr, 4), None)


def _allocate_weighted_quotas(
    groups: dict[str, list[FrameScore]],
    max_frames: int,
    weight_by_group: dict[str, float],
) -> dict[str, int]:
    """Allocate per-camera-group frame quotas proportional to source weight without wasting caps."""
    quotas: dict[str, int] = {g: 0 for g in groups}
    remaining_groups = list(groups.keys())
    budget = max_frames

    while remaining_groups and budget > 0:
        total_w = sum(max(0.1, weight_by_group.get(g, 1.0)) for g in remaining_groups)
        progressed = False
        next_remaining: list[str] = []
        for g in remaining_groups:
            avail = len(groups[g]) - quotas[g]
            if avail <= 0:
                continue
            w = max(0.1, weight_by_group.get(g, 1.0))
            share = max(1, int(round(budget * (w / total_w))))
            if share >= avail:
                quotas[g] += avail
                budget -= avail
                progressed = True
            else:
                next_remaining.append(g)

        if not progressed:
            # Distribute remaining budget proportionally across uncapped groups
            total_w = sum(max(0.1, weight_by_group.get(g, 1.0)) for g in next_remaining)
            assigned = 0
            for g in next_remaining:
                w = max(0.1, weight_by_group.get(g, 1.0))
                add = min(len(groups[g]) - quotas[g], max(1, int(math.floor(budget * (w / total_w)))))
                quotas[g] += add
                assigned += add
            budget -= assigned
            # Top up rounding leftovers prioritizing highest-weight uncapped groups
            for g in sorted(next_remaining, key=lambda k: weight_by_group.get(k, 1.0), reverse=True):
                if budget <= 0:
                    break
                if quotas[g] < len(groups[g]):
                    quotas[g] += 1
                    budget -= 1
            break
        remaining_groups = next_remaining

    # Trim if rounding exceeded max_frames by 1-2 frames
    total_q = sum(quotas.values())
    if total_q > max_frames:
        for g in sorted(quotas.keys(), key=lambda k: (quotas[k], -weight_by_group.get(k, 1.0)), reverse=True):
            while total_q > max_frames and quotas[g] > 1:
                quotas[g] -= 1
                total_q -= 1
    return quotas


def score_and_select_frames(
    frames_root: Path,
    min_sharpness: float = 65.0,
    max_frames: int = 1800,
    modality_by_group: dict[str, str] | None = None,
    weight_by_group: dict[str, float] | None = None,
    dedup_static: bool = True,
    static_mad_threshold: float = 4.5,
    static_flow_threshold_px: float = 4.0,
    split_drone_cuts: bool = True,
) -> list[FrameScore]:
    """Score extracted frames (1080p normalized), drop static red-light duplicates, split drone cuts,
    and select the sharpest frame per temporal window using per-source weighted frame budgets.
    """
    image_paths = sorted(
        p for p in frames_root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    scores: list[FrameScore] = []
    for p in image_paths:
        group = p.parent.name
        modality = (modality_by_group or {}).get(group, "stills" if "stills" in group else "unknown")
        sharp, luma, clipped = compute_image_metrics(p)
        is_exposed = 28.0 <= luma <= 232.0 and clipped < 0.35
        keep = sharp >= min_sharpness and is_exposed
        scores.append(
            FrameScore(
                path=str(p),
                camera_group=group,
                modality=modality,
                sharpness=sharp,
                mean_luma=luma,
                clipped_ratio=clipped,
                keep=keep,
            )
        )

    # Group chronologically per folder for static-burst deduplication & drone montage shot splitting
    by_orig_group: dict[str, list[FrameScore]] = defaultdict(list)
    for sc in scores:
        by_orig_group[sc.camera_group].append(sc)

    for group, items in by_orig_group.items():
        if not items or items[0].modality == "stills":
            continue
        is_drone = items[0].modality == "drone"
        prev_thumb: Any | None = None
        last_kept_sc: FrameScore | None = None
        shot_idx = 0
        had_shot_cut = False

        for sc in items:
            if not sc.keep:
                continue
            thumb = _load_thumb_gray(Path(sc.path))
            if prev_thumb is not None:
                mad, hist_corr, flow_px = _frame_pair_motion(prev_thumb, thumb)
                sc.motion_mad = mad

                # Detect hard montage cut on drone videos so sequential matching never bridges unrelated clips
                if split_drone_cuts and is_drone and (
                    (hist_corr < 0.45 and mad > 48.0) or (hist_corr < 0.25 and mad > 35.0)
                ):
                    shot_idx += 1
                    had_shot_cut = True
                    last_kept_sc = sc
                    prev_thumb = thumb
                    sc.shot_index = shot_idx
                    continue

                # Drop static / red-light / hover duplicates, retaining the sharpest frame in the burst
                is_static = mad < static_mad_threshold or (
                    flow_px is not None and flow_px < static_flow_threshold_px and mad < 10.0
                )
                if dedup_static and is_static and last_kept_sc is not None:
                    if sc.sharpness > last_kept_sc.sharpness:
                        last_kept_sc.keep = False
                        last_kept_sc.is_static_duplicate = True
                        last_kept_sc = sc
                        prev_thumb = thumb
                    else:
                        sc.keep = False
                        sc.is_static_duplicate = True
                    sc.shot_index = shot_idx
                    continue

            sc.shot_index = shot_idx
            last_kept_sc = sc
            prev_thumb = thumb

        if had_shot_cut:
            for sc in items:
                sc.camera_group = f"{group}_shot{sc.shot_index:02d}"

    kept = [s for s in scores if s.keep]
    if len(kept) > max_frames:
        kept_by_group: dict[str, list[FrameScore]] = defaultdict(list)
        for s in kept:
            kept_by_group[s.camera_group].append(s)

        resolved_weights: dict[str, float] = {}
        for g, g_items in kept_by_group.items():
            base_g = g.rsplit("_shot", 1)[0] if "_shot" in g else g
            if weight_by_group and base_g in weight_by_group:
                resolved_weights[g] = weight_by_group[base_g]
            elif g_items[0].modality == "drone":
                resolved_weights[g] = 1.35
            elif g_items[0].modality == "stills":
                resolved_weights[g] = 1.25
            else:
                resolved_weights[g] = 1.0

        quotas = _allocate_weighted_quotas(kept_by_group, max_frames, resolved_weights)
        chosen_paths: set[str] = set()
        for g, g_items in kept_by_group.items():
            q = quotas.get(g, 0)
            if q <= 0:
                continue
            if len(g_items) <= q:
                chosen_paths.update(item.path for item in g_items)
                continue
            # Best-sharpness-in-window selection across Q contiguous chronological buckets
            n_items = len(g_items)
            for w_idx in range(q):
                start = int(math.floor(w_idx * n_items / q))
                end = int(math.floor((w_idx + 1) * n_items / q))
                if end <= start:
                    end = min(n_items, start + 1)
                best = max(g_items[start:end], key=lambda item: item.sharpness)
                chosen_paths.add(best.path)

        for s in scores:
            if s.keep and s.path not in chosen_paths:
                s.keep = False

    return scores


def _build_harvest_script(
    zone: ZoneConfig,
    workdir: Path,
    *,
    cookies_file: Path | None = None,
) -> str:
    raw_dir = workdir / "01_ingest" / "raw_videos"
    frames_dir = workdir / "01_ingest" / "frames_raw"
    max_w = zone.pipeline.max_image_width_px
    cookie_flag = f'--cookies "{cookies_file}" ' if cookies_file else '${YT_COOKIES:+--cookies "$YT_COOKIES"} '

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'mkdir -p "{raw_dir}" "{frames_dir}"',
        "",
        f"# Casa3D Stage 1 ({zone.pipeline.quality_profile.upper()}) — Extraction SDR/HDR-safe jusqu'a {max_w}px (-qmin 1 -q:v 2)",
        "# Astuce VM Cloud: exportez YT_COOKIES=/chemin/cookies.txt si YouTube demande une session.",
        "YTDLP_JS_ARGS=()",
        'if command -v node >/dev/null 2>&1 && yt-dlp --help 2>&1 | grep -q -- "--js-runtimes"; then',
        '  YTDLP_JS_ARGS=(--js-runtimes node)',
        "fi",
        "",
        "extract_frames_hdr_safe() {",
        '  local vid_file="$1"',
        '  local fps="$2"',
        '  local out_pattern="$3"',
        f'  local max_w="{max_w}"',
        '  local trc',
        '  trc=$(ffprobe -v error -select_streams v:0 -show_entries stream=color_transfer -of default=nw=1:nk=1 "$vid_file" 2>/dev/null | head -n 1 || true)',
        '  if [[ "$trc" == "smpte2084" || "$trc" == "arib-std-b67" ]]; then',
        '    echo "    [HDR->SDR] Detected transfer=$trc on $(basename "$vid_file") — applying float32 linear tone-mapping -> bt709"',
        '    if ffmpeg -hide_banner -filters 2>/dev/null | grep -q " zscale "; then',
        '      ffmpeg -hide_banner -loglevel warning -i "$vid_file" \\',
        '        -vf "fps=${fps},zscale=t=linear:npl=1000,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=pc,scale=min(${max_w}\\,iw):-2:flags=lanczos,format=yuvj420p" \\',
        '        -color_primaries bt709 -color_trc bt709 -colorspace bt709 -qmin 1 -q:v 2 "$out_pattern"',
        '    elif ffmpeg -hide_banner -filters 2>/dev/null | grep -q " libplacebo "; then',
        '      ffmpeg -hide_banner -loglevel warning -i "$vid_file" \\',
        '        -vf "fps=${fps},libplacebo=tonemapping=bt.2390:colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=full,scale=min(${max_w}\\,iw):-2:flags=lanczos,format=yuvj420p" \\',
        '        -color_primaries bt709 -color_trc bt709 -colorspace bt709 -qmin 1 -q:v 2 "$out_pattern"',
        '    else',
        '      echo "    WARN: neither zscale nor libplacebo found in ffmpeg; falling back to direct SDR scaling"',
        '      ffmpeg -hide_banner -loglevel warning -i "$vid_file" \\',
        '        -vf "fps=${fps},scale=min(${max_w}\\,iw):-2:flags=lanczos" -qmin 1 -q:v 2 "$out_pattern"',
        '    fi',
        '  else',
        '    ffmpeg -hide_banner -loglevel warning -i "$vid_file" \\',
        '      -vf "fps=${fps},scale=min(${max_w}\\,iw):-2:flags=lanczos" -qmin 1 -q:v 2 "$out_pattern"',
        '  fi',
        "}",
        "",
    ]

    for src in zone.youtube_sources:
        vid_tpl = raw_dir / f"{src.id}.%(ext)s"
        vid_glob_prefix = raw_dir / f"{src.id}."
        cam_dir = frames_dir / src.camera_group
        sec_flags = " ".join(f'--download-sections "*{seg}"' for seg in src.segments)
        lines.extend(
            [
                f'echo ">>> [{src.modality.upper()}] {src.title}"',
                f'mkdir -p "{cam_dir}"',
                (
                    f'yt-dlp "${{YTDLP_JS_ARGS[@]}}" {cookie_flag}'
                    f'-f "bestvideo[height<=2160][dynamic_range=SDR]/bestvideo[height<=2160]/best" '
                    f"{sec_flags} "
                    f'-o "{vid_tpl}" "{src.url}" || echo "WARN: echec temporaire sur {src.id}, suite..."'
                ),
                f'vid_file=$(ls -1 "{vid_glob_prefix}"* 2>/dev/null | grep -vE "\\.part$|\\.ytdl$" | head -n 1 || true)',
                'if [ -n "$vid_file" ] && [ -f "$vid_file" ]; then',
                f'  extract_frames_hdr_safe "$vid_file" "{src.fps_extract}" "{cam_dir}/{src.id}_%05d.jpg"',
                "fi",
                "",
            ]
        )

    if (
        zone.pipeline.enable_mapillary_stills
        or zone.pipeline.enable_wikimedia_stills
        or zone.pipeline.enable_kartaview_stills
    ):
        stills_script = workdir / "01_ingest" / "harvest_stills.py"
        gps_out = workdir / "01_ingest" / "gps_priors.txt"
        gps_enu_out = workdir / "01_ingest" / "gps_priors_enu.txt"
        kv_flag = (
            f'--kartaview-url "{build_kartaview_v2_query_url(zone)}" '
            if zone.pipeline.enable_kartaview_stills
            else ""
        )
        lines.extend(
            [
                'echo ">>> [STILLS HD] Recuperation photos haute resolution Mapillary API v4 + Wikimedia Commons + KartaView v2"',
                (
                    f'python3 "{stills_script}" --frames-raw "{frames_dir}" '
                    f'--mapillary-url "{build_mapillary_v4_query_url(zone)}" '
                    f'--wikimedia-url "{build_wikimedia_geosearch_url(zone)}" '
                    f"{kv_flag}"
                    f'--gps-out "{gps_out}" '
                    f'--gps-enu-out "{gps_enu_out}" '
                    f"--origin-lat {zone.origin_wgs84.lat:.7f} "
                    f"--origin-lon {zone.origin_wgs84.lon:.7f} "
                    f"--origin-alt {zone.origin_wgs84.alt:.3f} "
                    f"--max-width {max_w}"
                ),
            ]
        )
    return "\n".join(lines) + "\n"


def _link_or_copy(src_p: Path, dst_p: Path) -> None:
    """Create a zero-copy hardlink when on the same filesystem, falling back to shutil.copy2."""
    if dst_p.exists():
        return
    try:
        os.link(src_p, dst_p)
    except OSError:
        shutil.copy2(src_p, dst_p)


def run_video_ingest(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
    cookies_file: Path | None = None,
) -> dict[str, Any]:
    """Prepare or execute HDR-safe 4K video + HD stills harvesting and weighted frame quality curation."""
    ingest_dir = workdir / "01_ingest"
    frames_raw = ingest_dir / "frames_raw"
    frames_clean = ingest_dir / "images"
    ingest_dir.mkdir(parents=True, exist_ok=True)
    frames_raw.mkdir(parents=True, exist_ok=True)
    frames_clean.mkdir(parents=True, exist_ok=True)

    stills_script = ingest_dir / "harvest_stills.py"
    stills_script.write_text(STILLS_HARVESTER_SCRIPT, encoding="utf-8")
    stills_script.chmod(0o755)

    script_path = ingest_dir / "harvest_4k.sh"
    script_path.write_text(
        _build_harvest_script(zone, workdir, cookies_file=cookies_file),
        encoding="utf-8",
    )
    script_path.chmod(0o755)

    executed = False
    if not dry_run:
        if not shutil.which("yt-dlp") or not shutil.which("ffmpeg"):
            raise RuntimeError(
                "yt-dlp and ffmpeg are required for live ingestion. "
                "Install them or run with --dry-run to generate harvest_4k.sh."
            )
        subprocess.run(["bash", str(script_path)], check=True)
        executed = True

    modality_map = {s.camera_group: s.modality for s in zone.youtube_sources}
    weight_map = {s.camera_group: s.weight for s in zone.youtube_sources}
    scores = score_and_select_frames(
        frames_raw,
        min_sharpness=zone.pipeline.min_sharpness_laplacian,
        max_frames=zone.pipeline.target_max_frames,
        modality_by_group=modality_map,
        weight_by_group=weight_map,
    )

    kept_count = 0
    shot_groups: dict[str, int] = defaultdict(int)
    for sc in scores:
        if sc.keep:
            src_p = Path(sc.path)
            dst_dir = frames_clean / sc.camera_group
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_p = dst_dir / src_p.name
            _link_or_copy(src_p, dst_p)
            kept_count += 1
            shot_groups[sc.camera_group] += 1

    static_dups_dropped = sum(1 for sc in scores if sc.is_static_duplicate)
    drone_shots = sorted(g for g in shot_groups if "_shot" in g)
    if drone_shots:
        (ingest_dir / "shot_segments.json").write_text(
            json.dumps({"drone_shot_groups": drone_shots, "counts": dict(shot_groups)}, indent=2),
            encoding="utf-8",
        )

    gps_enu_path = ingest_dir / "gps_priors_enu.txt"
    manifest = {
        "stage": "s01_video_ingest",
        "zone_id": zone.zone_id,
        "quality_profile": zone.pipeline.quality_profile,
        "max_image_width_px": zone.pipeline.max_image_width_px,
        "dry_run": dry_run,
        "executed_download": executed,
        "cookies_file": str(cookies_file) if cookies_file else None,
        "sources_configured": len(zone.youtube_sources),
        "harvest_script": str(script_path),
        "stills_harvester": str(stills_script),
        "mapillary_v4_url": build_mapillary_v4_query_url(zone),
        "wikimedia_geosearch_url": build_wikimedia_geosearch_url(zone),
        "kartaview_v2_url": build_kartaview_v2_query_url(zone),
        "gps_priors_enu": str(gps_enu_path),
        "frames_scanned": len(scores),
        "frames_kept": kept_count,
        "static_duplicates_dropped": static_dups_dropped,
        "drone_shot_groups": drone_shots,
        "camera_groups": sorted({s.camera_group for s in zone.youtube_sources} | set(shot_groups.keys())),
        "modalities": {
            m: sum(1 for s in zone.youtube_sources if s.modality == m)
            for m in sorted({s.modality for s in zone.youtube_sources})
        },
        "scores_sample": [sc.__dict__ for sc in scores[:20]],
    }
    manifest_path = ingest_dir / "ingest_report.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
