"""Stage 1: 4K YouTube video harvesting, Mapillary/Wikimedia HD stills, and sharpness QA filtering."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageStat

from casa3d.config import ZoneConfig


@dataclass
class FrameScore:
    path: str
    camera_group: str
    modality: str
    sharpness: float
    mean_luma: float
    clipped_ratio: float
    keep: bool


def build_mapillary_v4_query_url(zone: ZoneConfig) -> str:
    """Build Mapillary Graph API v4 bbox query URL with Dec 2026 min_megapixels filter."""
    b = zone.bbox_wgs84
    params = urllib.parse.urlencode(
        {
            "bbox": f"{b.west},{b.south},{b.east},{b.north}",
            "min_megapixels": f"{zone.pipeline.mapillary_min_megapixels:.1f}",
            "fields": "id,captured_at,compass_angle,geometry,camera_type,thumb_2048_url,thumb_original_url",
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


STILLS_HARVESTER_SCRIPT = '''#!/usr/bin/env python3
"""Harvest high-resolution zero-video-compression stills from Mapillary API v4 & Wikimedia Commons.

Injects razor-sharp architectural photos (and COLMAP GPS priors) alongside 4K YouTube frames.
Set MAPILLARY_TOKEN in your environment to enable Mapillary API v4 downloads (free at mapillary.com/developer).
"""
import argparse
import json
import os
import urllib.request
from pathlib import Path


def fetch_json(url: str, headers: dict | None = None) -> dict:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "Casa3D-Pipeline/0.2"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dst: Path) -> None:
    if dst.exists():
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Casa3D-Pipeline/0.2"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        dst.write_bytes(resp.read())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frames-raw", required=True)
    p.add_argument("--mapillary-url", required=True)
    p.add_argument("--wikimedia-url", required=True)
    p.add_argument("--gps-out", required=True)
    p.add_argument("--max-stills", type=int, default=250)
    args = p.parse_args()

    raw_root = Path(args.frames_raw)
    gps_lines = []

    # 1. Mapillary API v4 (requires free MAPILLARY_TOKEN)
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if token:
        mly_dir = raw_root / "cam_stills_mapillary"
        mly_dir.mkdir(parents=True, exist_ok=True)
        try:
            data = fetch_json(args.mapillary_url, headers={"Authorization": f"OAuth {token}", "User-Agent": "Casa3D/0.2"})
            for item in data.get("data", [])[: args.max_stills]:
                img_url = item.get("thumb_original_url") or item.get("thumb_2048_url")
                if not img_url:
                    continue
                fname = f"mly_{item['id']}.jpg"
                download_file(img_url, mly_dir / fname)
                coords = (item.get("geometry") or {}).get("coordinates")
                if coords and len(coords) >= 2:
                    gps_lines.append(f"cam_stills_mapillary/{fname} {coords[1]:.7f} {coords[0]:.7f} 52.0")
            print(f"[Mapillary] Downloaded {len(list(mly_dir.glob('*.jpg')))} HD street-level stills.")
        except Exception as exc:
            print(f"[Mapillary] Skipped ({exc})")
    else:
        print("[Mapillary] Set MAPILLARY_TOKEN to also pull HD geotagged street stills (optional).")

    # 2. Wikimedia Commons (free, keyless DSLR architectural stills)
    wm_dir = raw_root / "cam_stills_wikimedia"
    wm_dir.mkdir(parents=True, exist_ok=True)
    try:
        wm = fetch_json(args.wikimedia_url)
        pages = (wm.get("query") or {}).get("pages") or {}
        saved = 0
        for pid, page in pages.items():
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
            download_file(info["url"], wm_dir / fname)
            saved += 1
            coords = (page.get("coordinates") or [None])[0]
            if coords:
                gps_lines.append(f"cam_stills_wikimedia/{fname} {coords['lat']:.7f} {coords['lon']:.7f} 52.0")
        print(f"[Wikimedia] Downloaded {saved} high-res DSLR stills (>=1600px).")
    except Exception as exc:
        print(f"[Wikimedia] Skipped ({exc})")

    if gps_lines:
        Path(args.gps_out).write_text("\\n".join(gps_lines) + "\\n", encoding="utf-8")
        print(f"[GPS Priors] Wrote {len(gps_lines)} geotagged anchors to {args.gps_out}")


if __name__ == "__main__":
    main()
'''


def compute_image_metrics(image_path: Path) -> tuple[float, float, float]:
    """Compute (sharpness, mean_luma, clipped_ratio) using PIL (with OpenCV fast-path if present).

    Higher sharpness means crisper architectural edges (rejects motion-blurred walking/driving frames).
    """
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            sharpness = float(cv2.Laplacian(img, cv2.CV_64F).var())
            mean_luma = float(img.mean())
            clipped = float(((img <= 4) | (img >= 251)).mean())
            return (round(sharpness, 2), round(mean_luma, 2), round(clipped, 4))
    except ImportError:
        pass

    with Image.open(image_path) as im:
        gray = im.convert("L")
        if gray.width > 960:
            ratio = 960.0 / gray.width
            gray = gray.resize((960, max(1, int(gray.height * ratio))), Image.Resampling.BILINEAR)
        edges = gray.filter(ImageFilter.FIND_EDGES)
        if edges.width > 4 and edges.height > 4:
            edges = edges.crop((2, 2, edges.width - 2, edges.height - 2))
        sharpness = float(ImageStat.Stat(edges).var[0])
        mean_luma = float(ImageStat.Stat(gray).mean[0])
        hist = gray.histogram()
        total = max(1, sum(hist))
        clipped = (sum(hist[:5]) + sum(hist[251:])) / total
        return (round(sharpness, 2), round(mean_luma, 2), round(clipped, 4))


def score_and_select_frames(
    frames_root: Path,
    min_sharpness: float = 65.0,
    max_frames: int = 1800,
    modality_by_group: dict[str, str] | None = None,
) -> list[FrameScore]:
    """Score extracted frames by sharpness & exposure and select the cleanest subset up to max_frames."""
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

    kept = [s for s in scores if s.keep]
    if len(kept) > max_frames:
        step = len(kept) / max_frames
        chosen_indices = {int(math.floor(i * step)) for i in range(max_frames)}
        kept_paths = {kept[idx].path for idx in chosen_indices if idx < len(kept)}
        for s in scores:
            if s.keep and s.path not in kept_paths:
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
    qscale = 1 if zone.pipeline.quality_profile == "ultra" else 2
    cookie_flag = f'--cookies "{cookies_file}" ' if cookies_file else '${YT_COOKIES:+--cookies "$YT_COOKIES"} '

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'mkdir -p "{raw_dir}" "{frames_dir}"',
        "",
        f"# Casa3D Stage 1 ({zone.pipeline.quality_profile.upper()}) — Extraction jusqu'a {max_w}px (qscale={qscale})",
        "# Astuce VM Cloud: exportez YT_COOKIES=/chemin/cookies.txt si YouTube demande une session.",
    ]
    for src in zone.youtube_sources:
        vid_out = raw_dir / f"{src.id}.mp4"
        cam_dir = frames_dir / src.camera_group
        sec_flags = " ".join(f'--download-sections "*{seg}"' for seg in src.segments)
        lines.extend(
            [
                f'echo ">>> [{src.modality.upper()}] {src.title}"',
                f'mkdir -p "{cam_dir}"',
                (
                    f'yt-dlp {cookie_flag}'
                    f'-f "bestvideo[height<=2160][ext=mp4]/bestvideo[height<=2160]/best" '
                    f"{sec_flags} --force-keyframes-at-cuts "
                    f'-o "{vid_out}" "{src.url}" || echo "WARN: echec temporaire sur {src.id}, suite..."'
                ),
                f'if [ -f "{vid_out}" ]; then',
                (
                    f'  ffmpeg -hide_banner -loglevel warning -i "{vid_out}" '
                    f'-vf "fps={src.fps_extract},scale=min({max_w}\\,iw):-2" '
                    f'-qscale:v {qscale} "{cam_dir}/{src.id}_%05d.jpg"'
                ),
                "fi",
                "",
            ]
        )

    if zone.pipeline.enable_mapillary_stills or zone.pipeline.enable_wikimedia_stills:
        stills_script = workdir / "01_ingest" / "harvest_stills.py"
        gps_out = workdir / "01_ingest" / "gps_priors.txt"
        lines.extend(
            [
                'echo ">>> [STILLS HD] Recuperation photos haute resolution Mapillary API v4 + Wikimedia Commons"',
                (
                    f'python3 "{stills_script}" --frames-raw "{frames_dir}" '
                    f'--mapillary-url "{build_mapillary_v4_query_url(zone)}" '
                    f'--wikimedia-url "{build_wikimedia_geosearch_url(zone)}" '
                    f'--gps-out "{gps_out}"'
                ),
            ]
        )
    return "\n".join(lines) + "\n"


def run_video_ingest(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
    cookies_file: Path | None = None,
) -> dict[str, Any]:
    """Prepare or execute 4K video + HD stills harvesting and run frame quality filtering."""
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
    scores = score_and_select_frames(
        frames_raw,
        min_sharpness=zone.pipeline.min_sharpness_laplacian,
        max_frames=zone.pipeline.target_max_frames,
        modality_by_group=modality_map,
    )

    kept_count = 0
    for sc in scores:
        if sc.keep:
            src_p = Path(sc.path)
            dst_dir = frames_clean / sc.camera_group
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_p = dst_dir / src_p.name
            if not dst_p.exists():
                shutil.copy2(src_p, dst_p)
            kept_count += 1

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
        "frames_scanned": len(scores),
        "frames_kept": kept_count,
        "camera_groups": sorted({s.camera_group for s in zone.youtube_sources}),
        "modalities": {
            m: sum(1 for s in zone.youtube_sources if s.modality == m)
            for m in sorted({s.modality for s in zone.youtube_sources})
        },
        "scores_sample": [sc.__dict__ for sc in scores[:20]],
    }
    manifest_path = ingest_dir / "ingest_report.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
