"""Stage 1: 4K YouTube video harvesting, adaptive keyframe extraction, and sharpness QA filtering."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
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
        # Resize very large frames for fast consistent scoring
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
        modality = (modality_by_group or {}).get(group, "unknown")
        sharp, luma, clipped = compute_image_metrics(p)
        # Reject extreme under/overexposure or heavy motion blur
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
        # Uniform temporal thinning across kept frames so spatial coverage stays balanced
        step = len(kept) / max_frames
        chosen_indices = {int(math.floor(i * step)) for i in range(max_frames)}
        kept_paths = {kept[idx].path for idx in chosen_indices if idx < len(kept)}
        for s in scores:
            if s.keep and s.path not in kept_paths:
                s.keep = False
    return scores


def _build_harvest_script(zone: ZoneConfig, workdir: Path) -> str:
    raw_dir = workdir / "01_ingest" / "raw_videos"
    frames_dir = workdir / "01_ingest" / "frames_raw"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'mkdir -p "{raw_dir}" "{frames_dir}"',
        "",
        "# Casa3D Stage 1 — Telechargement cible 4K (segments uniquement) + extraction keyframes",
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
                    f'yt-dlp -f "bestvideo[height<=2160][ext=mp4]/bestvideo[height<=2160]/best" '
                    f"{sec_flags} --force-keyframes-at-cuts "
                    f'-o "{vid_out}" "{src.url}"'
                ),
                (
                    f'ffmpeg -hide_banner -loglevel warning -i "{vid_out}" '
                    f'-vf "fps={src.fps_extract},scale=min(1920\\,iw):-2" '
                    f'-qscale:v 2 "{cam_dir}/{src.id}_%05d.jpg"'
                ),
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def run_video_ingest(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Prepare or execute 4K video harvesting and run frame quality filtering."""
    ingest_dir = workdir / "01_ingest"
    frames_raw = ingest_dir / "frames_raw"
    frames_clean = ingest_dir / "images"
    ingest_dir.mkdir(parents=True, exist_ok=True)
    frames_raw.mkdir(parents=True, exist_ok=True)
    frames_clean.mkdir(parents=True, exist_ok=True)

    script_path = ingest_dir / "harvest_4k.sh"
    script_path.write_text(_build_harvest_script(zone, workdir), encoding="utf-8")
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
        "dry_run": dry_run,
        "executed_download": executed,
        "sources_configured": len(zone.youtube_sources),
        "harvest_script": str(script_path),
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
