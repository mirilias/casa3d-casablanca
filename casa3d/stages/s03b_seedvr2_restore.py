"""Stage 3.5: Post-SfM temporally consistent SeedVR2 video restoration (ICLR 2026) with conservative detail blending.

Crucial architectural invariant:
  - Stage 3 (hloc + COLMAP 4.2 global_mapper) ALWAYS solves camera poses & 3D points on
    untouched original frames (01_ingest/images/) -> zero geometric hallucination drift.
  - Stage 3.5 runs AFTER poses are locked, restoring ONLY compressed YouTube video frames
    temporally via SeedVR2 (VAE-tiled + wavelet color correction) while passing zero-compression
    HD stills (cam_stills_*) straight through untouched.
  - Each restored frame is locked to exact original (W, H) pixels (preserving COLMAP intrinsics
    1:1) and blended conservatively (`alpha * restored + (1 - alpha) * original`, default 0.72)
    to eliminate VP9/AV1 compression softness without oversharpening.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from casa3d.config import ZoneConfig


def normalize_seedvr2_batch_size(requested: int, frame_count: int) -> int:
    """Clamp batch_size to SeedVR2's causal 3D-VAE constraint (4n + 1: 1, 5, 9, 13, 17, ...)."""
    if frame_count < 5:
        return 1
    target = max(5, min(int(requested), frame_count))
    n = max(1, (target - 1) // 4)
    return 4 * n + 1


def blend_images_conservative(
    orig_path: Path,
    restored_path: Path,
    out_path: Path,
    alpha: float = 0.72,
) -> tuple[int, int]:
    """Blend a SeedVR2-restored frame with the original frame at exact original (W, H) dimensions.

    Guarantees 100% pixel-aligned COLMAP camera intrinsics and prevents diffusion oversharpening.
    """
    alpha = max(0.0, min(1.0, float(alpha)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(orig_path) as im_orig_raw, Image.open(restored_path) as im_rest_raw:
        im_orig = im_orig_raw.convert("RGB")
        im_rest = im_rest_raw.convert("RGB")
        orig_size = im_orig.size
        if im_rest.size != orig_size:
            im_rest = im_rest.resize(orig_size, Image.Resampling.LANCZOS)
        blended = Image.blend(im_orig, im_rest, alpha)
        if out_path.suffix.lower() == ".png":
            blended.save(out_path, format="PNG", optimize=True)
        else:
            blended.save(out_path, format="JPEG", quality=96, subsampling=0)
        return orig_size


SEEDVR2_WORKER_SCRIPT = r'''#!/usr/bin/env python3
"""Casa3D Stage 3.5 GPU Worker: Post-SfM temporal video restoration via SeedVR2 standalone CLI.

Uses isolated /opt/seedvr2_venv + /opt/SeedVR2/inference_cli.py (VAE-tiled + wavelet color correction)
so diffusers>=0.33 / peft>=0.17 never clash with /opt/difix_venv (diffusers==0.25.1) or system Python.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

VALID_EXTS = {".jpg", ".jpeg", ".png"}


def normalize_batch_size(requested: int, frame_count: int) -> int:
    if frame_count < 5:
        return 1
    target = max(5, min(int(requested), frame_count))
    n = max(1, (target - 1) // 4)
    return 4 * n + 1


def hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def blend_exact(orig_path: Path, restored_path: Path, out_path: Path, alpha: float) -> None:
    alpha = max(0.0, min(1.0, float(alpha)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(orig_path) as raw_o, Image.open(restored_path) as raw_r:
        im_o = raw_o.convert("RGB")
        im_r = raw_r.convert("RGB")
        if im_r.size != im_o.size:
            im_r = im_r.resize(im_o.size, Image.Resampling.LANCZOS)
        blended = Image.blend(im_o, im_r, alpha)
        if out_path.suffix.lower() == ".png":
            blended.save(out_path, format="PNG", optimize=True)
        else:
            blended.save(out_path, format="JPEG", quality=96, subsampling=0)


def pack_frames_to_mp4(frames: list[Path], out_mp4: Path, fps: float = 24.0) -> tuple[int, int]:
    with Image.open(frames[0]) as im0:
        orig_w, orig_h = im0.size
    # libx264 yuv420p requires strictly even dimensions; blend_exact restores exact original (W, H) pixels
    w_even = max(2, (orig_w // 2) * 2)
    h_even = max(2, (orig_h // 2) * 2)

    concat_txt = out_mp4.with_suffix(".concat.txt")
    lines = []
    dur = 1.0 / max(1.0, fps)
    for fp in frames:
        escaped = str(fp.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
        lines.append(f"duration {dur:.6f}")
    # Repeat final path per ffmpeg concat demuxer spec so the last frame is never dropped
    last_esc = str(frames[-1].resolve()).replace("'", "'\\''")
    lines.append(f"file '{last_esc}'")
    concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Strict CFR 24fps + even dimensions + visually lossless H.264 (CRF 1) so OpenCV VideoCapture reads exact frame count
    fps_str = f"{int(round(max(1.0, fps)))}"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_txt),
        "-fps_mode",
        "cfr",
        "-r",
        fps_str,
        "-vf",
        f"scale={w_even}:{h_even}:flags=lanczos",
        "-c:v",
        "libx264",
        "-crf",
        "1",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    concat_txt.unlink(missing_ok=True)
    return (orig_w, orig_h)


def _load_registered_images(sparse_dir: Path | None) -> set[str] | None:
    """Return normalized relative image names registered in COLMAP sparse/0, or None if unavailable."""
    if sparse_dir is None or not sparse_dir.is_dir():
        return None
    if not (sparse_dir / "images.bin").is_file() and not (sparse_dir / "images.txt").is_file():
        return None
    try:
        import pycolmap  # type: ignore

        rec = pycolmap.Reconstruction(str(sparse_dir))
        reg = {img.name.replace("\\", "/") for img in rec.images.values()}
        return reg if reg else None
    except Exception:
        pass
    txt_path = sparse_dir / "images.txt"
    if txt_path.is_file():
        reg_txt: set[str] = set()
        lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        for i in range(0, len(lines), 2):
            parts = lines[i].split()
            if len(parts) >= 10:
                reg_txt.add(" ".join(parts[9:]).replace("\\", "/"))
        return reg_txt if reg_txt else None
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-images", required=True)
    p.add_argument("--dst-images", required=True)
    p.add_argument("--manifest-out", required=True)
    p.add_argument("--sparse-dir", default="")
    p.add_argument("--seedvr2-repo", default="/opt/SeedVR2")
    p.add_argument("--seedvr2-python", default="/opt/seedvr2_venv/bin/python")
    p.add_argument("--model-dir", default="")
    p.add_argument("--dit-model", default="seedvr2_ema_3b_fp16.safetensors")
    p.add_argument("--blend-alpha", type=float, default=0.72)
    p.add_argument("--batch-size", type=int, default=13)
    p.add_argument("--temporal-overlap", type=int, default=3)
    p.add_argument("--chunk-size", type=int, default=65)
    p.add_argument("--tile-size", type=int, default=1024)
    p.add_argument("--tile-overlap", type=int, default=128)
    p.add_argument("--color-correction", default="wavelet")
    args = p.parse_args()

    src_root = Path(args.src_images).resolve()
    dst_root = Path(args.dst_images).resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    cli_py = Path(args.seedvr2_repo) / "inference_cli.py"
    py_bin = args.seedvr2_python if Path(args.seedvr2_python).is_file() else "python3"
    model_dir = args.model_dir.strip() or os.environ.get("SEEDVR2_MODEL_DIR", "").strip()
    if not model_dir:
        hf_home = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
        model_dir = str(Path(hf_home) / "seedvr2")
    Path(model_dir).mkdir(parents=True, exist_ok=True)

    if not cli_py.is_file():
        raise FileNotFoundError(
            f"SeedVR2 inference_cli.py not found at {cli_py}. "
            "Install https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler into /opt/SeedVR2."
        )

    sparse_dir = Path(args.sparse_dir).resolve() if args.sparse_dir.strip() else None
    registered_set = _load_registered_images(sparse_dir)
    skipped_unregistered = 0

    groups: dict[str, list[Path]] = {}
    for fp in sorted(src_root.rglob("*")):
        if fp.is_file() and fp.suffix.lower() in VALID_EXTS:
            rel_str = fp.relative_to(src_root).as_posix()
            if registered_set is not None and rel_str not in registered_set:
                skipped_unregistered += 1
                continue
            rel_parent = str(fp.relative_to(src_root).parent)
            groups.setdefault(rel_parent, []).append(fp)

    if registered_set is not None:
        total_reg_found = sum(len(v) for v in groups.values())
        print(
            f"[SeedVR2] Filtered to {total_reg_found} COLMAP-registered images from {sparse_dir} "
            f"(skipped {skipped_unregistered} unregistered frames).",
            flush=True,
        )

    restored_count = 0
    passthrough_stills = 0
    fallback_copies = 0

    for group_rel, frames in sorted(groups.items()):
        out_group_dir = dst_root / group_rel
        out_group_dir.mkdir(parents=True, exist_ok=True)

        # Keep zero-video-compression HD stills (Mapillary / Wikimedia / KartaView) 100% optically pure
        if "stills" in group_rel.lower():
            for fp in frames:
                hardlink_or_copy(fp, out_group_dir / fp.name)
                passthrough_stills += 1
            print(f"[SeedVR2] Preserved {len(frames)} HD stills untouched -> {group_rel}")
            continue

        # Resume support: skip groups already completely restored
        if all((out_group_dir / fp.name).is_file() for fp in frames):
            restored_count += len(frames)
            print(f"[SeedVR2] Cached group skipped ({len(frames)} frames) -> {group_rel}")
            continue

        with tempfile.TemporaryDirectory(prefix="casa3d_seedvr2_") as tmp_s:
            tmp_dir = Path(tmp_s)
            raw_out_dir = tmp_dir / "restored_pngs"
            raw_out_dir.mkdir(parents=True, exist_ok=True)

            if len(frames) == 1:
                with Image.open(frames[0]) as im0:
                    w, h = im0.size
                input_target = str(frames[0])
                eff_batch = 1
            else:
                clip_mp4 = tmp_dir / "clip.mp4"
                w, h = pack_frames_to_mp4(frames, clip_mp4)
                input_target = str(clip_mp4)
                eff_batch = normalize_batch_size(args.batch_size, len(frames))

            short_side = min(w, h)
            long_side = max(w, h)
            cmd = [
                py_bin,
                str(cli_py),
                input_target,
                "--output",
                str(raw_out_dir),
                "--output_format",
                "png",
                "--model_dir",
                model_dir,
                "--dit_model",
                args.dit_model,
                "--resolution",
                str(short_side),
                "--max_resolution",
                str(long_side),
                "--batch_size",
                str(eff_batch),
                "--uniform_batch_size",
                "--chunk_size",
                str(args.chunk_size),
                "--temporal_overlap",
                str(min(args.temporal_overlap, max(0, eff_batch - 1))),
                "--color_correction",
                args.color_correction,
                "--vae_encode_tiled",
                "--vae_encode_tile_size",
                str(args.tile_size),
                "--vae_encode_tile_overlap",
                str(args.tile_overlap),
                "--vae_decode_tiled",
                "--vae_decode_tile_size",
                str(args.tile_size),
                "--vae_decode_tile_overlap",
                str(args.tile_overlap),
                "--tensor_offload_device",
                "cpu",
                "--seed",
                "42",
            ]
            print(
                f"[SeedVR2] Restoring {group_rel}: {len(frames)} frames ({w}x{h}) "
                f"model={args.dit_model} batch={eff_batch} blend={args.blend_alpha:.2f}"
            )
            subprocess.run(cmd, check=True)

            restored_pngs = sorted(raw_out_dir.rglob("*.png"))
            if len(restored_pngs) < len(frames):
                print(
                    f"[SeedVR2] WARN: expected {len(frames)} PNGs for {group_rel}, got {len(restored_pngs)}; "
                    "blending matched prefix and preserving originals for any remainder."
                )

            for idx, orig_fp in enumerate(frames):
                dst_fp = out_group_dir / orig_fp.name
                if idx < len(restored_pngs):
                    blend_exact(orig_fp, restored_pngs[idx], dst_fp, args.blend_alpha)
                    restored_count += 1
                else:
                    hardlink_or_copy(orig_fp, dst_fp)
                    fallback_copies += 1

    manifest = {
        "stage": "s03b_seedvr2_restore",
        "status": "completed",
        "dit_model": args.dit_model,
        "model_dir": model_dir,
        "blend_alpha": args.blend_alpha,
        "color_correction": args.color_correction,
        "images_dir": str(dst_root),
        "frames_restored": restored_count,
        "stills_passthrough": passthrough_stills,
        "skipped_unregistered": skipped_unregistered,
        "fallback_originals": fallback_copies,
    }
    Path(args.manifest_out).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[SeedVR2] Done: {restored_count} video frames temporally restored, "
        f"{passthrough_stills} HD stills preserved, {skipped_unregistered} unregistered skipped -> {dst_root}"
    )


if __name__ == "__main__":
    main()
'''


SEEDVR2_LAUNCH_SCRIPT = '''#!/usr/bin/env bash
set -euo pipefail

# Casa3D Stage 3.5 — Post-SfM Temporal Video Restoration via SeedVR2 (ICLR 2026)
# Runs strictly AFTER Stage 3 COLMAP/hloc poses so 3D geometry stays 100% faithful to untouched frames,
# then swaps in conservatively blended (72% restored / 28% original) 4K textures for Stage 4/5.

SRC_IMAGES="{src_images}"
DST_IMAGES="{dst_images}"
SPARSE_DIR="{sparse_dir}"
WORKER="{worker_path}"
MANIFEST_OUT="{manifest_path}"
SEEDVR2_REPO="${{SEEDVR2_REPO:-/opt/SeedVR2}}"
SEEDVR2_PYTHON="${{SEEDVR2_PYTHON:-/opt/seedvr2_venv/bin/python}}"
SEEDVR2_MODEL_DIR="${{SEEDVR2_MODEL_DIR:-${{HF_HOME:-$HOME/.cache/huggingface}}/seedvr2}}"
SEEDVR2_MODEL="${{SEEDVR2_MODEL:-{dit_model}}}"
SEEDVR2_BLEND_ALPHA="${{SEEDVR2_BLEND_ALPHA:-{blend_alpha}}}"
SEEDVR2_BATCH_SIZE="${{SEEDVR2_BATCH_SIZE:-{batch_size}}}"
SEEDVR2_TEMPORAL_OVERLAP="${{SEEDVR2_TEMPORAL_OVERLAP:-{temporal_overlap}}}"
SEEDVR2_ALLOW_SKIP="${{SEEDVR2_ALLOW_SKIP:-0}}"

if [ ! -f "$SEEDVR2_REPO/inference_cli.py" ]; then
  if [ "$SEEDVR2_ALLOW_SKIP" = "1" ]; then
    echo ">>> [SeedVR2] $SEEDVR2_REPO/inference_cli.py absent (SEEDVR2_ALLOW_SKIP=1) -> Stage 4 utilisera 01_ingest/images."
    exit 0
  fi
  echo "ERREUR: SeedVR2 introuvable dans $SEEDVR2_REPO. Lancez deploy/cloud_bootstrap.sh ou definissez SEEDVR2_ALLOW_SKIP=1." >&2
  exit 1
fi

if [ ! -x "$SEEDVR2_PYTHON" ]; then
  SEEDVR2_PYTHON="python3"
fi
mkdir -p "$SEEDVR2_MODEL_DIR"

python3 "$WORKER" \\
  --src-images "$SRC_IMAGES" \\
  --dst-images "$DST_IMAGES" \\
  --manifest-out "$MANIFEST_OUT" \\
  --sparse-dir "$SPARSE_DIR" \\
  --seedvr2-repo "$SEEDVR2_REPO" \\
  --seedvr2-python "$SEEDVR2_PYTHON" \\
  --model-dir "$SEEDVR2_MODEL_DIR" \\
  --dit-model "$SEEDVR2_MODEL" \\
  --blend-alpha "$SEEDVR2_BLEND_ALPHA" \\
  --batch-size "$SEEDVR2_BATCH_SIZE" \\
  --temporal-overlap "$SEEDVR2_TEMPORAL_OVERLAP" \\
  --color-correction wavelet
'''


def run_seedvr2_restore(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Generate (and optionally run) Stage 3.5 post-SfM temporal SeedVR2 video restoration."""
    p = zone.pipeline
    out_dir = workdir / "03b_restored_images"
    out_dir.mkdir(parents=True, exist_ok=True)
    src_images = workdir / "01_ingest" / "images"
    dst_images = out_dir / "images"
    sparse_dir = workdir / "03_poses" / "sparse" / "0"
    manifest_path = out_dir / "restore_manifest.json"
    worker_path = out_dir / "seedvr2_worker.py"
    launch_script = out_dir / "run_seedvr2.sh"

    worker_path.write_text(SEEDVR2_WORKER_SCRIPT, encoding="utf-8")
    worker_path.chmod(0o755)

    launch_script.write_text(
        SEEDVR2_LAUNCH_SCRIPT.format(
            src_images=src_images,
            dst_images=dst_images,
            sparse_dir=sparse_dir,
            worker_path=worker_path,
            manifest_path=manifest_path,
            dit_model=p.seedvr2_model,
            blend_alpha=f"{p.seedvr2_blend_alpha:.2f}",
            batch_size=p.seedvr2_batch_size,
            temporal_overlap=p.seedvr2_temporal_overlap,
        ),
        encoding="utf-8",
    )
    launch_script.chmod(0o755)

    executed = False
    status = "planned" if p.enable_seedvr2_restore else "disabled"
    if not dry_run and p.enable_seedvr2_restore:
        subprocess.run(["bash", str(launch_script)], check=True)
        executed = True
        status = "completed"

    report = {
        "stage": "s03b_seedvr2_restore",
        "zone_id": zone.zone_id,
        "enabled": bool(p.enable_seedvr2_restore),
        "dry_run": dry_run,
        "executed": executed,
        "status": status,
        "dit_model": p.seedvr2_model,
        "blend_alpha": p.seedvr2_blend_alpha,
        "batch_size": p.seedvr2_batch_size,
        "temporal_overlap": p.seedvr2_temporal_overlap,
        "color_correction": "wavelet",
        "vae_tiled": True,
        "preserves_sfm_geometry": True,
        "preserves_hd_stills_untouched": True,
        "src_images": str(src_images),
        "images_dir": str(dst_images),
        "worker_script": str(worker_path),
        "launch_script": str(launch_script),
        "manifest_path": str(manifest_path),
    }
    if not manifest_path.is_file() or dry_run:
        manifest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
