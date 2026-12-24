"""Hardware, storage, training runtime, and Cloud GPU cost estimator for Casa3D."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from casa3d.config import ZoneConfig

GPU_PROFILES: dict[str, dict[str, float | str | bool]] = {
    "rtx4090": {
        "label": "NVIDIA RTX 4090 (24 GB — Standard 1080p only)",
        "vram_gb": 24.0,
        "speed_factor": 1.0,
        "hourly_eur": 0.59,
        "has_rt_cores": True,
    },
    "l40s": {
        "label": "NVIDIA L40S (48 GB — RT Cores, Neo-Cloud ULTRA)",
        "vram_gb": 48.0,
        "speed_factor": 1.25,
        "hourly_eur": 1.14,
        "has_rt_cores": True,
    },
    "a100": {
        "label": "NVIDIA A100 80GB (Neo-Cloud ULTRA)",
        "vram_gb": 80.0,
        "speed_factor": 1.45,
        "hourly_eur": 1.65,
        "has_rt_cores": False,
    },
    "h100": {
        "label": "NVIDIA H100 80GB SXM (Neo-Cloud ULTRA)",
        "vram_gb": 80.0,
        "speed_factor": 2.35,
        "hourly_eur": 2.89,
        "has_rt_cores": False,
    },
    "gcp_g4": {
        "label": "GCP g4-standard-48 (RTX PRO 6000 Blackwell 96 GB + RT Cores, Flex-Start)",
        "vram_gb": 96.0,
        "speed_factor": 2.55,
        "hourly_eur": 2.10,
        "has_rt_cores": True,
        "gcp_machine": "g4-standard-48",
        "boot_disk_type": "hyperdisk-balanced",
    },
    "gcp_l4": {
        "label": "GCP g2-standard-8 (NVIDIA L4 24 GB — Standard 1080p only)",
        "vram_gb": 24.0,
        "speed_factor": 0.65,
        "hourly_eur": 0.85,
        "has_rt_cores": True,
        "gcp_machine": "g2-standard-8",
        "boot_disk_type": "pd-ssd",
    },
    "gcp_a100_80": {
        "label": "GCP a2-ultragpu-1g (NVIDIA A100 80 GB)",
        "vram_gb": 80.0,
        "speed_factor": 1.45,
        "hourly_eur": 4.60,
        "has_rt_cores": False,
        "gcp_machine": "a2-ultragpu-1g",
        "boot_disk_type": "pd-ssd",
    },
}


@dataclass
class BuildEstimate:
    corridor_length_m: float
    gpu_key: str
    gpu_label: str
    estimated_frames: int
    estimated_splats: int
    ply_size_mb: float
    spz_size_mb: float
    peak_vram_gb: float
    fits_single_gpu: bool
    stage_minutes: dict[str, float]
    total_minutes: float
    estimated_cloud_cost_eur: float
    quality_profile: str = "standard"
    max_image_width_px: int = 1920
    training_steps: int = 30_000
    peak_host_ram_gb: float = 32.0
    estimated_disk_gb: float = 120.0
    recommended_gpu: str = "l40s"
    vram_notes: str = ""


def _pick_recommended_gpu(peak_vram_gb: float, quality_profile: str) -> str:
    if peak_vram_gb > 44.0:
        return "gcp_g4"
    if quality_profile == "ultra" or peak_vram_gb > 22.0:
        return "gcp_g4 (GCP 96GB+RT) or l40s (48GB)"
    return "l40s or rtx4090"


def estimate_build(
    corridor_length_m: float = 450.0,
    gpu_key: str = "rtx4090",
    difix_passes: int | None = None,
    include_field_360: bool = False,
    *,
    zone: ZoneConfig | None = None,
    quality_profile: str | None = None,
) -> BuildEstimate:
    """Estimate compute, VRAM, host RAM, disk, file sizes, and cloud GPU cost for a Casablanca boulevard."""
    if gpu_key not in GPU_PROFILES:
        raise ValueError(f"Unknown GPU '{gpu_key}'. Choose from: {', '.join(GPU_PROFILES)}")

    gpu = GPU_PROFILES[gpu_key]
    speed = float(gpu["speed_factor"])
    vram_cap = float(gpu["vram_gb"])
    hourly = float(gpu["hourly_eur"])

    if zone is not None:
        eff_length = corridor_length_m if corridor_length_m != 450.0 else zone.corridor_length_m
        profile = quality_profile or zone.pipeline.quality_profile
        base_width = zone.pipeline.max_image_width_px
        if quality_profile == "ultra":
            width_px = max(base_width, 3840)
        elif quality_profile == "standard":
            width_px = min(base_width, 1920)
        else:
            width_px = base_width

        scale = max(0.35, eff_length / max(1.0, zone.corridor_length_m))
        base_frames = zone.pipeline.target_max_frames
        base_splats = zone.pipeline.gsplat_max_splats
        steps = zone.pipeline.gsplat_steps
        passes = zone.pipeline.difix_passes if difix_passes is None else int(difix_passes)

        if quality_profile == "ultra":
            base_frames = max(base_frames, 3000)
            base_splats = max(base_splats, 6_500_000)
            steps = max(steps, 45_000)
            if difix_passes is None:
                passes = max(passes, 3)
        elif quality_profile == "standard":
            base_frames = min(base_frames, 1800)
            base_splats = min(base_splats, 3_500_000)
            steps = min(steps, 30_000)
            if difix_passes is None:
                passes = min(passes, 2)

        frames = int(round(base_frames * scale + (450 if include_field_360 else 0)))
        splats = int(round(base_splats * (scale ** 0.85) * (1.10 if include_field_360 else 1.0)))
    else:
        eff_length = corridor_length_m
        profile = quality_profile or "standard"
        scale = max(0.35, eff_length / 450.0)
        if profile == "ultra":
            width_px = 3840
            frames = int(round(3000 * scale + (450 if include_field_360 else 0)))
            splats = int(round(6_500_000 * (scale ** 0.85) * (1.10 if include_field_360 else 1.0)))
            steps = 45_000
            passes = 3 if difix_passes is None else int(difix_passes)
        else:
            width_px = 1920
            frames = int(round(1600 * scale + (450 if include_field_360 else 0)))
            splats = int(round(3_200_000 * (scale ** 0.88) * (1.15 if include_field_360 else 1.0)))
            steps = 30_000
            passes = 2 if difix_passes is None else int(difix_passes)

    # Raw 3DGS PLY (~248 bytes/splat) vs Niantic SPZ v4 (~24 bytes/splat, ~90% smaller)
    ply_mb = (splats * 248) / (1024 * 1024)
    spz_mb = (splats * 24) / (1024 * 1024)

    # Real VRAM envelope for gsplat v1.6+ MCMC + 3DGUT + PPISP + DA3 depth:
    # 4K (--data_factor 1, 3840x2160) has 4x pixel buffers/radix-sort tiles vs 1080p.
    # At 6.5M splats @ 4K with --packed --sh_fp16 --visible_adam --eval_steps -1: ~32-38 GB peak
    # (unpacked + 4K eval LPIPS spikes past 38-42 GB -> OOM on 24GB GPUs).
    res_factor = (width_px / 1920.0) ** 2
    splat_m = splats / 1_000_000.0
    base_vram = 4.2
    splat_state_vram = splat_m * (1.85 + 0.35 * res_factor)
    framebuffer_vram = 2.2 * res_factor
    difix_overhead_vram = 2.0 if passes > 0 else 0.0
    peak_vram = round(base_vram + splat_state_vram + framebuffer_vram + difix_overhead_vram, 1)
    fits = peak_vram <= (vram_cap - 1.5)

    # Host RAM (without --cache_images, which would add ~75 GB at 4K x 3000 frames) and peak disk
    peak_host_ram_gb = round(
        max(32.0, 22.0 + (frames / 1000.0) * (11.0 if width_px >= 3000 else 5.5)),
        1,
    )
    raw_frame_gb = frames * (0.048 if width_px >= 3000 else 0.016)
    da3_depth_gb = frames * (0.016 if width_px >= 3000 else 0.005)
    ckpt_and_export_gb = (ply_mb * 6.5) / 1024.0
    estimated_disk_gb = round(45.0 + raw_frame_gb + da3_depth_gb + ckpt_and_export_gb, 1)

    # Realistic end-to-end runtime (ULTRA 4K/6.5M/45k/3x Difix = ~2.5-4.5h on G4/H100/L40S)
    res_time_factor = 0.55 + 0.45 * (width_px / 1920.0)
    corridor_scale = max(0.35, eff_length / 450.0)
    stages = {
        "s00_osm_prior": 0.5,
        "s01_video_ingest": round((10.0 + 6.5 * (width_px / 1920.0)) * corridor_scale, 1),
        "s02_grounded_sam2_mask": round(
            (18.0 * (frames / 1600.0) * (0.7 + 0.3 * (width_px / 1920.0))) / speed, 1
        ),
        "s03_hloc_colmap4_poses": round((24.0 * (frames / 1600.0) ** 1.15) / speed, 1),
        "s04_da3_gsplat_train": round(
            (32.0 * (splats / 3_200_000.0) * (steps / 30_000.0) * res_time_factor) / speed, 1
        ),
        "s05_difix3d_refine": round(
            (16.0 * passes * corridor_scale * (0.75 + 0.25 * (width_px / 1920.0))) / speed, 1
        ),
        "s06_spz_rad_3dtiles_export": round(7.5 * (splats / 3_200_000.0), 1),
    }
    total_min = round(sum(stages.values()), 1)
    cost_eur = round((total_min / 60.0) * hourly, 2)

    recommended = _pick_recommended_gpu(peak_vram, profile)
    if not fits:
        vram_notes = (
            f"OOM RISK on {gpu_key} ({vram_cap:.0f} GB < {peak_vram:.1f} GB peak for {profile.upper()} "
            f"{width_px}px / {splat_m:.1f}M splats). Use {recommended}, or pass --quality standard "
            f"(1080p / <=3.5M splats) or --patch_size 1024."
        )
    else:
        vram_notes = (
            f"Fits single {gpu_key} ({vram_cap:.0f} GB) with --packed --sh_fp16 --visible_adam --eval_steps -1. "
            f"Keep --cache_images OFF at 4K (saves ~75 GB host RAM); provision >= {max(400, int(estimated_disk_gb * 2))} GB disk."
        )

    return BuildEstimate(
        corridor_length_m=eff_length,
        gpu_key=gpu_key,
        gpu_label=str(gpu["label"]),
        estimated_frames=frames,
        estimated_splats=splats,
        ply_size_mb=round(ply_mb, 1),
        spz_size_mb=round(spz_mb, 1),
        peak_vram_gb=peak_vram,
        fits_single_gpu=fits,
        stage_minutes=stages,
        total_minutes=total_min,
        estimated_cloud_cost_eur=cost_eur,
        quality_profile=profile,
        max_image_width_px=width_px,
        training_steps=steps,
        peak_host_ram_gb=peak_host_ram_gb,
        estimated_disk_gb=estimated_disk_gb,
        recommended_gpu=recommended,
        vram_notes=vram_notes,
    )
