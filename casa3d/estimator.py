"""Hardware, storage, training runtime, and Cloud GPU cost estimator for Casa3D."""

from __future__ import annotations

from dataclasses import dataclass

GPU_PROFILES: dict[str, dict[str, float | str]] = {
    "rtx4090": {
        "label": "NVIDIA RTX 4090 (24 GB)",
        "vram_gb": 24.0,
        "speed_factor": 1.0,
        "hourly_eur": 0.59,
    },
    "l40s": {
        "label": "NVIDIA L40S (48 GB)",
        "vram_gb": 48.0,
        "speed_factor": 1.25,
        "hourly_eur": 1.14,
    },
    "a100": {
        "label": "NVIDIA A100 80GB",
        "vram_gb": 80.0,
        "speed_factor": 1.45,
        "hourly_eur": 1.65,
    },
    "h100": {
        "label": "NVIDIA H100 80GB SXM",
        "vram_gb": 80.0,
        "speed_factor": 2.35,
        "hourly_eur": 2.89,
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


def estimate_build(
    corridor_length_m: float = 450.0,
    gpu_key: str = "rtx4090",
    difix_passes: int = 2,
    include_field_360: bool = False,
) -> BuildEstimate:
    """Estimate compute, memory, file sizes, and cloud GPU cost for a Casablanca boulevard."""
    if gpu_key not in GPU_PROFILES:
        raise ValueError(f"Unknown GPU '{gpu_key}'. Choose from: {', '.join(GPU_PROFILES)}")

    gpu = GPU_PROFILES[gpu_key]
    speed = float(gpu["speed_factor"])
    vram_cap = float(gpu["vram_gb"])
    hourly = float(gpu["hourly_eur"])

    scale = max(0.35, corridor_length_m / 450.0)
    frames = int(round(1600 * scale + (450 if include_field_360 else 0)))
    splats = int(round(3_200_000 * (scale ** 0.88) * (1.15 if include_field_360 else 1.0)))

    # Raw 3DGS PLY (~248 bytes/splat) vs Niantic SPZ v4 (~24 bytes/splat, ~90% smaller)
    ply_mb = (splats * 248) / (1024 * 1024)
    spz_mb = (splats * 24) / (1024 * 1024)

    # gsplat v1.6 MCMC + 3DGUT + PPISP peak VRAM estimate
    peak_vram = round(7.2 + (splats / 1_000_000) * 3.8 + (2.5 if difix_passes > 0 else 0.0), 1)
    fits = peak_vram <= (vram_cap - 1.5)

    stages = {
        "s00_osm_prior": 0.5,
        "s01_video_ingest": round(8.0 * scale, 1),
        "s02_grounded_sam2_mask": round((14.0 * (frames / 1600.0)) / speed, 1),
        "s03_vggt_glomap_poses": round((18.0 * (frames / 1600.0) ** 1.15) / speed, 1),
        "s04_gsplat_3dgut_train": round((26.0 * (splats / 3_200_000)) / speed, 1),
        "s05_difix3d_refine": round((11.0 * difix_passes * scale) / speed, 1),
        "s06_spz_3dtiles_export": round(4.0 * scale, 1),
    }
    total_min = round(sum(stages.values()), 1)
    cost_eur = round((total_min / 60.0) * hourly, 2)

    return BuildEstimate(
        corridor_length_m=corridor_length_m,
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
    )
