"""Configuration schema, loading, and validation for Casa3D zones."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GeoOrigin:
    lat: float
    lon: float
    alt: float
    label: str = ""


@dataclass
class BoundingBox:
    south: float
    west: float
    north: float
    east: float

    def validate(self) -> None:
        if not (-90.0 <= self.south < self.north <= 90.0):
            raise ValueError(f"Invalid latitude bounds: {self.south}..{self.north}")
        if not (-180.0 <= self.west < self.east <= 180.0):
            raise ValueError(f"Invalid longitude bounds: {self.west}..{self.east}")


@dataclass
class Landmark:
    id: str
    name: str
    lat: float
    lon: float
    height_m: float
    footprint_m: tuple[float, float]
    category: str = "building"


@dataclass
class YouTubeSource:
    id: str
    title: str
    url: str
    modality: str  # walking | driving | cycling | drone
    camera_group: str
    resolution: str
    segments: list[str]
    fps_extract: float = 2.0
    weight: float = 1.0
    photometric_role: str = "support"  # hero_core | drone_core | support
    rgb_loss_weight: float = 1.0
    notes: str = ""


@dataclass
class CameraPreset:
    id: str
    name: str
    position_enu: tuple[float, float, float]
    target_enu: tuple[float, float, float]
    fov: float = 50.0


@dataclass
class PipelineParams:
    quality_profile: str = "standard"  # standard | ultra | max
    max_image_width_px: int = 1920
    target_max_frames: int = 1800
    min_sharpness_laplacian: float = 65.0
    enable_mapillary_stills: bool = True
    enable_wikimedia_stills: bool = True
    enable_kartaview_stills: bool = True
    enable_panoramax_stills: bool = True
    enable_flickr_stills: bool = True
    enable_pano360_reproject: bool = True
    pano360_out_size_px: int = 1280
    pano360_max_panos: int = 40
    mapillary_min_megapixels: float = 4.0
    enable_seedvr2_restore: bool = False
    seedvr2_model: str = "seedvr2_ema_3b_fp16.safetensors"
    seedvr2_blend_alpha: float = 0.72
    seedvr2_batch_size: int = 13
    seedvr2_temporal_overlap: int = 3
    dynamic_mask_prompts: list[str] = field(default_factory=list)
    mask_dilation_px: int = 14
    sfm_backend: str = "colmap_global"  # colmap_global | glomap | colmap_incremental
    feature_matcher: str = "hloc_aliked_lightglue"
    pose_init_model: str = "vggt"
    trainer_backend: str = "gsplat"  # gsplat | 3dgrut | 3dgrt
    gsplat_strategy: str = "mcmc"
    gsplat_max_splats: int = 3_500_000
    gsplat_steps: int = 30_000
    enable_3dgut: bool = True
    enable_ppisp: bool = True
    enable_depth_loss: bool = True
    enable_da3_depth: bool = True
    enable_normal_prior: bool = True
    normal_loss_lambda: float = 0.04
    normal_start_step: int = 3000
    enable_sky_alpha_loss: bool = True
    enable_solar_photometric_core: bool = True
    enable_lpips_edge_finisher: bool = True
    lpips_loss_lambda: float = 0.05
    edge_loss_lambda: float = 0.03
    finisher_start_frac: float = 0.72
    coarse_to_fine: bool = True
    difix_passes: int = 2
    difix_novel_views: int = 48
    difix_model: str = "nvidia/difix_ref"
    enable_360_difix_sweeps: bool = True
    enable_cosmos_fixer_final_pass: bool = False
    export_formats: list[str] = field(default_factory=lambda: ["ply", "spz", "rad", "3dtiles"])


@dataclass
class ZoneConfig:
    zone_id: str
    name: str
    district: str
    description: str
    origin_wgs84: GeoOrigin
    bbox_wgs84: BoundingBox
    corridor_length_m: float
    corridor_width_m: float
    landmarks: list[Landmark]
    youtube_sources: list[YouTubeSource]
    pipeline: PipelineParams
    camera_presets: list[CameraPreset]

    def validate(self) -> None:
        self.bbox_wgs84.validate()
        if not self.youtube_sources:
            raise ValueError(f"Zone '{self.zone_id}' has no youtube_sources configured.")
        valid_modalities = {"walking", "driving", "cycling", "drone", "field_360"}
        valid_roles = {"hero_core", "drone_core", "support"}
        for src in self.youtube_sources:
            if src.modality not in valid_modalities:
                raise ValueError(f"Unsupported modality '{src.modality}' in source '{src.id}'")
            if src.fps_extract <= 0:
                raise ValueError(f"fps_extract must be positive in source '{src.id}'")
            if src.photometric_role not in valid_roles:
                raise ValueError(f"Unsupported photometric_role '{src.photometric_role}' in source '{src.id}'")
            if src.rgb_loss_weight <= 0.0:
                raise ValueError(f"rgb_loss_weight must be positive in source '{src.id}'")
        valid_profiles = {"standard", "ultra", "max"}
        if self.pipeline.quality_profile not in valid_profiles:
            raise ValueError(
                f"Unsupported quality_profile '{self.pipeline.quality_profile}'. Choose from: {', '.join(sorted(valid_profiles))}"
            )
        if not (0.0 <= self.pipeline.seedvr2_blend_alpha <= 1.0):
            raise ValueError("seedvr2_blend_alpha must be in [0.0, 1.0].")
        if not (0.0 <= self.pipeline.finisher_start_frac <= 1.0):
            raise ValueError("finisher_start_frac must be in [0.0, 1.0].")
        if self.pipeline.pano360_out_size_px < 256:
            raise ValueError("pano360_out_size_px must be >= 256.")
        if self.pipeline.normal_loss_lambda < 0.0:
            raise ValueError("normal_loss_lambda must be >= 0.0.")
        valid_sfm = {"colmap_global", "glomap", "colmap_incremental", "colmap"}
        if self.pipeline.sfm_backend not in valid_sfm:
            raise ValueError(
                f"Unsupported sfm_backend '{self.pipeline.sfm_backend}'. Choose from: {', '.join(sorted(valid_sfm))}"
            )
        valid_trainers = {"gsplat", "3dgrut", "3dgrt"}
        if self.pipeline.trainer_backend not in valid_trainers:
            raise ValueError(
                f"Unsupported trainer_backend '{self.pipeline.trainer_backend}'. Choose from: {', '.join(sorted(valid_trainers))}"
            )
        if self.pipeline.gsplat_steps < 1000:
            raise ValueError("gsplat_steps should be >= 1000 for photorealistic convergence.")


def _parse_zone(raw: dict[str, Any]) -> ZoneConfig:
    origin = GeoOrigin(**raw["origin_wgs84"])
    bbox = BoundingBox(**raw["bbox_wgs84"])
    landmarks = [
        Landmark(
            id=lm["id"],
            name=lm["name"],
            lat=float(lm["lat"]),
            lon=float(lm["lon"]),
            height_m=float(lm["height_m"]),
            footprint_m=(float(lm["footprint_m"][0]), float(lm["footprint_m"][1])),
            category=lm.get("category", "building"),
        )
        for lm in raw.get("landmarks", [])
    ]
    sources = [YouTubeSource(**s) for s in raw.get("youtube_sources", [])]
    presets = [
        CameraPreset(
            id=p["id"],
            name=p["name"],
            position_enu=tuple(float(v) for v in p["position_enu"]),  # type: ignore[arg-type]
            target_enu=tuple(float(v) for v in p["target_enu"]),  # type: ignore[arg-type]
            fov=float(p.get("fov", 50.0)),
        )
        for p in raw.get("camera_presets", [])
    ]
    pipeline = PipelineParams(**raw.get("pipeline", {}))
    cfg = ZoneConfig(
        zone_id=raw["zone_id"],
        name=raw["name"],
        district=raw["district"],
        description=raw["description"],
        origin_wgs84=origin,
        bbox_wgs84=bbox,
        corridor_length_m=float(raw["corridor_length_m"]),
        corridor_width_m=float(raw["corridor_width_m"]),
        landmarks=landmarks,
        youtube_sources=sources,
        pipeline=pipeline,
        camera_presets=presets,
    )
    cfg.validate()
    return cfg


def load_zone_config(path_or_id: str | Path, config_dir: Path | None = None) -> ZoneConfig:
    """Load a ZoneConfig from an explicit JSON path or a zone_id inside configs/."""
    candidate = Path(path_or_id)
    if candidate.is_file():
        data = json.loads(candidate.read_text(encoding="utf-8"))
        return _parse_zone(data)

    base = config_dir or (Path(__file__).resolve().parent.parent / "configs")
    resolved = base / f"{path_or_id}.json"
    if not resolved.is_file():
        available = sorted(p.stem for p in base.glob("*.json"))
        raise FileNotFoundError(
            f"Zone config '{path_or_id}' not found. Available zones: {', '.join(available)}"
        )
    data = json.loads(resolved.read_text(encoding="utf-8"))
    return _parse_zone(data)


def list_zones(config_dir: Path | None = None) -> list[ZoneConfig]:
    base = config_dir or (Path(__file__).resolve().parent.parent / "configs")
    return [load_zone_config(p) for p in sorted(base.glob("*.json"))]
