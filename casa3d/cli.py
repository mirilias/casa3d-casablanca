"""Unified Command-Line Interface for the Casa3D Casablanca 3DGS Pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from casa3d import __version__
from casa3d.config import ZoneConfig, list_zones, load_zone_config
from casa3d.estimator import GPU_PROFILES, estimate_build
from casa3d.stages import (
    run_difix_refine,
    run_dynamic_mask,
    run_export_tiles,
    run_osm_prior,
    run_pose_align,
    run_seedvr2_restore,
    run_train_3dgut,
    run_video_ingest,
)


def _default_workdir(zone_id: str) -> Path:
    return Path("runs") / zone_id


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="casa3d",
        description=f"Casa3D v{__version__} ONLINE-MAX — Pipeline 2026 de reconstruction 3D 360° hyper-realiste de Casablanca (Maarif & Anfa)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("zones", help="Lister les boulevards / zones pre-configurees")

    p_est = sub.add_parser("estimate", help="Estimer VRAM, RAM, disque, poids SPZ/PLY, duree et cout GPU Cloud")
    p_est.add_argument("--zone", default="twin_center_massira", help="ID de zone ou chemin JSON")
    p_est.add_argument("--length", type=float, default=None, help="Longueur du boulevard en metres (override)")
    p_est.add_argument("--gpu", choices=sorted(GPU_PROFILES.keys()), default="gcp_g4")
    p_est.add_argument(
        "--quality",
        choices=["standard", "ultra", "max"],
        default=None,
        help="Profil de qualite (standard=1080p/3.5M | ultra=4K/6.5M/45k/SeedVR2-3B | max=4K/10M/60k/SeedVR2-7B/4x Difix+Fixer)",
    )
    p_est.add_argument(
        "--difix-passes",
        type=int,
        default=None,
        help="Nombre de passes Difix3D+/Fixer (defaut: profil de la zone)",
    )
    p_est.add_argument("--field-360", action="store_true", help="Inclure une capture terrain 360 complementaire")

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--zone", default="twin_center_massira", help="ID de zone (twin_center_massira | casa_anfa_cfc) ou fichier JSON")
        sp.add_argument("--workdir", type=Path, default=None, help="Dossier de sortie (defaut: runs/<zone_id>)")
        sp.add_argument("--live", action="store_true", help="Executer reellement les binaires GPU/yt-dlp (sinon mode dry-run / generation scripts)")
        sp.add_argument("--offline", action="store_true", help="Ne pas contacter l'API Overpass OSM (utiliser les reperes integres)")
        sp.add_argument(
            "--quality",
            choices=["standard", "ultra", "max"],
            default=None,
            help="Profil de qualite (standard=1080p/3.5M | ultra=4K/6.5M/45k | max=4K/10M/60k/SeedVR2-7B/4x Fixer)",
        )
        sp.add_argument("--cookies", type=Path, default=None, help="Fichier cookies.txt pour yt-dlp sur VM Cloud")

    def _add_trainer_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--trainer",
            choices=["gsplat", "3dgrut", "3dgrt"],
            default=None,
            help="Forcer le backend d'entrainement 3DGS (gsplat | 3dgrut | 3dgrt)",
        )

    p_run = sub.add_parser("run", help="Executer tout le pipeline (Etapes 0 -> 6 incluant 3.5 SeedVR2)")
    _add_common(p_run)
    _add_trainer_arg(p_run)
    p_run.add_argument("--gcp", type=Path, default=None, help="Fichier JSON de points de controle Sim(3) (optionnel)")

    for name, desc in [
        ("osm", "Etape 0: Empreintes OSM 3D + maillage OBJ metrique + ancre Cesium"),
        ("ingest", "Etape 1: Telechargement 4K SDR/HDR-safe YouTube + photos HD & depliage 360°->pinhole (Mapillary/Panoramax/KartaView/Wikimedia/Flickr)"),
        ("mask", "Etape 2: Masquage dynamique IA (Grounded-SAM 2 + SegFormer ciel 0px)"),
        ("poses", "Etape 3: Poses multi-videos (hloc ALIKED+LightGlue+RoMa v2 + COLMAP 4.2 global_mapper) + Sim(3)"),
        ("restore", "Etape 3.5: Restauration video temporelle post-SfM SeedVR2 (ICLR 2026) avec mix conservateur"),
        ("train", "Etape 4: Entrainement gsplat 3DGUT / 3DGRUT + Solar Core + LPIPS/Edge Finisher + PPISP + DA3 + normales DSINE"),
        ("refine", "Etape 5: Raffinage generatif 360° NVIDIA Difix3D+ (difix_ref) + NVIDIA Fixer (Cosmos V2)"),
        ("export", "Etape 6: Export ENU->RUB, SPZ v4, Spark 2.4 RAD LoD, OGC 3D Tiles 1.1, UE 5.8 et Viewer 360°"),
    ]:
        sp = sub.add_parser(name, help=desc)
        _add_common(sp)
        if name == "poses":
            sp.add_argument("--gcp", type=Path, default=None, help="Fichier JSON de points de controle Sim(3)")
        if name == "train":
            _add_trainer_arg(sp)

    return parser


def _apply_quality_override(zone: ZoneConfig, quality: str | None) -> None:
    if quality == "max":
        zone.pipeline.quality_profile = "max"
        zone.pipeline.max_image_width_px = 3840
        zone.pipeline.target_max_frames = max(zone.pipeline.target_max_frames, 4000)
        zone.pipeline.gsplat_max_splats = max(zone.pipeline.gsplat_max_splats, 10_000_000)
        zone.pipeline.gsplat_steps = max(zone.pipeline.gsplat_steps, 60_000)
        zone.pipeline.difix_passes = max(zone.pipeline.difix_passes, 4)
        zone.pipeline.difix_novel_views = max(zone.pipeline.difix_novel_views, 128)
        zone.pipeline.enable_pano360_reproject = True
        zone.pipeline.pano360_max_panos = max(zone.pipeline.pano360_max_panos, 60)
        zone.pipeline.enable_seedvr2_restore = True
        zone.pipeline.seedvr2_model = "seedvr2_ema_7b_fp16.safetensors"
        zone.pipeline.enable_solar_photometric_core = True
        zone.pipeline.enable_normal_prior = True
        zone.pipeline.normal_loss_lambda = max(zone.pipeline.normal_loss_lambda, 0.05)
        zone.pipeline.enable_lpips_edge_finisher = True
        zone.pipeline.lpips_loss_lambda = max(zone.pipeline.lpips_loss_lambda, 0.06)
        zone.pipeline.edge_loss_lambda = max(zone.pipeline.edge_loss_lambda, 0.04)
        zone.pipeline.enable_360_difix_sweeps = True
        zone.pipeline.enable_cosmos_fixer_final_pass = True
    elif quality == "ultra":
        zone.pipeline.quality_profile = "ultra"
        zone.pipeline.max_image_width_px = 3840
        zone.pipeline.target_max_frames = max(zone.pipeline.target_max_frames, 3200)
        zone.pipeline.gsplat_max_splats = max(zone.pipeline.gsplat_max_splats, 6_500_000)
        zone.pipeline.gsplat_steps = max(zone.pipeline.gsplat_steps, 45_000)
        zone.pipeline.difix_passes = max(zone.pipeline.difix_passes, 3)
        zone.pipeline.difix_novel_views = max(zone.pipeline.difix_novel_views, 96)
        zone.pipeline.enable_pano360_reproject = True
        zone.pipeline.enable_seedvr2_restore = True
        zone.pipeline.enable_solar_photometric_core = True
        zone.pipeline.enable_normal_prior = True
        zone.pipeline.enable_lpips_edge_finisher = True
        zone.pipeline.enable_360_difix_sweeps = True
    elif quality == "standard":
        zone.pipeline.quality_profile = "standard"
        zone.pipeline.max_image_width_px = 1920
        zone.pipeline.target_max_frames = min(zone.pipeline.target_max_frames, 1800)
        zone.pipeline.gsplat_max_splats = min(zone.pipeline.gsplat_max_splats, 3_500_000)
        zone.pipeline.gsplat_steps = min(zone.pipeline.gsplat_steps, 30_000)
        zone.pipeline.difix_passes = min(zone.pipeline.difix_passes, 2)
        zone.pipeline.difix_novel_views = min(zone.pipeline.difix_novel_views, 48)
        zone.pipeline.pano360_max_panos = min(zone.pipeline.pano360_max_panos, 20)
        zone.pipeline.enable_seedvr2_restore = False
        zone.pipeline.enable_cosmos_fixer_final_pass = False
        zone.pipeline.normal_loss_lambda = min(zone.pipeline.normal_loss_lambda, 0.03)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "zones":
        payload = [
            {
                "zone_id": z.zone_id,
                "name": z.name,
                "district": z.district,
                "corridor_length_m": z.corridor_length_m,
                "quality_profile": z.pipeline.quality_profile,
                "youtube_sources": len(z.youtube_sources),
                "origin_wgs84": asdict(z.origin_wgs84),
            }
            for z in list_zones()
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "estimate":
        zone = load_zone_config(args.zone)
        length = args.length if args.length is not None else zone.corridor_length_m
        est = estimate_build(
            corridor_length_m=length,
            gpu_key=args.gpu,
            difix_passes=args.difix_passes,
            include_field_360=args.field_360,
            zone=zone,
            quality_profile=args.quality,
        )
        print(json.dumps(asdict(est), indent=2, ensure_ascii=False))
        return 0

    zone = load_zone_config(args.zone)
    _apply_quality_override(zone, args.quality)
    trainer_override = getattr(args, "trainer", None)
    if trainer_override:
        zone.pipeline.trainer_backend = trainer_override
        zone.validate()
    workdir = args.workdir or _default_workdir(zone.zone_id)
    dry_run = not args.live

    if args.command == "osm":
        res = run_osm_prior(zone, workdir, offline=args.offline)
    elif args.command == "ingest":
        res = run_video_ingest(zone, workdir, dry_run=dry_run, cookies_file=args.cookies)
    elif args.command == "mask":
        res = run_dynamic_mask(zone, workdir, dry_run=dry_run)
    elif args.command == "poses":
        res = run_pose_align(zone, workdir, dry_run=dry_run, control_points_path=args.gcp)
    elif args.command == "restore":
        res = run_seedvr2_restore(zone, workdir, dry_run=dry_run)
    elif args.command == "train":
        res = run_train_3dgut(zone, workdir, dry_run=dry_run)
    elif args.command == "refine":
        res = run_difix_refine(zone, workdir, dry_run=dry_run)
    elif args.command == "export":
        res = run_export_tiles(zone, workdir, dry_run=dry_run)
    elif args.command == "run":
        res = {
            "zone_id": zone.zone_id,
            "quality_profile": zone.pipeline.quality_profile,
            "trainer_backend": zone.pipeline.trainer_backend,
            "workdir": str(workdir),
            "dry_run": dry_run,
            "stages": [
                run_osm_prior(zone, workdir, offline=args.offline),
                run_video_ingest(zone, workdir, dry_run=dry_run, cookies_file=args.cookies),
                run_dynamic_mask(zone, workdir, dry_run=dry_run),
                run_pose_align(zone, workdir, dry_run=dry_run, control_points_path=args.gcp),
                run_seedvr2_restore(zone, workdir, dry_run=dry_run),
                run_train_3dgut(zone, workdir, dry_run=dry_run),
                run_difix_refine(zone, workdir, dry_run=dry_run),
                run_export_tiles(zone, workdir, dry_run=dry_run),
            ],
        }
        (workdir / "pipeline_summary.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    else:
        parser.error(f"Unknown command: {args.command}")

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
