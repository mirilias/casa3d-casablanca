"""Unified Command-Line Interface for the Casa3D Casablanca 3DGS Pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from casa3d.config import list_zones, load_zone_config
from casa3d.estimator import GPU_PROFILES, estimate_build
from casa3d.stages import (
    run_difix_refine,
    run_dynamic_mask,
    run_export_tiles,
    run_osm_prior,
    run_pose_align,
    run_train_3dgut,
    run_video_ingest,
)


def _default_workdir(zone_id: str) -> Path:
    return Path("runs") / zone_id


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="casa3d",
        description="Casa3D — Pipeline 2026 de reconstruction 3D Gaussian Splatting de Casablanca (Maarif & Anfa)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("zones", help="Lister les boulevards / zones pre-configurees")

    p_est = sub.add_parser("estimate", help="Estimer VRAM, poids SPZ/PLY, duree et cout GPU Cloud")
    p_est.add_argument("--zone", default="twin_center_massira", help="ID de zone ou chemin JSON")
    p_est.add_argument("--length", type=float, default=None, help="Longueur du boulevard en metres (override)")
    p_est.add_argument("--gpu", choices=sorted(GPU_PROFILES.keys()), default="rtx4090")
    p_est.add_argument("--difix-passes", type=int, default=2)
    p_est.add_argument("--field-360", action="store_true", help="Inclure une capture terrain 360 complementaire")

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--zone", default="twin_center_massira", help="ID de zone (twin_center_massira | casa_anfa_cfc) ou fichier JSON")
        sp.add_argument("--workdir", type=Path, default=None, help="Dossier de sortie (defaut: runs/<zone_id>)")
        sp.add_argument("--live", action="store_true", help="Executer reellement les binaires GPU/yt-dlp (sinon mode dry-run / generation scripts)")
        sp.add_argument("--offline", action="store_true", help="Ne pas contacter l'API Overpass OSM (utiliser les reperes integres)")
        sp.add_argument("--quality", choices=["standard", "ultra"], default=None, help="Forcer le profil de qualite (standard=1080p/3.5M splats | ultra=4K natif/6.5M splats/3x Difix3D+)")
        sp.add_argument("--cookies", type=Path, default=None, help="Fichier cookies.txt pour yt-dlp sur VM Cloud")

    p_run = sub.add_parser("run", help="Executer tout le pipeline (Etapes 0 -> 6)")
    _add_common(p_run)
    p_run.add_argument("--gcp", type=Path, default=None, help="Fichier JSON de points de controle Sim(3) (optionnel)")

    for name, desc in [
        ("osm", "Etape 0: Empreintes OSM 3D + maillage OBJ metrique + ancre Cesium"),
        ("ingest", "Etape 1: Telechargement 4K YouTube + photos HD Mapillary/Wikimedia + filtrage nettete"),
        ("mask", "Etape 2: Masquage dynamique IA (Grounded-SAM 2)"),
        ("poses", "Etape 3: Poses multi-videos (GLOMAP/VGGT) + alignement Sim(3)"),
        ("train", "Etape 4: Entrainement gsplat 3DGUT + MCMC + PPISP"),
        ("refine", "Etape 5: Raffinage generatif NVIDIA Difix3D+ / Fixer"),
        ("export", "Etape 6: Export SPZ, OGC 3D Tiles 2.0, UE5 et Viewer Spark 2.0"),
    ]:
        sp = sub.add_parser(name, help=desc)
        _add_common(sp)
        if name == "poses":
            sp.add_argument("--gcp", type=Path, default=None, help="Fichier JSON de points de controle Sim(3)")

    return parser


def _apply_quality_override(zone, quality: str | None) -> None:
    if quality == "ultra":
        zone.pipeline.quality_profile = "ultra"
        zone.pipeline.max_image_width_px = 3840
        zone.pipeline.target_max_frames = max(zone.pipeline.target_max_frames, 3000)
        zone.pipeline.gsplat_max_splats = max(zone.pipeline.gsplat_max_splats, 6_500_000)
        zone.pipeline.gsplat_steps = max(zone.pipeline.gsplat_steps, 45_000)
        zone.pipeline.difix_passes = max(zone.pipeline.difix_passes, 3)
        zone.pipeline.difix_novel_views = max(zone.pipeline.difix_novel_views, 96)
    elif quality == "standard":
        zone.pipeline.quality_profile = "standard"
        zone.pipeline.max_image_width_px = 1920
        zone.pipeline.target_max_frames = min(zone.pipeline.target_max_frames, 1800)
        zone.pipeline.gsplat_max_splats = min(zone.pipeline.gsplat_max_splats, 3_500_000)
        zone.pipeline.gsplat_steps = min(zone.pipeline.gsplat_steps, 30_000)
        zone.pipeline.difix_passes = min(zone.pipeline.difix_passes, 2)
        zone.pipeline.difix_novel_views = min(zone.pipeline.difix_novel_views, 48)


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
        )
        print(json.dumps(asdict(est), indent=2, ensure_ascii=False))
        return 0

    zone = load_zone_config(args.zone)
    _apply_quality_override(zone, args.quality)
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
            "workdir": str(workdir),
            "dry_run": dry_run,
            "stages": [
                run_osm_prior(zone, workdir, offline=args.offline),
                run_video_ingest(zone, workdir, dry_run=dry_run, cookies_file=args.cookies),
                run_dynamic_mask(zone, workdir, dry_run=dry_run),
                run_pose_align(zone, workdir, dry_run=dry_run, control_points_path=args.gcp),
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
