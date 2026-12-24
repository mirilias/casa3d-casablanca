"""Stage 3: Multi-video pose recovery (VGGT / GLOMAP / COLMAP) and Sim(3) Casablanca metric alignment."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from casa3d.config import ZoneConfig
from casa3d.geo import estimate_sim3_umeyama, wgs84_to_enu


def _build_sfm_script(zone: ZoneConfig, workdir: Path) -> str:
    images_dir = workdir / "01_ingest" / "images"
    masks_dir = workdir / "02_masks" / "masks"
    pose_dir = workdir / "03_poses"
    db_path = pose_dir / "colmap.db"
    sparse_dir = pose_dir / "sparse"

    max_features = 16384 if zone.pipeline.quality_profile == "ultra" else 12288
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'mkdir -p "{sparse_dir}"',
        "",
        f"# Casa3D Stage 3 ({zone.pipeline.quality_profile.upper()}) — Pose estimation multi-cameras (Walking + Driving + Drone + Stills HD)",
        "# Chaque sous-dossier de images/ (camera_group) recoit ses propres parametres intrinseques OPENCV.",
        f'colmap feature_extractor \\',
        f'  --database_path "{db_path}" \\',
        f'  --image_path "{images_dir}" \\',
        f'  --ImageReader.mask_path "{masks_dir}" \\',
        "  --ImageReader.camera_model OPENCV \\",
        "  --ImageReader.single_camera_per_folder 1 \\",
        f"  --SiftExtraction.max_num_features {max_features} \\",
        "  --SiftExtraction.estimate_affine_shape 1 \\",
        "  --SiftExtraction.domain_size_pooling 1",
        "",
        "# Vocab-tree + sequential matching hybride pour relier videos sol et drone",
        f'colmap sequential_matcher --database_path "{db_path}" --SequentialMatching.overlap 18 --SequentialMatching.loop_detection 0',
        f'colmap exhaustive_matcher --database_path "{db_path}" --SiftMatching.guided_matching 1',
        "",
    ]

    if zone.pipeline.sfm_backend == "glomap":
        lines.extend(
            [
                "# GLOMAP: Global SfM (10x plus rapide et plus stable sur de longs boulevards que COLMAP incremental)",
                f'glomap mapper \\',
                f'  --database_path "{db_path}" \\',
                f'  --image_path "{images_dir}" \\',
                f'  --output_path "{sparse_dir}"',
            ]
        )
    else:
        lines.extend(
            [
                f'colmap mapper \\',
                f'  --database_path "{db_path}" \\',
                f'  --image_path "{images_dir}" \\',
                f'  --output_path "{sparse_dir}"',
            ]
        )

    lines.extend(
        [
            "",
            "# Alternative feed-forward sans COLMAP sur jonctions difficiles (ex: Sol <-> Drone):",
            f'# python -m vggt_x.run --images "{images_dir}" --masks "{masks_dir}" --out "{sparse_dir}/0"',
        ]
    )
    return "\n".join(lines) + "\n"


def run_pose_align(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
    control_points_path: Path | None = None,
) -> dict[str, Any]:
    """Prepare/run GLOMAP+COLMAP pose recovery and compute metric Sim(3) alignment to Casablanca ENU."""
    pose_dir = workdir / "03_poses"
    pose_dir.mkdir(parents=True, exist_ok=True)

    sfm_script = pose_dir / "run_sfm_glomap.sh"
    sfm_script.write_text(_build_sfm_script(zone, workdir), encoding="utf-8")
    sfm_script.chmod(0o755)

    # Create template control_points.json mapping SfM 3D picks -> real Casablanca ENU landmarks
    gcp_template_path = pose_dir / "gcp_template.json"
    template_entries = []
    for lm in zone.landmarks[:4]:
        e, n, u = wgs84_to_enu(lm.lat, lm.lon, zone.origin_wgs84.alt, zone.origin_wgs84)
        template_entries.append(
            {
                "landmark_id": lm.id,
                "name": lm.name,
                "target_enu_m": [round(e, 3), round(n, 3), round(u + lm.height_m, 3)],
                "sfm_point_xyz": None,
                "hint": "Relevez les coordonnees [x, y, z] du sommet de ce repere dans le nuage sparse COLMAP/GLOMAP.",
            }
        )
    gcp_template_path.write_text(
        json.dumps({"zone_id": zone.zone_id, "control_points": template_entries}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    executed = False
    if not dry_run:
        if not shutil.which("colmap"):
            raise RuntimeError("COLMAP binary not found on PATH. Install COLMAP + GLOMAP or run --dry-run.")
        subprocess.run(["bash", str(sfm_script)], check=True)
        executed = True

    sim3_summary: dict[str, Any] | None = None
    if control_points_path and control_points_path.is_file():
        gcp_data = json.loads(control_points_path.read_text(encoding="utf-8"))
        src_pts = [tuple(float(v) for v in c["sfm_point_xyz"]) for c in gcp_data["control_points"] if c.get("sfm_point_xyz")]
        dst_pts = [tuple(float(v) for v in c["target_enu_m"]) for c in gcp_data["control_points"] if c.get("sfm_point_xyz")]
        if len(src_pts) >= 3:
            tf = estimate_sim3_umeyama(src_pts, dst_pts)  # type: ignore[arg-type]
            sim3_summary = {
                "scale": round(tf.scale, 6),
                "rotation": tf.rotation,
                "translation": [round(v, 4) for v in tf.translation],
                "matrix_4x4": tf.to_matrix_4x4(),
                "rmse_m": round(tf.rmse_m, 4),
            }
            (pose_dir / "geo_transform.json").write_text(
                json.dumps(sim3_summary, indent=2), encoding="utf-8"
            )

    report = {
        "stage": "s03_pose_align",
        "backend": zone.pipeline.sfm_backend,
        "pose_init_model": zone.pipeline.pose_init_model,
        "dry_run": dry_run,
        "executed_sfm": executed,
        "sfm_script": str(sfm_script),
        "gcp_template": str(gcp_template_path),
        "geo_transform": sim3_summary,
    }
    (pose_dir / "pose_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
