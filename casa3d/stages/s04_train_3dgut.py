"""Stage 4: SOTA 2026 3DGS Training (gsplat v1.6 + NVIDIA 3DGUT + MCMC + PPISP + Depth Supervision)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from casa3d.config import ZoneConfig


def build_gsplat_command(zone: ZoneConfig, workdir: Path) -> list[str]:
    """Assemble the exact gsplat v1.6+ simple_trainer.py command tuned for in-the-wild urban YouTube footage."""
    p = zone.pipeline
    colmap_dataset = workdir / "03_poses"
    result_dir = workdir / "04_splats"

    cmd = [
        "python3",
        "-m",
        "gsplat_examples.simple_trainer",
        p.gsplat_strategy,  # "mcmc" required for 3DGUT
        "--data_dir",
        str(colmap_dataset),
        "--data_factor",
        "1",
        "--result_dir",
        str(result_dir),
        "--max_steps",
        str(p.gsplat_steps),
        "--strategy.cap_max",
        str(p.gsplat_max_splats),
        "--save_ply",
        "--pose_opt",
        "--pose_opt_lr",
        "1e-5",
    ]
    if p.enable_3dgut:
        # NVIDIA 3DGUT: handles distorted YouTube action cams, rolling shutter, and secondary reflections
        cmd.extend(["--with_ut", "--with_eval3d"])
    if p.enable_ppisp:
        # PPISP / bilateral appearance modeling harmonizes exposure & white balance across YouTube videos
        cmd.extend(["--use_bilateral_grid", "--bilateral_grid_shape", "16", "16", "8"])
    if p.enable_depth_loss:
        cmd.extend(["--depth_loss", "--depth_lambda", "1e-2"])
    return cmd


def run_train_3dgut(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Generate training launch scripts (gsplat 3DGUT + 3DGRUT alternative) and optionally run on GPU."""
    out_dir = workdir / "04_splats"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_gsplat_command(zone, workdir)
    launch_script = out_dir / "train_3dgut.sh"
    script_body = f"""#!/usr/bin/env bash
set -euo pipefail

# Casa3D Stage 4 — Entrainement 3DGS Dernier Cri (gsplat v1.6+ / NVIDIA 3DGUT + MCMC + Appearance Grid)
# Assure la liaison images/ + masks/ dans le dossier COLMAP attendu par gsplat
ln -sfn "{workdir / '01_ingest' / 'images'}" "{workdir / '03_poses' / 'images'}"
ln -sfn "{workdir / '02_masks' / 'masks'}" "{workdir / '03_poses' / 'masks'}"

# Option A (Recommandee): gsplat main (CUDA 12.8+, PyTorch 2.7+) avec 3DGUT + MCMC
GSPLAT_TRAINER="${{GSPLAT_TRAINER:-/opt/gsplat/examples/simple_trainer.py}}"
if [ -f "$GSPLAT_TRAINER" ]; then
  python3 "$GSPLAT_TRAINER" {zone.pipeline.gsplat_strategy} \\
    --data_dir "{workdir / '03_poses'}" \\
    --data_factor 1 \\
    --result_dir "{out_dir}" \\
    --max_steps {zone.pipeline.gsplat_steps} \\
    --strategy.cap_max {zone.pipeline.gsplat_max_splats} \\
    --with_ut --with_eval3d \\
    --use_bilateral_grid \\
    --pose_opt \\
    --save_ply
else
  echo "Set GSPLAT_TRAINER=/path/to/gsplat/examples/simple_trainer.py"
  exit 1
fi

# Option B (Reflets vitres ultra-pousses Twin Center / Tour CFC): NVIDIA 3DGRUT ray-tracing hybride
# python3 /opt/3dgrut/train.py --config-name apps/colmap_3dgut.yaml \\
#   path="{workdir / '03_poses'}" out_dir="{out_dir / '3dgrut'}" experiment_name="{zone.zone_id}"
"""
    launch_script.write_text(script_body, encoding="utf-8")
    launch_script.chmod(0o755)

    executed = False
    if not dry_run:
        subprocess.run(["bash", str(launch_script)], check=True)
        executed = True

    report = {
        "stage": "s04_train_3dgut",
        "zone_id": zone.zone_id,
        "dry_run": dry_run,
        "executed_training": executed,
        "strategy": zone.pipeline.gsplat_strategy,
        "max_splats": zone.pipeline.gsplat_max_splats,
        "steps": zone.pipeline.gsplat_steps,
        "features": {
            "nvidia_3dgut": zone.pipeline.enable_3dgut,
            "ppisp_appearance_harmonization": zone.pipeline.enable_ppisp,
            "depth_supervision": zone.pipeline.enable_depth_loss,
            "pose_refinement": True,
        },
        "launch_script": str(launch_script),
        "cli_preview": " ".join(cmd),
        "expected_ply": str(out_dir / "ply" / f"point_cloud_{zone.pipeline.gsplat_steps}.ply"),
    }
    (out_dir / "train_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
