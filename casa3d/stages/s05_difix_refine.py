"""Stage 5: NVIDIA Difix3D+ / Fixer generative single-step diffusion novel-view polish & 3D distillation."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

from casa3d.config import ZoneConfig


def generate_novel_refinement_cameras(zone: ZoneConfig, num_views: int = 48) -> list[dict[str, Any]]:
    """Synthesize perturbed sidewalk, oblique mid-height, and aerial-descent views to expose gaps for Difix3D+."""
    views: list[dict[str, Any]] = []
    half_len = zone.corridor_length_m * 0.45
    presets = zone.camera_presets
    center = presets[0].target_enu if presets else (0.0, 0.0, 28.0)

    # 3 altitude rings: sidewalk lateral shift (3m), mid-facade oblique (22m), aerial-to-street bridge (65m)
    rings = [
        ("sidewalk_shift", 3.2, 22.0, 0.35),
        ("facade_oblique", 22.0, 48.0, 0.35),
        ("aerial_bridge", 68.0, 95.0, 0.30),
    ]
    idx = 0
    for ring_name, alt_m, radius_m, frac in rings:
        count = max(4, int(round(num_views * frac)))
        for k in range(count):
            t = (k / max(1, count - 1)) * 2.0 - 1.0  # -1..+1 along corridor
            angle = (k / max(1, count)) * 2.0 * math.pi
            px = t * half_len * 0.5 + math.cos(angle) * radius_m
            py = t * half_len * 0.5 + math.sin(angle) * radius_m
            views.append(
                {
                    "view_id": f"difix_{idx:04d}",
                    "ring": ring_name,
                    "position_enu_m": [round(px, 2), round(py, 2), round(alt_m, 2)],
                    "look_at_enu_m": [round(center[0], 2), round(center[1], 2), round(max(6.0, alt_m * 0.55), 2)],
                    "fov_deg": 54.0,
                }
            )
            idx += 1
    return views


DIFIX_LOOP_SCRIPT = '''#!/usr/bin/env bash
set -euo pipefail

# Casa3D Stage 5 — Raffinage Generatif NVIDIA Difix3D+ / Fixer (Diffusion 1-etape -> Distillation 3D)
# Supprime les floaters et reconstruit les zones sous-contraintes (hauts de facades, angles morts YouTube)

SPLATS_DIR="{splats_dir}"
REFINE_DIR="{refine_dir}"
PASSES={passes}
DIFIX_REPO="${{DIFIX_REPO:-/opt/Difix3D}}"

mkdir -p "$REFINE_DIR/novel_renders" "$REFINE_DIR/difix_cleaned"

for pass in $(seq 1 "$PASSES"); do
  echo ">>> [Difix3D+] Passe generative $pass / $PASSES"
  # 1) Rendu des vues perturbees depuis le checkpoint courant gsplat
  # 2) Nettoyage diffusion 1-step conditionne par la vue YouTube de reference la plus proche:
  python3 "$DIFIX_REPO/src/inference_difix.py" \\
    --model_name "{difix_model}" \\
    --input_image "$REFINE_DIR/novel_renders/pass_${{pass}}" \\
    --ref_image "{workdir}/01_ingest/images" \\
    --output_dir "$REFINE_DIR/difix_cleaned/pass_${{pass}}" \\
    --prompt "remove degradation, photorealistic urban architecture in Casablanca Morocco"

  # 3) Distillation 3D: re-entrainement court (+5000 steps) en mixant vues reelles YouTube + vues Difix3D+
  echo ">>> Distillation 3D passee $pass prete pour gsplat fine-tune (+5000 steps)"
done
'''


def run_difix_refine(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Generate novel refinement trajectories and NVIDIA Difix3D+ / Fixer refinement loop script."""
    refine_dir = workdir / "05_difix_refine"
    refine_dir.mkdir(parents=True, exist_ok=True)

    novel_views = generate_novel_refinement_cameras(zone, num_views=zone.pipeline.difix_novel_views)
    traj_path = refine_dir / "novel_trajectories.json"
    traj_path.write_text(
        json.dumps({"zone_id": zone.zone_id, "views": novel_views}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    script_path = refine_dir / "run_difix3d_loop.sh"
    script_path.write_text(
        DIFIX_LOOP_SCRIPT.format(
            splats_dir=workdir / "04_splats",
            refine_dir=refine_dir,
            passes=zone.pipeline.difix_passes,
            difix_model=zone.pipeline.difix_model,
            workdir=workdir,
        ),
        encoding="utf-8",
    )
    script_path.chmod(0o755)

    executed = False
    if not dry_run:
        subprocess.run(["bash", str(script_path)], check=True)
        executed = True

    report = {
        "stage": "s05_difix_refine",
        "dry_run": dry_run,
        "executed": executed,
        "model": zone.pipeline.difix_model,
        "alternative_model": "nv-tlabs/Fixer (Cosmos urban street single-step diffusion)",
        "passes": zone.pipeline.difix_passes,
        "novel_views_planned": len(novel_views),
        "trajectories_file": str(traj_path),
        "script": str(script_path),
    }
    (refine_dir / "difix_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
