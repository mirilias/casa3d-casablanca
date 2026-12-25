"""Stage 5: NVIDIA Difix3D+ / Fixer generative single-step diffusion novel-view polish & 3D distillation."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

from casa3d.config import ZoneConfig
from casa3d.geo import wgs84_to_enu


def _corridor_frame_enu(zone: ZoneConfig) -> tuple[tuple[float, float, float], tuple[float, float], float]:
    """Compute the true corridor midpoint, unit axis (ex, ey), and half-length in Casablanca ENU meters."""
    pts_xy: list[tuple[float, float]] = [(0.0, 0.0)]
    for lm in zone.landmarks:
        e, n, _ = wgs84_to_enu(lm.lat, lm.lon, zone.origin_wgs84.alt, zone.origin_wgs84)
        pts_xy.append((e, n))
    for preset in zone.camera_presets:
        pts_xy.append((preset.target_enu[0], preset.target_enu[1]))

    # Find pair of points with maximum horizontal span to lock the true boulevard axis
    best_a, best_b, best_d = (0.0, 0.0), (1.0, 0.0), 0.0
    for i in range(len(pts_xy)):
        for j in range(i + 1, len(pts_xy)):
            dx = pts_xy[j][0] - pts_xy[i][0]
            dy = pts_xy[j][1] - pts_xy[i][1]
            d = math.hypot(dx, dy)
            if d > best_d:
                best_a, best_b, best_d = pts_xy[i], pts_xy[j], d

    if best_d < 10.0:
        axis = (math.sqrt(0.5), math.sqrt(0.5))
        mid_xy = (0.0, 0.0)
        half_len = zone.corridor_length_m * 0.45
    else:
        axis = ((best_b[0] - best_a[0]) / best_d, (best_b[1] - best_a[1]) / best_d)
        mid_xy = ((best_a[0] + best_b[0]) * 0.5, (best_a[1] + best_b[1]) * 0.5)
        half_len = max(best_d * 0.5, zone.corridor_length_m * 0.42)

    mean_z = 28.0
    if zone.camera_presets:
        mean_z = sum(p.target_enu[2] for p in zone.camera_presets) / len(zone.camera_presets)
    return ((mid_xy[0], mid_xy[1], mean_z), axis, half_len)


def generate_novel_refinement_cameras(
    zone: ZoneConfig,
    num_views: int = 48,
    *,
    enable_360_sweeps: bool = True,
) -> list[dict[str, Any]]:
    """Synthesize perturbed sidewalk, oblique mid-height, aerial-bridge, and full 360° hero yaw-sweep views."""
    views: list[dict[str, Any]] = []
    mid_enu, axis, half_len = _corridor_frame_enu(zone)
    perp = (-axis[1], axis[0])

    # 3 altitude rings along the real corridor midpoint:
    # sidewalk lateral shift (3.2m), mid-facade oblique (24m), aerial-to-street bridge (68m)
    rings = [
        ("sidewalk_shift", 3.2, 18.0, 0.35, 56.0),
        ("facade_oblique", 24.0, 42.0, 0.35, 52.0),
        ("aerial_bridge", 68.0, 88.0, 0.30, 48.0),
    ]
    idx = 0
    for ring_name, alt_m, lateral_m, frac, fov_deg in rings:
        count = max(4, int(round(num_views * frac)))
        for k in range(count):
            t = (k / max(1, count - 1)) * 2.0 - 1.0  # -1..+1 along true corridor axis
            side = 1.0 if (k % 2 == 0) else -1.0
            angle = (k / max(1, count)) * 2.0 * math.pi
            # Sweep along the corridor with alternating left/right lateral shift + orbital wobble
            along = t * half_len
            across = side * lateral_m * (0.75 + 0.25 * math.cos(angle))
            px = mid_enu[0] + axis[0] * along + perp[0] * across
            py = mid_enu[1] + axis[1] * along + perp[1] * across

            # Look slightly ahead along the corridor centerline at architectural mid-height
            look_along = along * 0.72
            lx = mid_enu[0] + axis[0] * look_along
            ly = mid_enu[1] + axis[1] * look_along
            lz = max(6.0, min(62.0, alt_m * 0.58 + 6.0))

            views.append(
                {
                    "view_id": f"difix_{idx:04d}",
                    "ring": ring_name,
                    "position_enu_m": [round(px, 2), round(py, 2), round(alt_m, 2)],
                    "look_at_enu_m": [round(lx, 2), round(ly, 2), round(lz, 2)],
                    "up_enu": [0.0, 0.0, 1.0],
                    "fov_deg": fov_deg,
                }
            )
            idx += 1

    # Full 360-degree omnidirectional yaw sweeps (8 x 45 deg @ 62 deg FOV => 17 deg overlap)
    # Distills crisp back-views and lateral street facades so free 360° look-around has zero smeared sectors.
    if enable_360_sweeps:
        sweep_anchors = [
            ("origin_eye", 0.0, 0.0, 2.2, 8.0),
            ("origin_mid", 0.0, 0.0, 16.0, 22.0),
            ("corridor_mid_eye", mid_enu[0], mid_enu[1], 2.2, 7.5),
            (
                "corridor_far_eye",
                mid_enu[0] + axis[0] * half_len * 0.60,
                mid_enu[1] + axis[1] * half_len * 0.60,
                2.2,
                7.5,
            ),
        ]
        look_dist = 35.0
        for anchor_label, ax, ay, az, look_z in sweep_anchors:
            for h_idx in range(8):
                yaw_deg = h_idx * 45.0
                yaw_rad = math.radians(yaw_deg)
                lx = ax + look_dist * math.cos(yaw_rad)
                ly = ay + look_dist * math.sin(yaw_rad)
                views.append(
                    {
                        "view_id": f"difix_{idx:04d}",
                        "ring": "pano_360_sweep",
                        "anchor": anchor_label,
                        "yaw_deg": yaw_deg,
                        "position_enu_m": [round(ax, 2), round(ay, 2), round(az, 2)],
                        "look_at_enu_m": [round(lx, 2), round(ly, 2), round(look_z, 2)],
                        "up_enu": [0.0, 0.0, 1.0],
                        "fov_deg": 62.0,
                    }
                )
                idx += 1
    return views


DIFIX_WORKER_SCRIPT = r'''#!/usr/bin/env python3
"""Casa3D Stage 5 GPU Worker: Real NVIDIA Difix3D+ render -> clean -> distill -> ENU export loop.

Subcommands (designed so `clean` runs in isolated /opt/difix_venv with diffusers==0.25.1 while
`render`, `distill`, and `export-enu` run in main Python 3.12 with gsplat CUDA, avoiding both
dependency conflicts with Grounded-SAM2 and co-resident VRAM bloat):
  1. render     — render perturbed corridor views from S4/pass checkpoint + nearest GT reference match.
  2. clean      — run DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True)
                  with strict prompt "remove degradation" (NEVER src/inference_difix.py --model_name).
  3. distill    — fine-tune gsplat checkpoint (+5000 steps, 70% masked real views + 30% Difix views @ lambda=0.3).
  4. export-enu — invert normalize_transform.json back to canonical Casablanca ENU Z-up PLY & write refined_splat.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _look_at_c2w_opencv(pos: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build OpenCV camera-to-world 4x4 matrix (+X right, +Y down, +Z forward) from ENU look-at."""
    fwd = target - pos
    fwd_norm = float(np.linalg.norm(fwd))
    if fwd_norm < 1e-6:
        fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        fwd = fwd / fwd_norm
    right = np.cross(fwd, up)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-6:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        r_norm = float(np.linalg.norm(right))
    right = right / max(r_norm, 1e-9)
    down = np.cross(fwd, right)
    down = down / max(float(np.linalg.norm(down)), 1e-9)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = fwd
    c2w[:3, 3] = pos
    return c2w


def _transform_c2w(T: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Apply a Sim(3) 4x4 transform T to a camera-to-world pose while keeping rotation orthonormal."""
    out = T @ c2w
    R = out[:3, :3]
    U, _, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0:
        U[:, -1] *= -1.0
        R_ortho = U @ Vt
    res = np.eye(4, dtype=np.float64)
    res[:3, :3] = R_ortho
    res[:3, 3] = out[:3, 3]
    return res


def _slerp_se3(c2w_a: np.ndarray, c2w_b: np.ndarray, alpha: float) -> np.ndarray:
    """Smoothly interpolate camera poses from training pose A toward novel target pose B."""
    from scipy.spatial.transform import Rotation, Slerp

    alpha = float(max(0.0, min(1.0, alpha)))
    pos = (1.0 - alpha) * c2w_a[:3, 3] + alpha * c2w_b[:3, 3]
    rots = Rotation.from_matrix(np.stack([c2w_a[:3, :3], c2w_b[:3, :3]], axis=0))
    r_interp = Slerp([0.0, 1.0], rots)([alpha]).as_matrix()[0]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_interp
    out[:3, 3] = pos
    return out


def _find_nearest_train_index(train_c2ws: np.ndarray, query_c2w: np.ndarray) -> int:
    """Match nearest ground-truth training reference view by translation distance + viewing direction."""
    q_pos = query_c2w[:3, 3]
    q_fwd = query_c2w[:3, 2]
    q_fwd = q_fwd / max(float(np.linalg.norm(q_fwd)), 1e-9)

    t_pos = train_c2ws[:, :3, 3]
    t_fwd = train_c2ws[:, :3, 2]
    t_fwd = t_fwd / np.maximum(np.linalg.norm(t_fwd, axis=-1, keepdims=True), 1e-9)

    dists = np.linalg.norm(t_pos - q_pos[None, :], axis=-1)
    scale = max(float(np.median(dists)), 1e-3)
    ang_pen = 1.0 - np.clip(np.sum(t_fwd * q_fwd[None, :], axis=-1), -1.0, 1.0)
    score = (dists / scale) + 0.35 * ang_pen
    return int(np.argmin(score))


def _load_parser_and_norm(colmap_dir: Path, norm_tf_path: Path | None):
    if norm_tf_path and norm_tf_path.is_file():
        meta = json.loads(norm_tf_path.read_text(encoding="utf-8"))
        T_norm = np.asarray(meta.get("transform_4x4", np.eye(4).tolist()), dtype=np.float64)
        normalize = bool(meta.get("normalize_world_space", True))
    else:
        T_norm = np.eye(4, dtype=np.float64)
        normalize = True

    from colmap_casa3d import Parser  # type: ignore[import-not-found]

    parser = Parser(data_dir=str(colmap_dir), factor=1, normalize=normalize, test_every=8, load_exposure=False)
    if norm_tf_path is None or not norm_tf_path.is_file():
        T_norm = parser.transform.astype(np.float64)
    return parser, T_norm


def _build_K(width: int, height: int, fov_deg: float) -> np.ndarray:
    fx = (width * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    return np.array(
        [[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def cmd_render(args: argparse.Namespace) -> None:
    import torch
    from gsplat.rendering import rasterization

    latest = json.loads(Path(args.latest_splat_json).read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if args.ckpt else Path(latest["checkpoint_path"])
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found for Difix3D+ render: {ckpt_path}")

    norm_tf_path = Path(latest["normalize_transform"]) if latest.get("normalize_transform") else None
    parser, T_norm = _load_parser_and_norm(Path(args.colmap_dir), norm_tf_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    splats = ckpt["splats"]
    means = splats["means"].to(device).float()
    quats = splats["quats"].to(device).float()
    scales = torch.exp(splats["scales"].to(device).float())
    opacities = torch.sigmoid(splats["opacities"].to(device).float())
    colors = torch.cat([splats["sh0"].to(device).float(), splats["shN"].to(device).float()], dim=1)
    sh_degree = int(round(math.sqrt(colors.shape[1]) - 1))

    with_ut = bool(latest.get("with_ut", True))
    with_eval3d = bool(latest.get("with_eval3d", True))

    traj_data = json.loads(Path(args.trajectories_json).read_text(encoding="utf-8"))
    views = traj_data.get("views", [])
    train_indices = np.arange(len(parser.image_names))
    train_indices = train_indices[train_indices % parser.test_every != 0]
    train_c2ws = parser.camtoworlds[train_indices]

    render_dir = Path(args.render_dir)
    clean_dir = Path(args.clean_dir)
    render_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    # Progressive shift: pass 1 interpolates 45% from nearest real view -> target; final pass reaches 100%
    shift_alpha = min(1.0, 0.35 + 0.65 * (args.pass_idx / max(1, args.total_passes)))
    W, H = int(args.width), int(args.height)
    pairs: list[dict[str, Any]] = []

    # Check whether metric ENU target poses lie near the normalized training corridor; if Stage 3
    # fell back to non-metric SfM scale, anchor perturbations & 360 deg yaw sweeps directly onto train_c2ws.
    train_pos = train_c2ws[:, :3, 3]
    train_center = np.median(train_pos, axis=0)
    train_radius = float(max(np.percentile(np.linalg.norm(train_pos - train_center[None, :], axis=-1), 95), 1e-2))
    sample_targets = []
    for v in views[: min(16, len(views))]:
        c2w_t = _transform_c2w(
            T_norm,
            _look_at_c2w_opencv(
                np.asarray(v["position_enu_m"], dtype=np.float64),
                np.asarray(v["look_at_enu_m"], dtype=np.float64),
                np.asarray(v.get("up_enu", [0.0, 0.0, 1.0]), dtype=np.float64),
            ),
        )
        sample_targets.append(c2w_t[:3, 3])
    use_corridor_anchor = False
    if sample_targets:
        med_tgt_dist = float(np.median(np.linalg.norm(np.asarray(sample_targets) - train_center[None, :], axis=-1)))
        if med_tgt_dist > 3.0 * train_radius:
            use_corridor_anchor = True
            print(
                f"[Difix3D+ render] Non-metric SfM corridor detected (target_dist={med_tgt_dist:.2f} > 3x radius={train_radius:.2f}); "
                "anchoring sidewalk shifts, oblique lifts & 360 deg sweeps directly on normalized corridor cameras."
            )

    with torch.inference_mode():
        n_views = max(1, len(views))
        skipped_low_alpha = 0
        for v_idx, view in enumerate(views):
            fov = float(view.get("fov_deg", 52.0))
            if use_corridor_anchor:
                anchor_i = int(round((v_idx / max(1, n_views - 1)) * (len(train_c2ws) - 1)))
                ref_local_idx = max(0, min(len(train_c2ws) - 1, anchor_i))
                ref_global_idx = int(train_indices[ref_local_idx])
                ref_c2w = train_c2ws[ref_local_idx].copy()
                ref_img_path = parser.image_paths[ref_global_idx]

                # Match real reference camera intrinsics scaled to (W, H) for crisp perspective alignment
                cam_id = parser.camera_ids[ref_global_idx]
                orig_w, orig_h = parser.imsize_dict[cam_id]
                K = parser.Ks_dict[cam_id].astype(np.float64).copy()
                K[0, :] *= float(W) / max(float(orig_w), 1.0)
                K[1, :] *= float(H) / max(float(orig_h), 1.0)

                ring = view.get("ring", "corridor")
                right_ax = ref_c2w[:3, 0]
                down_ax = ref_c2w[:3, 1]
                fwd_ax = ref_c2w[:3, 2]
                u_up = -down_ax / max(float(np.linalg.norm(down_ax)), 1e-9)
                ux, uy, uz = float(u_up[0]), float(u_up[1]), float(u_up[2])
                K_skew = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)

                def _rot_yaw(deg: float) -> np.ndarray:
                    rad = math.radians(deg)
                    return np.eye(3) + math.sin(rad) * K_skew + (1.0 - math.cos(rad)) * (K_skew @ K_skew)

                c2w_target = ref_c2w.copy()
                side = 1.0 if (v_idx % 2 == 0) else -1.0
                if ring == "pano_360_sweep":
                    # Corridor-safe yaw fan (-24..+24 deg) + subtle lift so cameras never point blindly into uncaptured walls
                    yaw_fan = (-24.0, -18.0, -12.0, -6.0, 6.0, 12.0, 18.0, 24.0)
                    yaw_deg = yaw_fan[v_idx % len(yaw_fan)]
                    c2w_target[:3, :3] = _rot_yaw(yaw_deg) @ ref_c2w[:3, :3]
                    c2w_target[:3, 3] = ref_c2w[:3, 3] - down_ax * (0.005 * train_radius)
                elif ring == "facade_oblique":
                    c2w_target[:3, :3] = _rot_yaw(side * 12.0) @ ref_c2w[:3, :3]
                    c2w_target[:3, 3] = ref_c2w[:3, 3] + side * right_ax * (0.008 * train_radius) - down_ax * (0.006 * train_radius)
                elif ring == "aerial_bridge":
                    c2w_target[:3, :3] = _rot_yaw(side * 10.0) @ ref_c2w[:3, :3]
                    c2w_target[:3, 3] = ref_c2w[:3, 3] + side * right_ax * (0.010 * train_radius) - down_ax * (0.014 * train_radius)
                else:
                    c2w_target[:3, :3] = _rot_yaw(side * 5.0) @ ref_c2w[:3, :3]
                    c2w_target[:3, 3] = ref_c2w[:3, 3] + side * right_ax * (0.006 * train_radius) + fwd_ax * (0.004 * train_radius)
                c2w_novel = _slerp_se3(ref_c2w, c2w_target, shift_alpha)
            else:
                pos_enu = np.asarray(view["position_enu_m"], dtype=np.float64)
                tgt_enu = np.asarray(view["look_at_enu_m"], dtype=np.float64)
                up_enu = np.asarray(view.get("up_enu", [0.0, 0.0, 1.0]), dtype=np.float64)

                c2w_enu = _look_at_c2w_opencv(pos_enu, tgt_enu, up_enu)
                c2w_target = _transform_c2w(T_norm, c2w_enu)
                ref_local_idx = _find_nearest_train_index(train_c2ws, c2w_target)
                ref_global_idx = int(train_indices[ref_local_idx])
                ref_c2w = train_c2ws[ref_local_idx]
                ref_img_path = parser.image_paths[ref_global_idx]
                c2w_novel = _slerp_se3(ref_c2w, c2w_target, shift_alpha)
                K = _build_K(W, H, fov)

            viewmat = torch.from_numpy(np.linalg.inv(c2w_novel)).float().to(device)[None]
            K_t = torch.from_numpy(K).float().to(device)[None]
            rendered, alphas, _ = rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=viewmat,
                Ks=K_t,
                width=W,
                height=H,
                sh_degree=sh_degree,
                packed=not with_eval3d,
                with_ut=with_ut,
                with_eval3d=with_eval3d,
            )
            mean_alpha = float(alphas.mean().item())
            if mean_alpha < 0.40:
                skipped_low_alpha += 1
                continue

            rgb = (rendered[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            out_png = render_dir / f"{view['view_id']}.png"
            Image.fromarray(rgb).save(out_png)

            alpha_mask_u8 = ((alphas[0, ..., 0].cpu().numpy() > 0.25).astype(np.uint8)) * 255
            alpha_png = render_dir / f"{view['view_id']}_alpha.png"
            Image.fromarray(alpha_mask_u8, mode="L").save(alpha_png)

            pairs.append(
                {
                    "view_id": view["view_id"],
                    "ring": view.get("ring", "corridor"),
                    "rendered_path": str(out_png),
                    "alpha_mask_path": str(alpha_png),
                    "ref_image_path": str(ref_img_path),
                    "cleaned_path": str(clean_dir / f"{view['view_id']}.png"),
                    "camtoworld_norm_4x4": c2w_novel.tolist(),
                    "K_3x3": K.tolist(),
                    "width": W,
                    "height": H,
                }
            )
        if skipped_low_alpha:
            print(f"[Difix3D+ render] Skipped {skipped_low_alpha} low-alpha/occluded novel views (alpha < 0.40).")

    pairs_path = Path(args.pairs_json)
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    pairs_path.write_text(json.dumps({"pass_idx": args.pass_idx, "pairs": pairs}, indent=2), encoding="utf-8")
    print(f"[Difix3D+ render] Pass {args.pass_idx}/{args.total_passes}: rendered {len(pairs)} novel views -> {render_dir}")


def cmd_clean(args: argparse.Namespace) -> None:
    import torch

    difix_src = Path(args.difix_repo) / "src"
    if difix_src.is_dir() and str(difix_src) not in sys.path:
        sys.path.insert(0, str(difix_src))

    from pipeline_difix import DifixPipeline  # type: ignore[import-not-found]

    pairs_payload = json.loads(Path(args.pairs_json).read_text(encoding="utf-8"))
    pairs = pairs_payload.get("pairs", [])
    if not pairs:
        raise RuntimeError(f"No rendered pairs found in {args.pairs_json}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Difix3D+ clean] Loading {args.model_id} via DifixPipeline on {device}...")
    pipe = DifixPipeline.from_pretrained(args.model_id, trust_remote_code=True)
    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)

    # Strict official trigger prompt — do NOT add city descriptions that cause hallucination!
    prompt = "remove degradation"
    with torch.inference_mode():
        for idx, item in enumerate(pairs, start=1):
            in_img = Image.open(item["rendered_path"]).convert("RGB")
            ref_img = Image.open(item["ref_image_path"]).convert("RGB")
            w, h = in_img.size
            w8, h8 = max(64, (w // 8) * 8), max(64, (h // 8) * 8)
            if (w, h) != (w8, h8):
                in_img = in_img.resize((w8, h8), Image.BICUBIC)
            if ref_img.size != (w8, h8):
                ref_img = ref_img.resize((w8, h8), Image.BICUBIC)

            cleaned = pipe(
                prompt=prompt,
                image=in_img,
                ref_image=ref_img,
                num_inference_steps=1,
                timesteps=[199],
                guidance_scale=0.0,
            ).images[0]
            out_path = Path(item["cleaned_path"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cleaned.save(out_path)
            if idx % 20 == 0 or idx == len(pairs):
                print(f"[Difix3D+ clean] Cleaned {idx}/{len(pairs)} views")


def cmd_distill(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from colmap_casa3d import Dataset  # type: ignore[import-not-found]
    from gsplat import export_splats
    from gsplat.losses import l1_loss, ssim_loss
    from gsplat.rendering import rasterization

    try:
        from gsplat.optimizers import SelectiveAdam  # type: ignore[import-not-found]
    except Exception:
        SelectiveAdam = None  # type: ignore[assignment]

    latest = json.loads(Path(args.latest_splat_json).read_text(encoding="utf-8"))
    ckpt_in = Path(args.ckpt_in) if args.ckpt_in else Path(latest["checkpoint_path"])
    norm_tf_path = Path(latest["normalize_transform"]) if latest.get("normalize_transform") else None
    parser, _ = _load_parser_and_norm(Path(args.colmap_dir), norm_tf_path)
    trainset = Dataset(parser, split="train", load_depths=False)

    # Gather all cleaned novel views accumulated across passes 1..pass_idx
    novel_items: list[dict[str, Any]] = []
    for pf in sorted(Path(args.refine_dir).glob("pairs_pass_*.json")):
        payload = json.loads(pf.read_text(encoding="utf-8"))
        for item in payload.get("pairs", []):
            if Path(item["cleaned_path"]).is_file():
                novel_items.append(item)
    if not novel_items:
        raise RuntimeError("No cleaned Difix3D+ novel images found for distillation.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(str(ckpt_in), map_location=device, weights_only=False)
    raw_splats = ckpt["splats"]
    params = torch.nn.ParameterDict({
        k: torch.nn.Parameter(v.to(device).float()) for k, v in raw_splats.items()
    })

    scene_scale = float(parser.scene_scale * 1.1)
    # Conservative fine-tuning LRs with SelectiveAdam (updates ONLY visible splats in frustum;
    # zero global opacity_reg/scale_reg so unseen corridor Gaussians are never eroded!)
    lr_map = {
        "means": 8.0e-6 * scene_scale,
        "scales": 2.5e-4,
        "quats": 2.0e-4,
        "opacities": 2.5e-3,
        "sh0": 7.0e-4,
        "shN": 3.0e-5,
    }
    steps = int(args.distill_steps)
    use_selective = SelectiveAdam is not None and device == "cuda"
    optimizers: dict[str, torch.optim.Optimizer] = {}
    schedulers: list[torch.optim.lr_scheduler.LRScheduler] = []
    for k in params.keys():
        base_lr = lr_map.get(k, 1e-4)
        if use_selective:
            opt = SelectiveAdam([{"params": [params[k]], "lr": base_lr, "name": k}], eps=1e-15, betas=(0.9, 0.999))
        else:
            opt = torch.optim.Adam([{"params": [params[k]], "lr": base_lr, "name": k}], eps=1e-15, betas=(0.9, 0.999))
        optimizers[k] = opt
        schedulers.append(torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=base_lr * 0.15))

    with_ut = bool(latest.get("with_ut", True))
    with_eval3d = bool(latest.get("with_eval3d", True))
    sh_degree = int(round(math.sqrt(params["sh0"].shape[1] + params["shN"].shape[1]) - 1))
    novel_lambda = float(args.novel_data_lambda)
    novel_prob = float(args.novel_sample_prob)
    sky_alpha_lambda = float(args.sky_alpha_lambda)
    edge_lambda = float(args.edge_loss_lambda)

    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=torch.float32) / 8.0
    ky = kx.t()
    sobel_x = kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    sobel_y = ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    def _sobel_l1(pred_bhwc: torch.Tensor, gt_bhwc: torch.Tensor, m: torch.Tensor | None) -> torch.Tensor:
        p = pred_bhwc.permute(0, 3, 1, 2)
        g = gt_bhwc.permute(0, 3, 1, 2)
        if m is not None:
            mf = m.unsqueeze(1).to(p.dtype)
            p = p * mf
            g = g * mf
        return 0.5 * (
            F.l1_loss(F.conv2d(p, sobel_x, padding=1, groups=3), F.conv2d(g, sobel_x, padding=1, groups=3))
            + F.l1_loss(F.conv2d(p, sobel_y, padding=1, groups=3), F.conv2d(g, sobel_y, padding=1, groups=3))
        )

    opt_name = "SelectiveAdam" if use_selective else "Adam"
    print(
        f"[Difix3D+ distill] Pass {args.pass_idx}: {steps} steps ({opt_name}, zero opacity erosion) on {len(params['means'])} splats "
        f"({len(trainset)} real + {len(novel_items)} Difix/Fixer views, lambda={novel_lambda}, edge={edge_lambda})"
    )

    for step in range(steps):
        use_novel = random.random() < novel_prob
        if use_novel:
            item = random.choice(novel_items)
            pil_img = Image.open(item["cleaned_path"]).convert("RGB")
            exp_w, exp_h = int(item["width"]), int(item["height"])
            if pil_img.size != (exp_w, exp_h):
                pil_img = pil_img.resize((exp_w, exp_h), Image.Resampling.LANCZOS)
            pixels = torch.from_numpy(np.asarray(pil_img, dtype=np.float32) / 255.0).to(device)[None]
            c2w = torch.tensor(item["camtoworld_norm_4x4"], dtype=torch.float32, device=device)[None]
            K = torch.tensor(item["K_3x3"], dtype=torch.float32, device=device)[None]
            H, W = pixels.shape[1], pixels.shape[2]
            alpha_p = item.get("alpha_mask_path")
            if alpha_p and Path(alpha_p).is_file():
                m_pil = Image.open(alpha_p).convert("L")
                if m_pil.size != (W, H):
                    m_pil = m_pil.resize((W, H), Image.Resampling.NEAREST)
                mask = torch.from_numpy(np.asarray(m_pil, dtype=np.uint8) >= 128).to(device)[None]
            else:
                mask = None
            sky_mask = None
        else:
            sample = trainset[random.randrange(len(trainset))]
            pixels = (sample["image"].to(device).float() / 255.0)[None]
            c2w = sample["camtoworld"].to(device)[None]
            K = sample["K"].to(device)[None]
            H, W = pixels.shape[1], pixels.shape[2]
            mask = sample["mask"].to(device)[None] if "mask" in sample else None
            sky_mask = sample["sky_mask"].to(device)[None] if "sky_mask" in sample else None

        colors_sh = torch.cat([params["sh0"], params["shN"]], dim=1)
        renders, alphas, meta = rasterization(
            means=params["means"],
            quats=params["quats"],
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors_sh,
            viewmats=torch.linalg.inv(c2w),
            Ks=K,
            width=W,
            height=H,
            sh_degree=sh_degree,
            packed=not with_eval3d,
            with_ut=with_ut,
            with_eval3d=with_eval3d,
        )

        if not use_novel and sky_alpha_lambda > 0.0:
            bkgd = torch.rand(1, 3, device=device)
            renders = renders + bkgd * (1.0 - alphas)

        if mask is not None and mask.any():
            l1 = l1_loss(renders[mask], pixels[mask]).mean()
            ssim = ssim_loss(
                (renders * mask[..., None]).permute(0, 3, 1, 2),
                (pixels * mask[..., None]).permute(0, 3, 1, 2),
            )
        else:
            l1 = l1_loss(renders, pixels).mean()
            ssim = ssim_loss(renders.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2))

        loss = 0.8 * l1 + 0.2 * ssim
        if edge_lambda > 0.0:
            loss = loss + edge_lambda * _sobel_l1(renders, pixels, mask)
        if use_novel:
            loss = loss * novel_lambda
        elif sky_mask is not None and sky_alpha_lambda > 0.0 and sky_mask.any():
            loss = loss + sky_alpha_lambda * alphas.squeeze(-1)[sky_mask].mean()

        loss.backward()
        if use_selective:
            radii = meta["radii"]
            visibility = (radii.amax(dim=-1) > 0).any(dim=0) if radii.ndim == 3 else (radii > 0).any(dim=0)
            for opt in optimizers.values():
                opt.step(visibility)
                opt.zero_grad(set_to_none=True)
        else:
            for opt in optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
        for sch in schedulers:
            sch.step()

        if (step + 1) % 500 == 0 or (step + 1) == steps:
            print(f"[Difix3D+ distill] Pass {args.pass_idx} step {step + 1}/{steps} loss={loss.item():.4f}")

    ckpt_out = Path(args.ckpt_out)
    ply_out = Path(args.ply_out)
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    ply_out.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "step": int(ckpt.get("step", 0)) + steps,
            "pass_idx": args.pass_idx,
            "splats": {k: v.detach().cpu() for k, v in params.items()},
        },
        str(ckpt_out),
    )
    export_splats(
        means=params["means"].detach(),
        scales=params["scales"].detach(),
        quats=params["quats"].detach(),
        opacities=params["opacities"].detach(),
        sh0=params["sh0"].detach(),
        shN=params["shN"].detach(),
        format="ply",
        save_to=str(ply_out),
    )
    print(f"[Difix3D+ distill] Saved checkpoint -> {ckpt_out} and normalized PLY -> {ply_out}")


def cmd_export_enu(args: argparse.Namespace) -> None:
    latest = json.loads(Path(args.latest_splat_json).read_text(encoding="utf-8"))
    norm_tf = latest.get("normalize_transform")
    invert_script = Path(args.invert_script)
    in_ply = Path(args.input_ply)
    out_ply = Path(args.output_ply)

    if invert_script.is_file() and norm_tf and Path(norm_tf).is_file():
        subprocess.run(
            [
                sys.executable,
                str(invert_script),
                "--input-ply",
                str(in_ply),
                "--output-ply",
                str(out_ply),
                "--transform-json",
                str(norm_tf),
            ],
            check=True,
        )
    else:
        out_ply.parent.mkdir(parents=True, exist_ok=True)
        out_ply.write_bytes(in_ply.read_bytes())

    manifest = {
        "zone_id": args.zone_id,
        "ply_path": str(out_ply),
        "raw_normalized_ply_path": str(in_ply),
        "checkpoint_path": str(args.checkpoint_path),
        "coordinate_frame": "enu_z_up",
        "passes_completed": int(args.passes),
        "difix_model": args.model_id,
        "prompt": "remove degradation",
    }
    manifest_path = Path(args.refined_manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Difix3D+ export-enu] Canonical ENU Z-up refined PLY -> {out_ply} (manifest: {manifest_path})")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ren = sub.add_parser("render")
    p_ren.add_argument("--latest-splat-json", required=True)
    p_ren.add_argument("--ckpt", default=None)
    p_ren.add_argument("--colmap-dir", required=True)
    p_ren.add_argument("--trajectories-json", required=True)
    p_ren.add_argument("--render-dir", required=True)
    p_ren.add_argument("--clean-dir", required=True)
    p_ren.add_argument("--pairs-json", required=True)
    p_ren.add_argument("--pass-idx", type=int, required=True)
    p_ren.add_argument("--total-passes", type=int, required=True)
    p_ren.add_argument("--width", type=int, default=1024)
    p_ren.add_argument("--height", type=int, default=576)

    p_cln = sub.add_parser("clean")
    p_cln.add_argument("--difix-repo", default="/opt/Difix3D")
    p_cln.add_argument("--model-id", default="nvidia/difix_ref")
    p_cln.add_argument("--pairs-json", required=True)

    p_dst = sub.add_parser("distill")
    p_dst.add_argument("--latest-splat-json", required=True)
    p_dst.add_argument("--ckpt-in", default=None)
    p_dst.add_argument("--colmap-dir", required=True)
    p_dst.add_argument("--refine-dir", required=True)
    p_dst.add_argument("--pass-idx", type=int, required=True)
    p_dst.add_argument("--distill-steps", type=int, default=5000)
    p_dst.add_argument("--novel-data-lambda", type=float, default=0.3)
    p_dst.add_argument("--novel-sample-prob", type=float, default=0.30)
    p_dst.add_argument("--sky-alpha-lambda", type=float, default=0.05)
    p_dst.add_argument("--edge-loss-lambda", type=float, default=0.025)
    p_dst.add_argument("--ckpt-out", required=True)
    p_dst.add_argument("--ply-out", required=True)

    p_exp = sub.add_parser("export-enu")
    p_exp.add_argument("--zone-id", required=True)
    p_exp.add_argument("--latest-splat-json", required=True)
    p_exp.add_argument("--invert-script", required=True)
    p_exp.add_argument("--input-ply", required=True)
    p_exp.add_argument("--output-ply", required=True)
    p_exp.add_argument("--checkpoint-path", required=True)
    p_exp.add_argument("--passes", type=int, required=True)
    p_exp.add_argument("--model-id", default="nvidia/difix_ref")
    p_exp.add_argument("--refined-manifest", required=True)

    args = p.parse_args()
    if args.cmd == "render":
        cmd_render(args)
    elif args.cmd == "clean":
        cmd_clean(args)
    elif args.cmd == "distill":
        cmd_distill(args)
    elif args.cmd == "export-enu":
        cmd_export_enu(args)


if __name__ == "__main__":
    main()
'''


DIFIX_LOOP_SCRIPT = '''#!/usr/bin/env bash
set -euo pipefail

# Casa3D Stage 5 (v1.1.0 ONLINE-MAX) — Dual Generative 360° + Corridor Polish:
#   - Passes 1..N-1: NVIDIA Difix3D+ (nvidia/difix_ref) anchored on nearest SeedVR2-restored real reference frames.
#   - Final Pass N (when ENABLE_COSMOS_FIXER=1 & Docker image + pretrained_fixer.pkl exist):
#     NVIDIA Fixer V2 (Cosmos Predict2 WFM trained on 3DGUT), with seamless fallback to nvidia/difix_ref.

SPLATS_DIR="{splats_dir}"
REFINE_DIR="{refine_dir}"
COLMAP_DIR="{colmap_dir}"
WORKER="{worker_path}"
TRAJ_JSON="{traj_path}"
LATEST_JSON="{latest_json}"
INVERT_SCRIPT="{invert_script}"
REFINED_MANIFEST="{refined_manifest}"
FINAL_ENU_PLY="{final_enu_ply}"
PASSES={passes}
DIFIX_MODEL="{difix_model}"
DIFIX_REPO="${{DIFIX_REPO:-/opt/Difix3D}}"
ENABLE_COSMOS_FIXER="${{ENABLE_COSMOS_FIXER:-{enable_cosmos_fixer}}}"
FIXER_REPO="${{FIXER_REPO:-/opt/Fixer}}"
FIXER_DOCKER_IMAGE="${{FIXER_DOCKER_IMAGE:-fixer-cosmos-env}}"
FIXER_MODEL_DIR="${{FIXER_MODEL_DIR:-$FIXER_REPO/models}}"
FIXER_TIMESTEP="${{FIXER_TIMESTEP:-250}}"
GSPLAT_EXAMPLES="${{GSPLAT_EXAMPLES:-/opt/gsplat/examples}}"
PATCHED_DIR="$SPLATS_DIR/trainer_casa3d"
DIFIX_PYTHON="${{DIFIX_PYTHON:-/opt/difix_venv/bin/python}}"
if [ ! -x "$DIFIX_PYTHON" ]; then
  DIFIX_PYTHON="python3"
fi

export PYTHONPATH="$PATCHED_DIR:$GSPLAT_EXAMPLES:${{PYTHONPATH:-}}"
mkdir -p "$REFINE_DIR/novel_renders" "$REFINE_DIR/difix_cleaned" "$REFINE_DIR/ckpts" "$REFINE_DIR/ply"

CUR_CKPT=""
FINAL_NORM_PLY=""
FINAL_CKPT=""

for pass in $(seq 1 "$PASSES"); do
  echo ">>> [Stage 5] Progressive 360° + Corridor pass $pass / $PASSES"
  PAIRS_JSON="$REFINE_DIR/pairs_pass_${{pass}}.json"
  RENDER_DIR="$REFINE_DIR/novel_renders/pass_${{pass}}"
  CLEAN_DIR="$REFINE_DIR/difix_cleaned/pass_${{pass}}"
  NEXT_CKPT="$REFINE_DIR/ckpts/ckpt_pass_${{pass}}.pt"
  NEXT_PLY="$REFINE_DIR/ply/point_cloud_pass_${{pass}}.ply"

  if [ -s "$NEXT_CKPT" ] && [ -s "$NEXT_PLY" ] && python3 -c "import sys, zipfile; zf = zipfile.ZipFile(sys.argv[1]); assert zf.namelist()" "$NEXT_CKPT" >/dev/null 2>&1; then
    echo ">>> [Stage 5] Pass $pass/$PASSES deja complet ($NEXT_CKPT + $NEXT_PLY) — skip (Spot resume)."
    CUR_CKPT="$NEXT_CKPT"
    FINAL_CKPT="$NEXT_CKPT"
    FINAL_NORM_PLY="$NEXT_PLY"
    continue
  fi

  CKPT_ARGS=()
  if [ -n "$CUR_CKPT" ]; then
    CKPT_ARGS=(--ckpt "$CUR_CKPT")
  fi

  # 1) Render perturbed corridor + 360° hero yaw-sweep views + nearest real/SeedVR2 reference view match
  python3 "$WORKER" render \\
    --latest-splat-json "$LATEST_JSON" \\
    "${{CKPT_ARGS[@]}}" \\
    --colmap-dir "$COLMAP_DIR" \\
    --trajectories-json "$TRAJ_JSON" \\
    --render-dir "$RENDER_DIR" \\
    --clean-dir "$CLEAN_DIR" \\
    --pairs-json "$PAIRS_JSON" \\
    --pass-idx "$pass" \\
    --total-passes "$PASSES" \\
    --width 1024 \\
    --height 576

  # 2) Single-step diffusion cleaning: NVIDIA Fixer (Cosmos V2) on final pass if available, else DifixPipeline (difix_ref)
  USE_COSMOS=0
  if [ "$ENABLE_COSMOS_FIXER" = "1" ] && [ "$pass" -eq "$PASSES" ]; then
    if command -v docker >/dev/null 2>&1 \\
       && docker image inspect "$FIXER_DOCKER_IMAGE" >/dev/null 2>&1 \\
       && [ -f "$FIXER_REPO/src/inference_pretrained_model.py" ] \\
       && [ -f "$FIXER_MODEL_DIR/pretrained/pretrained_fixer.pkl" ] \\
       && [ -f "$FIXER_MODEL_DIR/base/model_fast_tokenizer.pt" ]; then
      USE_COSMOS=1
    else
      echo ">>> [Stage 5] NVIDIA Fixer (Cosmos V2) image/repo/weights absents -> fallback propre sur $DIFIX_MODEL"
    fi
  fi

  if [ "$USE_COSMOS" = "1" ]; then
    echo ">>> [Stage 5] Final Pass $pass/$PASSES: NVIDIA Fixer (Cosmos Predict2 V2, timestep=$FIXER_TIMESTEP)"
    docker run --rm --gpus=all --ipc=host \\
      --entrypoint python \\
      -v "$FIXER_REPO/src:/work/src:ro" \\
      -v "$RENDER_DIR:/work/in:ro" \\
      -v "$CLEAN_DIR:/work/out" \\
      -v "$FIXER_MODEL_DIR:/work/models:ro" \\
      "$FIXER_DOCKER_IMAGE" \\
      /work/src/inference_pretrained_model.py \\
        --model /work/models/pretrained/pretrained_fixer.pkl \\
        --input /work/in \\
        --output /work/out \\
        --timestep "$FIXER_TIMESTEP" \\
        --resolution 1024 \\
        --batch_size 1 \\
        --warmup-iters 2
  else
    "$DIFIX_PYTHON" "$WORKER" clean \\
      --difix-repo "$DIFIX_REPO" \\
      --model-id "$DIFIX_MODEL" \\
      --pairs-json "$PAIRS_JSON"
  fi

  # 3) 3D Distillation (SelectiveAdam visibility-gated steps mixing 75% real 4K views + 25% alpha-masked Difix3D+ views + Sobel edge lock)
  DISTILL_STEPS="${{DISTILL_STEPS:-3000}}"
  DISTILL_IN_ARGS=()
  if [ -n "$CUR_CKPT" ]; then
    DISTILL_IN_ARGS=(--ckpt-in "$CUR_CKPT")
  fi
  python3 "$WORKER" distill \\
    --latest-splat-json "$LATEST_JSON" \\
    "${{DISTILL_IN_ARGS[@]}}" \\
    --colmap-dir "$COLMAP_DIR" \\
    --refine-dir "$REFINE_DIR" \\
    --pass-idx "$pass" \\
    --distill-steps "$DISTILL_STEPS" \\
    --novel-data-lambda 0.25 \\
    --novel-sample-prob 0.25 \\
    --sky-alpha-lambda 0.05 \\
    --edge-loss-lambda 0.025 \\
    --ckpt-out "$NEXT_CKPT" \\
    --ply-out "$NEXT_PLY"

  CUR_CKPT="$NEXT_CKPT"
  FINAL_CKPT="$NEXT_CKPT"
  FINAL_NORM_PLY="$NEXT_PLY"
done

# 4) Invert normalize_transform back to canonical Casablanca ENU Z-up PLY & write refined_splat.json for Stage 6
python3 "$WORKER" export-enu \\
  --zone-id "{zone_id}" \\
  --latest-splat-json "$LATEST_JSON" \\
  --invert-script "$INVERT_SCRIPT" \\
  --input-ply "$FINAL_NORM_PLY" \\
  --output-ply "$FINAL_ENU_PLY" \\
  --checkpoint-path "$FINAL_CKPT" \\
  --passes "$PASSES" \\
  --model-id "$DIFIX_MODEL" \\
  --refined-manifest "$REFINED_MANIFEST"
'''


def run_difix_refine(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Generate corridor + 360° hero yaw-sweep trajectories, Difix3D+/Cosmos Fixer worker, and Stage 6 manifest."""
    refine_dir = workdir / "05_difix_refine"
    refine_dir.mkdir(parents=True, exist_ok=True)
    splats_dir = workdir / "04_splats"

    novel_views = generate_novel_refinement_cameras(
        zone,
        num_views=zone.pipeline.difix_novel_views,
        enable_360_sweeps=zone.pipeline.enable_360_difix_sweeps,
    )
    pano_360_count = sum(1 for v in novel_views if v.get("ring") == "pano_360_sweep")
    traj_path = refine_dir / "novel_trajectories.json"
    traj_path.write_text(
        json.dumps(
            {
                "zone_id": zone.zone_id,
                "coordinate_frame": "enu_z_up",
                "enable_360_sweeps": bool(zone.pipeline.enable_360_difix_sweeps),
                "pano_360_views": pano_360_count,
                "views": novel_views,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    worker_path = refine_dir / "difix3d_worker.py"
    worker_path.write_text(DIFIX_WORKER_SCRIPT, encoding="utf-8")
    worker_path.chmod(0o755)

    final_enu_ply = refine_dir / f"{zone.zone_id}_refined_enu_z_up.ply"
    final_norm_ply = refine_dir / "ply" / f"point_cloud_pass_{zone.pipeline.difix_passes}.ply"
    final_ckpt = refine_dir / "ckpts" / f"ckpt_pass_{zone.pipeline.difix_passes}.pt"
    refined_manifest = refine_dir / "refined_splat.json"

    script_path = refine_dir / "run_difix3d_loop.sh"
    script_path.write_text(
        DIFIX_LOOP_SCRIPT.format(
            zone_id=zone.zone_id,
            splats_dir=splats_dir,
            refine_dir=refine_dir,
            colmap_dir=workdir / "03_poses",
            worker_path=worker_path,
            traj_path=traj_path,
            latest_json=splats_dir / "latest_splat.json",
            invert_script=splats_dir / "invert_normalize_ply.py",
            refined_manifest=refined_manifest,
            final_enu_ply=final_enu_ply,
            passes=zone.pipeline.difix_passes,
            difix_model=zone.pipeline.difix_model,
            enable_cosmos_fixer=1 if zone.pipeline.enable_cosmos_fixer_final_pass else 0,
        ),
        encoding="utf-8",
    )
    script_path.chmod(0o755)

    # Pre-write Stage 5 -> Stage 6 contract manifest (overwritten with live results on GPU execution)
    refined_manifest.write_text(
        json.dumps(
            {
                "zone_id": zone.zone_id,
                "ply_path": str(final_enu_ply),
                "raw_normalized_ply_path": str(final_norm_ply),
                "checkpoint_path": str(final_ckpt),
                "coordinate_frame": "enu_z_up",
                "passes_planned": zone.pipeline.difix_passes,
                "passes_completed": 0,
                "difix_model": zone.pipeline.difix_model,
                "cosmos_fixer_final_pass": bool(zone.pipeline.enable_cosmos_fixer_final_pass),
                "pano_360_views": pano_360_count,
                "prompt": "remove degradation",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    executed = False
    if not dry_run:
        subprocess.run(["bash", str(script_path)], check=True)
        executed = True

    report = {
        "stage": "s05_difix_refine",
        "dry_run": dry_run,
        "executed": executed,
        "model": zone.pipeline.difix_model,
        "prompt": "remove degradation",
        "cosmos_fixer_final_pass_enabled": bool(zone.pipeline.enable_cosmos_fixer_final_pass),
        "alternative_model": "nv-tlabs/Fixer (Cosmos-Predict2 0.6B, cosmos-predict2-container:1.2, --timestep 250, unconditioned)",
        "passes": zone.pipeline.difix_passes,
        "distill_steps_per_pass": 5000,
        "novel_data_lambda": 0.3,
        "edge_loss_lambda": 0.025,
        "enable_360_sweeps": bool(zone.pipeline.enable_360_difix_sweeps),
        "pano_360_views": pano_360_count,
        "novel_views_planned": len(novel_views),
        "trajectories_file": str(traj_path),
        "worker_script": str(worker_path),
        "script": str(script_path),
        "refined_splat_manifest": str(refined_manifest),
        "expected_refined_ply": str(final_enu_ply),
    }
    (refine_dir / "difix_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
