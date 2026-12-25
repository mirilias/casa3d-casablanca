"""Stage 3: Multi-video pose recovery (hloc ALIKED+LightGlue+RoMa v2 + COLMAP 4.2 global_mapper) & ENU Sim(3) alignment."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from casa3d.config import ZoneConfig
from casa3d.geo import (
    Sim3Transform,
    apply_sim3_to_colmap_sparse,
    estimate_sim3_ransac,
    estimate_sim3_umeyama,
    wgs84_to_enu,
)

HLOC_BRIDGE_SCRIPT = '''#!/usr/bin/env python3
"""GPU Worker: hloc (ALIKED + LightGlue + MegaLoc top-K=40 + RoMa v2 air-to-ground bridge) -> COLMAP DB.

Bridges extreme viewpoint/scale jumps between street-level walking/driving/cycling videos and
high-altitude drone flyovers of Twin Center / Bd Al Massira Al Khadra while respecting:
  - Per-modality camera models (SIMPLE_RADIAL walk/drone, OPENCV_FISHEYE wide drive/bike,
    single_camera_per_image for heterogeneous cam_stills_* folders)
  - Exact Stage 2 COLMAP SfM masks (02_masks/sfm_masks/<rel.parent>/<rel.name>.png)
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

VALID_EXTS = {".jpg", ".jpeg", ".png"}


def _camera_policy(folder: str, modality_map: dict[str, str]) -> tuple[str, bool]:
    """Return (colmap_camera_model, share_per_folder) for a camera folder."""
    if folder.startswith("cam_stills_pano360_") or "pano360" in folder:
        # Exact analytical 90 deg square pinhole reprojections (f = 0.5 * W, zero distortion)
        return ("SIMPLE_PINHOLE", True)
    if folder.startswith("cam_stills_") or "stills" in folder:
        return ("SIMPLE_RADIAL", False)
    base = folder.rsplit("_shot", 1)[0] if "_shot" in folder else folder
    modality = modality_map.get(base, modality_map.get(folder, "walking"))
    if modality in {"driving", "cycling"}:
        return ("OPENCV_FISHEYE", True)
    return ("SIMPLE_RADIAL", True)


def _iter_h5_feature_names(h5_file) -> list[str]:
    """Recursively collect leaf image keys (containing 'keypoints') from an hloc features.h5."""
    names: list[str] = []

    def _visit(name: str, obj) -> None:
        if hasattr(obj, "keys") and "keypoints" in obj:
            names.append(name)

    h5_file.visititems(_visit)
    return names


def _filter_keypoints_with_masks(features_h5: Path, masks_dir: Path) -> int:
    """Zero/drop extracted keypoints falling inside masked (0) regions of sfm_masks."""
    import h5py  # type: ignore

    removed_total = 0
    with h5py.File(str(features_h5), "r+") as f:
        if bool(f.attrs.get("casa3d_masks_filtered", False)):
            print("[hloc] Features already mask-filtered (casa3d_masks_filtered=True); skipping.")
            return 0
        for img_name in _iter_h5_feature_names(f):
            rel = Path(img_name)
            mask_path = masks_dir / rel.parent / f"{rel.name}.png"
            if not mask_path.is_file():
                continue
            mask = np.array(Image.open(mask_path).convert("L"))
            grp = f[img_name]
            kpts = grp["keypoints"][:]
            if len(kpts) == 0:
                continue
            xs = np.clip(np.round(kpts[:, 0]).astype(np.int32), 0, mask.shape[1] - 1)
            ys = np.clip(np.round(kpts[:, 1]).astype(np.int32), 0, mask.shape[0] - 1)
            keep = mask[ys, xs] > 127
            if np.all(keep):
                continue
            removed_total += int((~keep).sum())
            n_kpts = len(keep)
            for ds_name in list(grp.keys()):
                arr = grp[ds_name][:]
                if ds_name == "descriptors" and arr.ndim == 2 and arr.shape[1] == n_kpts:
                    del grp[ds_name]
                    grp.create_dataset(ds_name, data=arr[:, keep])
                elif arr.shape[0] == n_kpts:
                    del grp[ds_name]
                    grp.create_dataset(ds_name, data=arr[keep])
                elif arr.ndim == 2 and arr.shape[1] == n_kpts:
                    del grp[ds_name]
                    grp.create_dataset(ds_name, data=arr[:, keep])
        f.attrs["casa3d_masks_filtered"] = True
    return removed_total


def _build_sequential_pairs(
    images_by_folder: dict[str, list[str]],
    overlap: int = 15,
    quadratic_steps: tuple[int, ...] = (1, 2, 4, 8, 16),
) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for folder, imgs in images_by_folder.items():
        if folder.startswith("cam_stills_") or "stills" in folder:
            continue
        n = len(imgs)
        for i in range(n):
            for d in range(1, min(overlap + 1, n - i)):
                a, b = imgs[i], imgs[i + d]
                pairs.add((a, b) if a < b else (b, a))
            for q in quadratic_steps:
                j = i + overlap + q
                if j < n:
                    a, b = imgs[i], imgs[j]
                    pairs.add((a, b) if a < b else (b, a))
    return pairs


def _append_roma_v2_bridge_matches(
    images_dir: Path,
    masks_dir: Path,
    bridge_pairs: list[tuple[str, str]],
    features_h5: Path,
    matches_h5: Path,
    max_matches_per_pair: int = 1024,
) -> int:
    """Optionally run RoMa v2 (air-to-ground dense matcher) on street<->drone bridge pairs.

    Uses hloc's exact names_to_pair() key layout and preserves existing LightGlue matches
    (handling both forward and reversed pair orientation in matches.h5).
    """
    if not bridge_pairs:
        return 0
    try:
        import h5py  # type: ignore
        import torch  # type: ignore
        import romatch  # type: ignore
        from hloc.utils.parsers import names_to_pair  # type: ignore
    except ImportError:
        print("[hloc-bridge] romatch not installed; relying on ALIKED+LightGlue cross-view matches.")
        return 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_fn = getattr(romatch, "roma_v2_outdoor", None) or getattr(romatch, "roma_outdoor", None)
    if model_fn is None:
        return 0
    roma = model_fn(device=device)
    bridged = 0
    with h5py.File(str(features_h5), "r+") as f_feat, h5py.File(str(matches_h5), "a") as f_mat:
        for img_a, img_b in bridge_pairs:
            pa, pb = images_dir / img_a, images_dir / img_b
            if not pa.is_file() or not pb.is_file():
                continue
            with Image.open(pa) as ia, Image.open(pb) as ib:
                wa, ha = ia.size
                wb, hb = ib.size
            warp, certainty = roma.match(str(pa), str(pb), device=device)
            matches_raw, cert = roma.sample(warp, certainty, num=max_matches_per_pair)
            kpts_a, kpts_b = roma.to_pixel_coordinates(matches_raw, ha, wa, hb, wb)
            kpts_a_np = kpts_a.detach().cpu().numpy().astype(np.float32)
            kpts_b_np = kpts_b.detach().cpu().numpy().astype(np.float32)
            cert_np = cert.detach().cpu().numpy().astype(np.float32)

            # Respect sfm_masks on both images
            valid = cert_np > 0.25
            for rel_str, kpts_xy in ((img_a, kpts_a_np), (img_b, kpts_b_np)):
                m_path = masks_dir / Path(rel_str).parent / f"{Path(rel_str).name}.png"
                if m_path.is_file():
                    m_arr = np.array(Image.open(m_path).convert("L"))
                    xs = np.clip(np.round(kpts_xy[:, 0]).astype(np.int32), 0, m_arr.shape[1] - 1)
                    ys = np.clip(np.round(kpts_xy[:, 1]).astype(np.int32), 0, m_arr.shape[0] - 1)
                    valid &= m_arr[ys, xs] > 127
            kpts_a_np = kpts_a_np[valid]
            kpts_b_np = kpts_b_np[valid]
            cert_valid = np.clip(cert_np[valid], 0.0, 1.0).astype(np.float32)
            if len(kpts_a_np) < 30:
                continue

            # Append RoMa keypoints onto existing feature arrays and record offsets
            for name_i, new_kpts in ((img_a, kpts_a_np), (img_b, kpts_b_np)):
                grp = f_feat[name_i]
                old_kpts = grp["keypoints"][:]
                merged = np.concatenate([old_kpts, new_kpts], axis=0)
                del grp["keypoints"]
                grp.create_dataset("keypoints", data=merged)
                if "scores" in grp:
                    old_sc = grp["scores"][:]
                    del grp["scores"]
                    grp.create_dataset(
                        "scores",
                        data=np.concatenate([old_sc, np.ones(len(new_kpts), dtype=old_sc.dtype)]),
                    )
                if "descriptors" in grp:
                    old_desc = grp["descriptors"][:]
                    pad = np.zeros((old_desc.shape[0], len(new_kpts)), dtype=old_desc.dtype)
                    del grp["descriptors"]
                    grp.create_dataset("descriptors", data=np.concatenate([old_desc, pad], axis=1))

            total_a = len(f_feat[img_a]["keypoints"])
            total_b = len(f_feat[img_b]["keypoints"])
            off_a = total_a - len(kpts_a_np)
            off_b = total_b - len(kpts_b_np)
            idx_range = np.arange(len(kpts_a_np), dtype=np.int32)

            # Use hloc's canonical names_to_pair key and preserve existing LightGlue matches
            key_fwd = names_to_pair(img_a, img_b)
            key_rev = names_to_pair(img_b, img_a)
            if key_rev in f_mat and key_fwd not in f_mat:
                target_key = key_rev
                old_m0 = f_mat[target_key]["matches0"][:]
                old_s0 = (
                    f_mat[target_key]["matching_scores0"][:]
                    if "matching_scores0" in f_mat[target_key]
                    else np.zeros(len(old_m0), dtype=np.float32)
                )
                matches0 = np.full(total_b, -1, dtype=np.int32)
                scores0 = np.zeros(total_b, dtype=np.float32)
                copy_len = min(len(old_m0), off_b)
                matches0[:copy_len] = old_m0[:copy_len]
                scores0[:copy_len] = old_s0[:copy_len]
                matches0[off_b + idx_range] = off_a + idx_range
                scores0[off_b + idx_range] = cert_valid
            else:
                target_key = key_fwd
                matches0 = np.full(total_a, -1, dtype=np.int32)
                scores0 = np.zeros(total_a, dtype=np.float32)
                if target_key in f_mat:
                    old_m0 = f_mat[target_key]["matches0"][:]
                    old_s0 = (
                        f_mat[target_key]["matching_scores0"][:]
                        if "matching_scores0" in f_mat[target_key]
                        else np.zeros(len(old_m0), dtype=np.float32)
                    )
                    copy_len = min(len(old_m0), off_a)
                    matches0[:copy_len] = old_m0[:copy_len]
                    scores0[:copy_len] = old_s0[:copy_len]
                matches0[off_a + idx_range] = off_b + idx_range
                scores0[off_a + idx_range] = cert_valid

            if target_key in f_mat:
                del f_mat[target_key]
            grp_m = f_mat.create_group(target_key)
            grp_m.create_dataset("matches0", data=matches0)
            grp_m.create_dataset("matching_scores0", data=scores0)
            bridged += 1
    return bridged


def _run_fast_lightglue_matching(
    match_conf: dict,
    pairs_path: Path,
    feat_h5: Path,
    matches_h5: Path,
) -> Path:
    """High-throughput GPU-resident LightGlue matcher avoiding hloc per-pair HDF5 & 66MB image allocs.

    hloc's default FeaturePairsDataset reopens features.h5 twice per pair, allocates two dummy
    (1, H, W) float32 tensors (~66 MB/pair at 4K) with pin_memory=True, and uses a 5-thread
    HDF5 WorkQueue that leaks >140 GB RAM and stalls H100 GPUs at ~3.5 pairs/s.
    Preloads features ONCE (on GPU VRAM when <=25% of VRAM, else host RAM), passes image_size
    directly to LightGlue(mp=True, flash=True), and writes matches through one open HDF5 handle
    using hloc's exact matches0 (int16) + matching_scores0 (float16) schema.
    """
    import h5py  # type: ignore
    import torch  # type: ignore
    from tqdm import tqdm  # type: ignore
    from hloc.match_features import find_unique_new_pairs  # type: ignore
    from hloc.utils.parsers import names_to_pair, parse_retrieval  # type: ignore
    from lightglue import LightGlue  # type: ignore

    pairs_dict = parse_retrieval(pairs_path)
    raw_pairs = [(q, r) for q, rs in pairs_dict.items() for r in rs]
    pairs = find_unique_new_pairs(raw_pairs, matches_h5 if matches_h5.exists() else None)
    if not pairs:
        print(f"[hloc-fast] All pairs already present in {matches_h5.name}; skipping LightGlue.", flush=True)
        return matches_h5

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    if device == "cuda" and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        # cuDNN 9 SDPA on Hopper/Blackwell caches a ~5-15 MB execution plan per unique (M, N)
        # masked keypoint length tuple, leaking >140 GB host RAM and stalling at ~3.5 pairs/s.
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    model_conf = match_conf.get("model", {})
    lg_features = str(model_conf.get("features", "aliked"))
    model = (
        LightGlue(
            features=lg_features,
            depth_confidence=float(model_conf.get("depth_confidence", 0.95)),
            width_confidence=float(model_conf.get("width_confidence", 0.99)),
            mp=use_amp,
            flash=use_amp,
        )
        .eval()
        .to(device)
    )

    needed = sorted({name for pair in pairs for name in pair})
    keep_on_gpu = False
    if device == "cuda":
        total_vram = torch.cuda.get_device_properties(0).total_memory
        est_bytes = feat_h5.stat().st_size * 2
        keep_on_gpu = est_bytes < int(total_vram * 0.25)

    feats_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    desc_dtype = torch.float16 if use_amp else torch.float32
    with h5py.File(str(feat_h5), "r", libver="latest") as f_in:
        for name in needed:
            grp = f_in[name]
            kpts_np = np.asarray(grp["keypoints"][:], dtype=np.float32)  # [M, 2]
            desc_np = np.asarray(grp["descriptors"][:], dtype=np.float32)  # [D, M] in hloc
            if desc_np.ndim == 2 and desc_np.shape[1] == len(kpts_np):
                desc_np = desc_np.T  # -> [M, D] expected by LightGlue
            desc_np = np.ascontiguousarray(desc_np)
            if "image_size" in grp:
                size_np = np.asarray(grp["image_size"][:], dtype=np.float32)  # [W, H]
            else:
                size_np = np.array([1.0, 1.0], dtype=np.float32)

            kpts_t = torch.from_numpy(kpts_np).unsqueeze(0)
            desc_t = torch.from_numpy(desc_np).to(dtype=desc_dtype).unsqueeze(0).contiguous()
            size_t = torch.from_numpy(size_np).unsqueeze(0)
            if keep_on_gpu:
                kpts_t = kpts_t.to(device)
                desc_t = desc_t.to(device)
                size_t = size_t.to(device)
            feats_cache[name] = (kpts_t, desc_t, size_t)

    loc_str = "GPU VRAM" if keep_on_gpu else "host RAM"
    print(
        f"[hloc-fast] Preloaded {len(feats_cache)} feature sets into {loc_str}; "
        f"matching {len(pairs)} pairs with LightGlue({lg_features}, mp={use_amp}, flash={use_amp}).",
        flush=True,
    )

    matches_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(matches_h5), "a", libver="latest") as f_out, torch.inference_mode():
        for idx, (name0, name1) in enumerate(tqdm(pairs, smoothing=0.1), start=1):
            k0, d0, s0 = feats_cache[name0]
            k1, d1, s1 = feats_cache[name1]
            m0_len = int(k0.shape[1])
            n1_len = int(k1.shape[1])
            if m0_len == 0 or n1_len == 0:
                matches_np = np.full(m0_len, -1, dtype=np.int16)
                scores_np = np.zeros(m0_len, dtype=np.float16)
            else:
                if not keep_on_gpu:
                    k0 = k0.to(device, non_blocking=True)
                    d0 = d0.to(device, non_blocking=True)
                    s0 = s0.to(device, non_blocking=True)
                    k1 = k1.to(device, non_blocking=True)
                    d1 = d1.to(device, non_blocking=True)
                    s1 = s1.to(device, non_blocking=True)
                pred = model(
                    {
                        "image0": {"keypoints": k0, "descriptors": d0, "image_size": s0},
                        "image1": {"keypoints": k1, "descriptors": d1, "image_size": s1},
                    }
                )
                matches_np = pred["matches0"][0].to(dtype=torch.int16).cpu().numpy()
                scores_np = pred["matching_scores0"][0].to(dtype=torch.float16).cpu().numpy()

            pair_key = names_to_pair(name0, name1)
            if pair_key in f_out:
                del f_out[pair_key]
            grp = f_out.create_group(pair_key)
            grp.create_dataset("matches0", data=matches_np)
            grp.create_dataset("matching_scores0", data=scores_np)
            if idx % 2000 == 0:
                f_out.flush()

    del feats_cache, model
    if device == "cuda":
        torch.cuda.empty_cache()
    return matches_h5


def _import_matches_fast(
    image_ids: dict[str, int],
    db,
    pairs_all_path: Path,
    matches_h5: Path,
    min_tentative_matches: int = 15,
) -> tuple[int, int]:
    """Import hloc matches into an open pycolmap.Database using one single HDF5 file handle."""
    import h5py  # type: ignore
    from tqdm import tqdm  # type: ignore
    from hloc.utils.io import find_pair  # type: ignore

    lines = [ln.split() for ln in pairs_all_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    matched: set[tuple[int, int]] = set()
    written = 0
    skipped_low = 0
    with h5py.File(str(matches_h5), "r", libver="latest") as f_mat:
        for parts in tqdm(lines, desc="Importing matches", smoothing=0.1):
            if len(parts) != 2:
                continue
            name0, name1 = parts[0], parts[1]
            if name0 not in image_ids or name1 not in image_ids:
                continue
            id0, id1 = image_ids[name0], image_ids[name1]
            pair_id = (id0, id1) if id0 < id1 else (id1, id0)
            if pair_id in matched:
                continue
            matched.add(pair_id)
            pair_key, reverse = find_pair(f_mat, name0, name1)
            m0 = f_mat[pair_key]["matches0"][:]
            idx = np.where(m0 != -1)[0]
            if len(idx) < min_tentative_matches:
                skipped_low += 1
                continue
            matches = np.stack([idx, m0[idx]], axis=-1).astype(np.uint32, copy=False)
            if reverse:
                matches = np.ascontiguousarray(np.flip(matches, axis=-1))
            db.write_matches(id0, id1, matches)
            written += 1
    return written, skipped_low


def _populate_colmap_db_pycolmap(
    db_path: Path,
    images_dir: Path,
    rel_images: list[str],
    modality_map: dict[str, str],
    pairs_all_path: Path,
    feat_h5: Path,
    matches_h5: Path,
) -> dict[str, int]:
    """Populate a COLMAP 4.2+ database natively via pycolmap (valid cameras, rigs, frames & images).

    Avoids raw SQLite camera deletion (which breaks COLMAP 4.x rigs/rig_sensors/frames foreign keys)
    and supports hloc@main's open `pycolmap.Database` signature for import_features/import_matches.
    """
    import contextlib
    import inspect
    import pycolmap  # type: ignore
    from hloc.triangulation import import_features, import_matches  # type: ignore

    if db_path.exists():
        db_path.unlink()
    with pycolmap.Database.open(db_path) as _:
        pass

    # Partition images by (camera_model, share_per_folder) so ImageReader creates exact COLMAP 4.x rigs & cameras
    buckets: dict[tuple[str, bool], list[str]] = defaultdict(list)
    for rel in rel_images:
        folder = Path(rel).parent.name
        model_name, share_folder = _camera_policy(folder, modality_map)
        buckets[(model_name, share_folder)].append(rel)

    for (model_name, share_folder), img_list in sorted(buckets.items()):
        cam_mode = pycolmap.CameraMode.PER_FOLDER if share_folder else pycolmap.CameraMode.PER_IMAGE
        opts = pycolmap.ImageReaderOptions()
        opts.camera_model = model_name
        if model_name == "SIMPLE_PINHOLE":
            opts.default_focal_length_factor = 0.5
        elif model_name == "OPENCV_FISHEYE":
            opts.default_focal_length_factor = 0.85
        else:
            opts.default_focal_length_factor = 1.15
        pycolmap.import_images(
            db_path,
            images_dir,
            cam_mode,
            image_names=sorted(img_list),
            options=opts,
        )

    with pycolmap.Database.open(db_path) as db:
        image_ids: dict[str, int] = {img.name: int(img.image_id) for img in db.read_all_images()}
        if not image_ids:
            raise RuntimeError(f"pycolmap.import_images imported 0 images into {db_path}")

        # hloc@main expects an open pycolmap.Database; older hloc accepted database_path: Path
        feat_params = list(inspect.signature(import_features).parameters.keys())
        uses_open_db = len(feat_params) >= 2 and feat_params[1] in {"db", "database"}
        if uses_open_db:
            tx_ctx = (
                pycolmap.DatabaseTransaction(db)
                if hasattr(pycolmap, "DatabaseTransaction")
                else contextlib.nullcontext()
            )
            with tx_ctx:
                import_features(image_ids, db, feat_h5)
                written, skipped_low = _import_matches_fast(image_ids, db, pairs_all_path, matches_h5)
            print(
                f"[hloc-fast] Imported {written} match pairs into COLMAP DB "
                f"(skipped {skipped_low} pairs with <15 tentative matches).",
                flush=True,
            )

    if not uses_open_db:
        import_features(image_ids, db_path, feat_h5)
        import_matches(image_ids, db_path, pairs_all_path, matches_h5)

    return image_ids


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--images-dir", required=True)
    p.add_argument("--masks-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--db-path", required=True)
    p.add_argument("--modality-json", required=True)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--max-bridge-pairs", type=int, default=400)
    args = p.parse_args()

    from hloc import extract_features, match_features, pairs_from_retrieval  # type: ignore

    images_dir = Path(args.images_dir)
    masks_dir = Path(args.masks_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db_path)
    modality_map: dict[str, str] = json.loads(Path(args.modality_json).read_text(encoding="utf-8"))

    rel_images = sorted(
        str(pth.relative_to(images_dir))
        for pth in images_dir.rglob("*")
        if pth.is_file() and pth.suffix.lower() in VALID_EXTS
    )
    if not rel_images:
        raise RuntimeError(f"No images found under {images_dir}")

    images_by_folder: dict[str, list[str]] = defaultdict(list)
    drone_set: set[str] = set()
    for rel in rel_images:
        folder = Path(rel).parent.name
        images_by_folder[folder].append(rel)
        base = folder.rsplit("_shot", 1)[0] if "_shot" in folder else folder
        if modality_map.get(base, modality_map.get(folder)) == "drone":
            drone_set.add(rel)

    # 1. Global retrieval (MegaLoc -> EigenPlaces -> NetVLAD fallback)
    retrieval_conf = None
    for cand in ("megaloc", "eigenplaces", "netvlad"):
        if cand in extract_features.confs:
            retrieval_conf = extract_features.confs[cand]
            break
    if retrieval_conf is None:
        raise RuntimeError("No global retrieval model found in hloc.extract_features.confs")

    global_h5 = extract_features.main(retrieval_conf, images_dir, work_dir)
    pairs_ret_path = work_dir / "pairs_retrieval.txt"
    pairs_from_retrieval.main(global_h5, pairs_ret_path, num_matched=args.top_k)

    # 2. Merge retrieval pairs + intra-video sequential pairs
    all_pairs: set[tuple[str, str]] = _build_sequential_pairs(images_by_folder)
    bridge_pairs: list[tuple[str, str]] = []
    for line in pairs_ret_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        a, b = parts[0], parts[1]
        key = (a, b) if a < b else (b, a)
        all_pairs.add(key)
        if (a in drone_set) != (b in drone_set):
            bridge_pairs.append(key)

    pairs_all_path = work_dir / "pairs_all.txt"
    pairs_all_path.write_text(
        "\\n".join(f"{a} {b}" for a, b in sorted(all_pairs)) + "\\n",
        encoding="utf-8",
    )

    # 3. Local learned features (ALIKED-N16 -> SuperPoint fallback) + SfM mask filtering
    feat_key = "aliked-n16" if "aliked-n16" in extract_features.confs else "superpoint_max"
    match_key = "aliked+lightglue" if (feat_key == "aliked-n16" and "aliked+lightglue" in match_features.confs) else "superpoint+lightglue"
    feat_h5 = extract_features.main(extract_features.confs[feat_key], images_dir, work_dir)
    dropped = _filter_keypoints_with_masks(feat_h5, masks_dir)
    print(f"[hloc] Extracted {feat_key} features; filtered {dropped} masked dynamic/sky keypoints.")

    match_conf = match_features.confs[match_key]
    matches_out = work_dir / "matches_lightglue.h5"
    try:
        matches_h5 = _run_fast_lightglue_matching(
            match_conf,
            pairs_all_path,
            feat_h5,
            matches_out,
        )
    except ImportError:
        matches_h5 = match_features.main(
            match_conf,
            pairs_all_path,
            features=feat_h5,
            matches=work_dir / "matches_lightglue.h5",
        )

    # 4. RoMa v2 dense air-to-ground bridge on top street<->drone pairs
    unique_bridge = list(dict.fromkeys(bridge_pairs))[: args.max_bridge_pairs]
    bridged = _append_roma_v2_bridge_matches(
        images_dir, masks_dir, unique_bridge, feat_h5, matches_h5
    )
    print(f"[hloc] Bridged {bridged}/{len(unique_bridge)} street<->drone pairs via RoMa v2.")

    # 5. Populate COLMAP 4.2+ database natively via pycolmap (cameras + rigs + frames + features + matches)
    image_ids = _populate_colmap_db_pycolmap(
        db_path, images_dir, rel_images, modality_map, pairs_all_path, feat_h5, matches_h5
    )
    print(f"[hloc] Populated COLMAP 4.x database {db_path} ({len(image_ids)} images, {len(all_pairs)} pairs).")


if __name__ == "__main__":
    main()
'''


APPLY_SIM3_SCRIPT = '''#!/usr/bin/env python3
"""Apply a computed 03_poses/geo_transform.json Sim(3) transform to COLMAP sparse/0 (ENU Z-up)."""
import argparse
import json
import shutil
from pathlib import Path

from casa3d.geo import Sim3Transform, apply_sim3_to_colmap_sparse


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sparse-dir", required=True)
    p.add_argument("--geo-transform", required=True)
    p.add_argument("--backup-dir", default="")
    args = p.parse_args()

    sparse = Path(args.sparse_dir)
    tf_data = json.loads(Path(args.geo_transform).read_text(encoding="utf-8"))
    sim3 = Sim3Transform(
        scale=float(tf_data["scale"]),
        rotation=[[float(v) for v in row] for row in tf_data["rotation"]],
        translation=tuple(float(v) for v in tf_data["translation"]),  # type: ignore[arg-type]
        rmse_m=float(tf_data.get("rmse_m", 0.0)),
    )
    if args.backup_dir:
        bkp = Path(args.backup_dir)
        if not bkp.exists():
            shutil.copytree(sparse, bkp)
    summary = apply_sim3_to_colmap_sparse(sparse, sim3)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
'''


def _build_sfm_script(zone: ZoneConfig, workdir: Path) -> str:
    images_dir = workdir / "01_ingest" / "images"
    sfm_masks_dir = workdir / "02_masks" / "sfm_masks"
    gps_enu_path = workdir / "01_ingest" / "gps_priors_enu.txt"
    pose_dir = workdir / "03_poses"
    db_path = pose_dir / "colmap.db"
    sparse_dir = pose_dir / "sparse"
    hloc_dir = pose_dir / "hloc_work"
    hloc_script = pose_dir / "run_hloc_bridge.py"
    apply_sim3_script = pose_dir / "apply_sim3_sparse.py"
    modality_json = pose_dir / "camera_modalities.json"
    geo_transform_path = pose_dir / "geo_transform.json"

    sfm_backend = zone.pipeline.sfm_backend
    feature_matcher = getattr(zone.pipeline, "feature_matcher", "hloc_aliked_lightglue")
    use_hloc = feature_matcher == "hloc_aliked_lightglue"
    use_global = sfm_backend in {"colmap_global", "glomap"}

    wide_groups = sorted(
        {s.camera_group for s in zone.youtube_sources if s.modality in {"driving", "cycling"}}
    )
    wide_pattern = "|".join(wide_groups) if wide_groups else "__none__"

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'IMAGES_DIR="{images_dir}"',
        f'SFM_MASKS_DIR="{sfm_masks_dir}"',
        f'GPS_ENU="{gps_enu_path}"',
        f'POSE_DIR="{pose_dir}"',
        f'DB="{db_path}"',
        f'SPARSE_DIR="{sparse_dir}"',
        f'mkdir -p "$SPARSE_DIR" "{hloc_dir}"',
        "",
        f"# Casa3D Stage 3 ({zone.pipeline.quality_profile.upper()}) — COLMAP 4.2.x + hloc (ALIKED+LightGlue+MegaLoc+RoMa v2)",
        "# - Zero exhaustive_matcher, zero CPU SIFT affine/DSP fallback",
        "# - Per-modality camera models: SIMPLE_RADIAL (walk/drone), OPENCV_FISHEYE (drive/bike), single_camera_per_image (cam_stills_*)",
        "# - Exact COLMAP mask path: 02_masks/sfm_masks/<rel.parent>/<rel.name>.png",
        "",
        "# Detect COLMAP 4.x vs legacy 3.x flag names",
        'GUIDED_FLAG="--FeatureMatching.guided_matching 1"',
        'if ! colmap vocab_tree_matcher -h 2>&1 | grep -q "FeatureMatching.guided_matching"; then',
        '  GUIDED_FLAG="--SiftMatching.guided_matching 1"',
        "fi",
        "",
        "run_colmap_native_extract_match() {",
        '  rm -f "$DB"',
        '  local feat_type_args=""',
        '  if colmap feature_extractor -h 2>&1 | grep -q "FeatureExtraction.type"; then',
        '    feat_type_args="--FeatureExtraction.type ALIKED_N16ROT"',
        "  else",
        '    feat_type_args="--SiftExtraction.max_num_features 8192"',
        "  fi",
        '  for cam_dir in "$IMAGES_DIR"/*/; do',
        '    [ -d "$cam_dir" ] || continue',
        '    cam_name=$(basename "$cam_dir")',
        '    img_list="$POSE_DIR/list_${cam_name}.txt"',
        '    (cd "$IMAGES_DIR" && find "$cam_name" -type f \\( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \\) | sort) > "$img_list"',
        '    [ -s "$img_list" ] || continue',
        '    if [[ "$cam_name" == cam_stills_pano360_* || "$cam_name" == *pano360* ]]; then',
        '      cam_model="SIMPLE_PINHOLE"',
        '      share_flag="--ImageReader.single_camera_per_folder 1 --ImageReader.default_focal_length_factor 0.5"',
        '    elif [[ "$cam_name" == cam_stills_* || "$cam_name" == *stills* ]]; then',
        '      cam_model="SIMPLE_RADIAL"',
        '      share_flag="--ImageReader.single_camera_per_image 1"',
        f'    elif [[ "$cam_name" =~ ^({wide_pattern})(_shot[0-9]+)?$ ]]; then',
        '      cam_model="OPENCV_FISHEYE"',
        '      share_flag="--ImageReader.single_camera_per_folder 1"',
        "    else",
        '      cam_model="SIMPLE_RADIAL"',
        '      share_flag="--ImageReader.single_camera_per_folder 1"',
        "    fi",
        '    echo ">>> [COLMAP Extract] $cam_name -> $cam_model ($share_flag)"',
        '    # shellcheck disable=SC2086',
        '    colmap feature_extractor \\',
        '      --database_path "$DB" \\',
        '      --image_path "$IMAGES_DIR" \\',
        '      --image_list_path "$img_list" \\',
        '      --ImageReader.mask_path "$SFM_MASKS_DIR" \\',
        '      --ImageReader.camera_model "$cam_model" \\',
        "      $share_flag $feat_type_args",
        "  done",
        "",
        "  # Sequential matching (intra-video trajectories) + vocab-tree / transitive cross-video matching (NO exhaustive_matcher!)",
        "  # shellcheck disable=SC2086",
        '  colmap sequential_matcher \\',
        '    --database_path "$DB" \\',
        "    --SequentialMatching.overlap 18 \\",
        "    --SequentialMatching.quadratic_overlap 1 \\",
        "    --SequentialMatching.loop_detection 0 \\",
        "    $GUIDED_FLAG",
        '  VOCAB_TREE="${COLMAP_VOCAB_TREE:-/opt/colmap/vocab_tree_flickr100K_words256K.bin}"',
        '  if [ -f "$VOCAB_TREE" ]; then',
        "    # shellcheck disable=SC2086",
        '    colmap vocab_tree_matcher \\',
        '      --database_path "$DB" \\',
        '      --VocabTreeMatching.vocab_tree_path "$VOCAB_TREE" \\',
        "      --VocabTreeMatching.num_images 40 \\",
        "      $GUIDED_FLAG",
        "  else",
        '    echo ">>> [INFO] Vocab tree not cached at $VOCAB_TREE; running transitive_matcher fallback"',
        '    colmap transitive_matcher --database_path "$DB" --TransitiveMatching.batch_size 1000',
        "  fi",
        "}",
        "",
    ]

    if use_hloc:
        lines.extend(
            [
                "# Primary matching backend: hloc (ALIKED + fast GPU-resident LightGlue + MegaLoc top-K=20 + RoMa v2 air-to-ground bridge)",
                'if python3 -c "import hloc" >/dev/null 2>&1; then',
                f'  python3 "{hloc_script}" \\',
                '    --images-dir "$IMAGES_DIR" \\',
                '    --masks-dir "$SFM_MASKS_DIR" \\',
                f'    --work-dir "{hloc_dir}" \\',
                '    --db-path "$DB" \\',
                f'    --modality-json "{modality_json}" \\',
                "    --top-k 20 \\",
                "    --max-bridge-pairs 400",
                "  # Run COLMAP geometric verification on imported hloc + RoMa v2 matches",
                '  if colmap geometric_verifier -h >/dev/null 2>&1; then',
                '    colmap geometric_verifier --database_path "$DB"',
                "  else",
                '    colmap matches_importer --database_path "$DB" --match_list_path "' + str(hloc_dir / "pairs_all.txt") + '" --match_type pairs',
                "  fi",
                "else",
                '  echo ">>> [WARN] hloc not installed — falling back to COLMAP 4.2 native ALIKED/GPU feature pipeline"',
                "  run_colmap_native_extract_match",
                "fi",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "run_colmap_native_extract_match",
                "",
            ]
        )

    lines.extend(
        [
            "# Learned single-view focal calibration (AnyCalib) + view-graph calibration before global_mapper",
            "# Essential for ffmpeg-extracted YouTube frames which have zero EXIF focal metadata.",
            'if colmap single_view_calibrator -h >/dev/null 2>&1; then',
            '  echo ">>> [COLMAP 4.2] Running single_view_calibrator (AnyCalib)"',
            '  colmap single_view_calibrator --database_path "$DB" --image_path "$IMAGES_DIR" || true',
            "fi",
            'if colmap view_graph_calibrator -h >/dev/null 2>&1; then',
            '  echo ">>> [COLMAP 4.2] Running view_graph_calibrator (backing up DB first)"',
            '  cp "$DB" "$POSE_DIR/colmap_pre_vgc.db"',
            '  colmap view_graph_calibrator --database_path "$DB" || cp "$POSE_DIR/colmap_pre_vgc.db" "$DB"',
            "fi",
            "",
        ]
    )

    if use_global:
        lines.extend(
            [
                "# Mapping: COLMAP 4.2 integrated global_mapper (ex-GLOMAP) -> legacy glomap -> GPU incremental fallback",
                'if colmap global_mapper -h >/dev/null 2>&1; then',
                '  echo ">>> [COLMAP 4.2] Running colmap global_mapper"',
                '  colmap global_mapper \\',
                '    --database_path "$DB" \\',
                '    --image_path "$IMAGES_DIR" \\',
                '    --output_path "$SPARSE_DIR"',
                'elif command -v glomap >/dev/null 2>&1; then',
                '  echo ">>> [LEGACY] Running standalone glomap mapper"',
                '  glomap mapper \\',
                '    --database_path "$DB" \\',
                '    --image_path "$IMAGES_DIR" \\',
                '    --output_path "$SPARSE_DIR"',
                "else",
                '  echo ">>> [FALLBACK] global_mapper/glomap absent — running incremental colmap mapper (GPU BA)"',
                '  colmap mapper \\',
                '    --database_path "$DB" \\',
                '    --image_path "$IMAGES_DIR" \\',
                '    --output_path "$SPARSE_DIR" \\',
                "    --Mapper.ba_use_gpu 1",
                "fi",
                "",
            ]
        )
    else:
        lines.extend(
            [
                'colmap mapper \\',
                '  --database_path "$DB" \\',
                '  --image_path "$IMAGES_DIR" \\',
                '  --output_path "$SPARSE_DIR" \\',
                "  --Mapper.ba_use_gpu 1",
                "",
            ]
        )

    lines.extend(
        [
            "# Merge disconnected submodels only if model_merger actually increases registered image count",
            "# (COLMAP 4.2.1 model_merger can return exit code 0 even after printing '=> Merge failed')",
            'if [ -d "$SPARSE_DIR/0" ] && [ -d "$SPARSE_DIR/1" ]; then',
            '  echo ">>> [MERGE] Multiple SfM components detected — attempting colmap model_merger"',
            '  rm -rf "$POSE_DIR/sparse_merged" && mkdir -p "$POSE_DIR/sparse_merged"',
            '  if colmap model_merger --input_path1 "$SPARSE_DIR/0" --input_path2 "$SPARSE_DIR/1" --output_path "$POSE_DIR/sparse_merged"; then',
            '    if python3 - "$SPARSE_DIR/0" "$POSE_DIR/sparse_merged" <<\'PY\'\nimport sys, pycolmap\nn0 = pycolmap.Reconstruction(sys.argv[1]).num_reg_images()\nnm = pycolmap.Reconstruction(sys.argv[2]).num_reg_images()\nprint(f"[MERGE] sparse/0={n0} imgs vs sparse_merged={nm} imgs")\nsys.exit(0 if nm > n0 else 1)\nPY\n    then',
            '      colmap bundle_adjuster --input_path "$POSE_DIR/sparse_merged" --output_path "$SPARSE_DIR/0"',
            "    else",
            '      echo ">>> [MERGE] Merge did not increase registered images; preserving original sparse/0"',
            "    fi",
            "  fi",
            "fi",
            "",
            "# Canonical Casablanca ENU Z-up Alignment Pipeline",
            'if [ -d "$SPARSE_DIR/0" ]; then',
            '  if [ ! -d "$POSE_DIR/sparse_raw/0" ]; then',
            '    mkdir -p "$POSE_DIR/sparse_raw"',
            '    cp -a "$SPARSE_DIR/0" "$POSE_DIR/sparse_raw/0"',
            "  fi",
            "",
            "  # 1. Gravity / Manhattan verticality alignment (Twin Center facade verticals -> COLMAP Y-down)",
            '  mkdir -p "$POSE_DIR/sparse_oriented"',
            '  if colmap model_orientation_aligner \\',
            '    --image_path "$IMAGES_DIR" \\',
            '    --input_path "$SPARSE_DIR/0" \\',
            '    --output_path "$POSE_DIR/sparse_oriented"; then',
            '    cp -a "$POSE_DIR/sparse_oriented/." "$SPARSE_DIR/0/"',
            "  fi",
            "",
            "  # 2. Automatic metric ENU Z-up registration from Stage 1 Mapillary/Wikimedia/KartaView ENU GPS priors",
            "  ALIGNED_TO_Z_UP=0",
            '  if [ -f "$GPS_ENU" ] && [ "$(wc -l < "$GPS_ENU")" -ge 3 ]; then',
            '    echo ">>> [GEO] Aligning sparse/0 to Casablanca ENU Z-up via colmap model_aligner (--ref_is_gps 0 --alignment_type custom)"',
            '    mkdir -p "$POSE_DIR/sparse_enu"',
            '    if colmap model_aligner \\',
            '      --input_path "$SPARSE_DIR/0" \\',
            '      --output_path "$POSE_DIR/sparse_enu" \\',
            '      --ref_images_path "$GPS_ENU" \\',
            "      --ref_is_gps 0 \\",
            "      --alignment_type custom \\",
            "      --alignment_max_error 5.0; then",
            '      cp -a "$POSE_DIR/sparse_enu/." "$SPARSE_DIR/0/"',
            "      ALIGNED_TO_Z_UP=1",
            "    fi",
            "  fi",
            "",
            "  # 3. High-precision landmark GCP Sim(3) transform (overrides GPS-only alignment when provided)",
            f'  if [ -f "{geo_transform_path}" ]; then',
            '    echo ">>> [SIM3] Applying geo_transform.json Sim(3) directly onto sparse/0 (ENU Z-up)"',
            f'    python3 "{apply_sim3_script}" --sparse-dir "$SPARSE_DIR/0" --geo-transform "{geo_transform_path}"',
            "    ALIGNED_TO_Z_UP=1",
            "  fi",
            "",
            "  # 4. Fallback: if neither GPS ENU nor GCP Sim(3) aligned sparse/0, convert Manhattan Y-down -> Z-up",
            "  #    so Stage 4/6 canonical Z-up -> RUB (Rx -90 deg) always keeps towers strictly upright.",
            '  if [ "$ALIGNED_TO_Z_UP" -eq 0 ]; then',
            '    echo ">>> [ORIENT] <3 GPS priors: rotating gravity-aligned COLMAP Y-down sparse/0 -> canonical Z-up"',
            '    YDOWN_TO_ZUP_JSON="$POSE_DIR/ydown_to_zup_fallback.json"',
            "    cat > \"$YDOWN_TO_ZUP_JSON\" <<'JSON'",
            '{"scale": 1.0, "rotation": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], "translation": [0.0, 0.0, 0.0], "rmse_m": 0.0}',
            "JSON",
            f'    python3 "{apply_sim3_script}" --sparse-dir "$SPARSE_DIR/0" --geo-transform "$YDOWN_TO_ZUP_JSON"',
            "  fi",
            "fi",
        ]
    )
    return "\n".join(lines) + "\n"


def _check_live_sfm_binaries(sfm_backend: str) -> None:
    if not shutil.which("colmap"):
        raise RuntimeError(
            "COLMAP 4.2.x binary not found on PATH. Install COLMAP 4.2+ (with global_mapper) or run --dry-run."
        )
    if sfm_backend == "glomap":
        # Accept either COLMAP 4.0+ integrated global_mapper or standalone glomap binary
        has_global = (
            subprocess.run(
                ["colmap", "global_mapper", "-h"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        )
        if not has_global and not shutil.which("glomap"):
            raise RuntimeError(
                "Neither `colmap global_mapper` (COLMAP 4.0+) nor standalone `glomap` found on PATH."
            )


def run_pose_align(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
    control_points_path: Path | None = None,
) -> dict[str, Any]:
    """Prepare/run hloc + COLMAP 4.2 global_mapper pose recovery and apply ENU Z-up Sim(3) alignment."""
    pose_dir = workdir / "03_poses"
    pose_dir.mkdir(parents=True, exist_ok=True)

    modality_map = {s.camera_group: s.modality for s in zone.youtube_sources}
    modality_json = pose_dir / "camera_modalities.json"
    modality_json.write_text(json.dumps(modality_map, indent=2, ensure_ascii=False), encoding="utf-8")

    hloc_script = pose_dir / "run_hloc_bridge.py"
    hloc_script.write_text(HLOC_BRIDGE_SCRIPT, encoding="utf-8")
    hloc_script.chmod(0o755)

    apply_sim3_script = pose_dir / "apply_sim3_sparse.py"
    apply_sim3_script.write_text(APPLY_SIM3_SCRIPT, encoding="utf-8")
    apply_sim3_script.chmod(0o755)

    sfm_script = pose_dir / "run_sfm_glomap.sh"
    sfm_script.write_text(_build_sfm_script(zone, workdir), encoding="utf-8")
    sfm_script.chmod(0o755)

    # Emit ALL curated corridor landmarks in gcp_template.json (full corridor span + vertical relief)
    gcp_template_path = pose_dir / "gcp_template.json"
    template_entries = []
    for lm in zone.landmarks:
        e, n, u = wgs84_to_enu(lm.lat, lm.lon, zone.origin_wgs84.alt, zone.origin_wgs84)
        template_entries.append(
            {
                "landmark_id": lm.id,
                "name": lm.name,
                "category": lm.category,
                "target_enu_m": [round(e, 3), round(n, 3), round(u + lm.height_m, 3)],
                "sfm_point_xyz": None,
                "hint": "Relevez les coordonnees [x, y, z] d'un angle de toiture net de ce repere dans sparse/0.",
            }
        )
    gcp_template_path.write_text(
        json.dumps(
            {
                "zone_id": zone.zone_id,
                "coordinate_frame": "enu_z_up",
                "origin_wgs84": {
                    "lat": zone.origin_wgs84.lat,
                    "lon": zone.origin_wgs84.lon,
                    "alt": zone.origin_wgs84.alt,
                },
                "control_points": template_entries,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    executed = False
    if not dry_run:
        _check_live_sfm_binaries(zone.pipeline.sfm_backend)
        subprocess.run(["bash", str(sfm_script)], check=True)
        executed = True

    sim3_summary: dict[str, Any] | None = None
    sparse_transform_report: dict[str, Any] | None = None
    if control_points_path and control_points_path.is_file():
        gcp_data = json.loads(control_points_path.read_text(encoding="utf-8"))
        src_pts = [
            tuple(float(v) for v in c["sfm_point_xyz"])
            for c in gcp_data["control_points"]
            if c.get("sfm_point_xyz")
        ]
        dst_pts = [
            tuple(float(v) for v in c["target_enu_m"])
            for c in gcp_data["control_points"]
            if c.get("sfm_point_xyz")
        ]
        if len(src_pts) >= 3:
            if len(src_pts) >= 4:
                tf, inliers = estimate_sim3_ransac(src_pts, dst_pts)  # type: ignore[arg-type]
            else:
                tf = estimate_sim3_umeyama(src_pts, dst_pts)  # type: ignore[arg-type]
                inliers = list(range(len(src_pts)))
            sim3_summary = {
                "scale": round(tf.scale, 6),
                "rotation": tf.rotation,
                "translation": [round(v, 4) for v in tf.translation],
                "matrix_4x4": tf.to_matrix_4x4(),
                "rmse_m": round(tf.rmse_m, 4),
                "inliers_used": len(inliers),
                "total_points": len(src_pts),
                "coordinate_frame": "enu_z_up",
            }
            (pose_dir / "geo_transform.json").write_text(
                json.dumps(sim3_summary, indent=2), encoding="utf-8"
            )

            # Immediately apply Sim(3) directly to sparse/0 if a COLMAP model exists on disk
            sparse_zero = pose_dir / "sparse" / "0"
            if (sparse_zero / "images.bin").is_file() or (sparse_zero / "images.txt").is_file():
                backup_zero = pose_dir / "sparse_raw" / "0"
                if not backup_zero.exists():
                    backup_zero.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(sparse_zero, backup_zero)
                sparse_transform_report = apply_sim3_to_colmap_sparse(sparse_zero, tf)

    feature_matcher = getattr(zone.pipeline, "feature_matcher", "hloc_aliked_lightglue")
    report = {
        "stage": "s03_pose_align",
        "backend": zone.pipeline.sfm_backend,
        "feature_matcher": feature_matcher,
        "pose_init_model": zone.pipeline.pose_init_model,
        "coordinate_frame": "enu_z_up",
        "dry_run": dry_run,
        "executed_sfm": executed,
        "sfm_script": str(sfm_script),
        "hloc_bridge_script": str(hloc_script),
        "apply_sim3_script": str(apply_sim3_script),
        "camera_modalities": str(modality_json),
        "gcp_template": str(gcp_template_path),
        "gcp_landmarks_count": len(template_entries),
        "geo_transform": sim3_summary,
        "sparse_transform_applied": sparse_transform_report,
    }
    (pose_dir / "pose_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
