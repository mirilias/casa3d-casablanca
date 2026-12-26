#!/usr/bin/env python3
"""Casa3D V3 — 100m Solid Photo-Textured Digital Twin Pilot (Step 1: Multi-Direction Ingest, Semantic/SAM2 Masks & SfM).

Unlocks ALL 5 overlapping multi-direction 4K Casablanca views on the Twin Center <-> Bd Al Massira Al Khadra 110m block:
  1. cam_aller_massira   : SeedVR2-restored 4K walk NE toward Twin Center (west sidewalk)
  2. cam_retour_massira  : AV1 libdav1d 4K 50fps walk SW from Twin Center (exact RETURN route!)
  3. cam_shops_twin      : AV1 libdav1d 4K walk along Chanel / Twin Podium / Crosswalk / Aldo / Massira
  4. cam_center_road     : AV1 libdav1d 4K central boulevard view (both facades + full road into Twin Center)
  5. cam_zerktouni_cross : AV1 libdav1d walk across Twin Center x Zerktouni carrefour
  6. cam_stills_twin     : Daytime Wikimedia HD stills of Twin Center towers & carrefour

Every sub-stage is idempotent and resumable across Spot VM restarts.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path("/opt/casa3d-work/casa3d-casablanca")
V1_RUN = REPO_ROOT / "runs/twin_center_massira"
PILOT_RUN = REPO_ROOT / "runs/pilot_100m_twin"
RAW_DIR = V1_RUN / "01_ingest/raw_videos"

# ADE20K class IDs (SegFormer)
ADE20K_BUILDING = 1
ADE20K_SKY = 2
ADE20K_TREE = 4
ADE20K_ROAD = 6
ADE20K_SIDEWALK = 11
ADE20K_PERSON = 12
ADE20K_PLANT = 17
ADE20K_CAR = 20
ADE20K_BUS = 80
ADE20K_TRUCK = 83
ADE20K_VAN = 102
ADE20K_MOTO = 116
ADE20K_BIKE = 127
ADE20K_DYNAMIC_SET = {ADE20K_PERSON, ADE20K_CAR, ADE20K_BUS, ADE20K_TRUCK, ADE20K_VAN, ADE20K_MOTO, ADE20K_BIKE}


def run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True) -> int:
    print(f">>> CMD: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res.returncode


def extract_frames_step() -> None:
    """Step 1A: Extract sharp 4K frames from all 5 directions + HD stills."""
    img_root = PILOT_RUN / "images"
    done_flag = PILOT_RUN / ".step1a_extracted.ok"
    if done_flag.exists():
        print("[Step 1A] Already extracted; skipping.", flush=True)
        return

    folders = [
        "cam_aller_massira",
        "cam_retour_massira",
        "cam_shops_twin",
        "cam_center_road",
        "cam_zerktouni_cross",
        "cam_stills_twin",
    ]
    for f in folders:
        (img_root / f).mkdir(parents=True, exist_ok=True)

    # 1. Link already SeedVR2-restored 4K frames for cam_aller_massira (Twin Center approach 00900..01744)
    src_aller = V1_RUN / "03b_restored_images/images/cam_walk_twin_massira_oct26"
    dst_aller = img_root / "cam_aller_massira"
    if not any(dst_aller.glob("*.jpg")):
        kept = 0
        for p in sorted(src_aller.glob("*.jpg")):
            num = int(p.stem.rsplit("_", 1)[-1])
            if 900 <= num <= 1744:
                os.link(p, dst_aller / p.name)
                kept += 1
        print(f"[Step 1A] cam_aller_massira: linked {kept} SeedVR2 4K frames", flush=True)

    # 2. Copy 5 daytime Twin Center Wikimedia HD stills (#3, #4, #5, #6, #9)
    wm_src = sorted((V1_RUN / "01_ingest/images/cam_stills_wikimedia").glob("*"))
    wm_dst = img_root / "cam_stills_twin"
    if not any(wm_dst.iterdir()):
        for idx in [3, 4, 5, 6, 9]:
            if idx < len(wm_src):
                shutil.copy2(wm_src[idx], wm_dst / wm_src[idx].name)
        print(f"[Step 1A] cam_stills_twin: copied {len(list(wm_dst.iterdir()))} daytime HD stills", flush=True)

    # 3. Decode the 4 AV1 videos via libdav1d in parallel
    decode_jobs: list[tuple[str, list[str]]] = []
    specs = [
        # (folder, video_file, start_s, dur_s, fps, prefix)
        ("cam_retour_massira", "yt_city_to_maarif_jul2026.mp4", 1, 118, 2.0, "retour"),
        ("cam_shops_twin", "yt_maarif_shopping_nov2026.mp4", 195, 187, 1.5, "shops"),
        ("cam_center_road", "yt_maarif_vol11_oct2026.mp4", 35, 80, 2.0, "road"),
        ("cam_zerktouni_cross", "yt_zerktouni_walk_2026.mp4", 1, 44, 1.5, "zerk"),
    ]
    procs = []
    for folder, vfile, ss, dur, fps, prefix in specs:
        out_dir = img_root / folder
        if len(list(out_dir.glob("*.jpg"))) >= 30:
            print(f"[Step 1A] {folder}: already decoded ({len(list(out_dir.glob('*.jpg')))} frames)", flush=True)
            continue
        vpath = RAW_DIR / vfile
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", str(max(1, ss)),
            "-threads", "4",
            "-c:v", "libdav1d",
            "-i", str(vpath),
            "-t", str(dur),
            "-vf", f"fps={fps}",
            "-q:v", "2",
            str(out_dir / f"{prefix}_%05d.jpg"),
        ]
        print(f"[Step 1A] Decoding {folder} from {vfile} ({ss}s+{dur}s @ {fps}fps)...", flush=True)
        procs.append((folder, subprocess.Popen(cmd)))

    for folder, proc in procs:
        rc = proc.wait()
        cnt = len(list((img_root / folder).glob("*.jpg")))
        print(f"[Step 1A] {folder}: finished rc={rc}, {cnt} frames", flush=True)
        if rc != 0 or cnt < 10:
            raise RuntimeError(f"libdav1d decode failed for {folder} (rc={rc}, cnt={cnt})")

    # 4. Drop bottom subtitle strip on cam_zerktouni_cross (mask handled in Step 1B) & verify all readable
    total = 0
    for f in folders:
        cnt = len(list((img_root / f).glob("*")))
        total += cnt
        print(f"  -> {f:22s}: {cnt:4d} frames", flush=True)
    print(f"[Step 1A] Total pilot frames: {total}", flush=True)
    done_flag.write_text(f"total={total}\n")


def generate_masks_and_semantics_step() -> None:
    """Step 1B: SegFormer ADE20K full semantic classes + Grounded-SAM2 dynamic masks.

    Writes:
      - masks/sfm_masks/<folder>/<name>.png     : 255=static keep, 0=dynamic+sky+subtitle (for COLMAP)
      - masks/dynamic_masks/<folder>/<name>.png : 255=static keep, 0=dynamic+subtitle (for texture baking)
      - masks/sky_masks/<folder>/<name>.png     : 255=sky, 0=non-sky
      - masks/sem_classes/<folder>/<name>.png   : uint8 ADE20K class ID (1=bldg, 2=sky, 4=tree, 6=road, 11=sidewalk...)
    """
    done_flag = PILOT_RUN / ".step1b_masks.ok"
    if done_flag.exists():
        print("[Step 1B] Masks & semantics already computed; skipping.", flush=True)
        return

    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from transformers import (
        AutoImageProcessor,
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        SegformerForSemanticSegmentation,
    )

    img_root = PILOT_RUN / "images"
    sfm_root = PILOT_RUN / "masks/sfm_masks"
    dyn_root = PILOT_RUN / "masks/dynamic_masks"
    sky_root = PILOT_RUN / "masks/sky_masks"
    sem_root = PILOT_RUN / "masks/sem_classes"
    for r in (sfm_root, dyn_root, sky_root, sem_root):
        r.mkdir(parents=True, exist_ok=True)

    # First reuse existing V1 masks for cam_aller_massira (we still compute sem_classes for all frames — fast!)
    v1_sfm = V1_RUN / "02_masks/sfm_masks/cam_walk_twin_massira_oct26"
    v1_dyn = V1_RUN / "02_masks/dynamic_masks/cam_walk_twin_massira_oct26"
    v1_sky = V1_RUN / "02_masks/sky_masks/cam_walk_twin_massira_oct26"
    for p in sorted((img_root / "cam_aller_massira").glob("*.jpg")):
        for src_base, dst_base in [(v1_sfm, sfm_root), (v1_dyn, dyn_root), (v1_sky, sky_root)]:
            src_m = src_base / f"{p.name}.png"
            dst_m = dst_base / "cam_aller_massira" / f"{p.name}.png"
            dst_m.parent.mkdir(parents=True, exist_ok=True)
            if src_m.is_file() and not dst_m.exists():
                os.link(src_m, dst_m)

    all_imgs = sorted(
        p for p in img_root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    need_sem = [p for p in all_imgs if not (sem_root / p.relative_to(img_root).parent / f"{p.name}.png").is_file()]
    need_sam = [p for p in all_imgs if not (dyn_root / p.relative_to(img_root).parent / f"{p.name}.png").is_file()]
    print(f"[Step 1B] {len(all_imgs)} total frames | need SegFormer={len(need_sem)} | need Grounded-SAM2={len(need_sam)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Part 1: Fast SegFormer ADE20K on all frames needing semantic class maps (at 1024px -> ~12s on H100!)
    if need_sem:
        seg_id = "nvidia/segformer-b2-finetuned-ade-512-512"
        seg_proc = AutoImageProcessor.from_pretrained(seg_id)
        seg_mod = SegformerForSemanticSegmentation.from_pretrained(seg_id).to(device).eval()
        with torch.inference_mode(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            for i, img_path in enumerate(need_sem, 1):
                rel = img_path.relative_to(img_root)
                out_sem = sem_root / rel.parent / f"{rel.name}.png"
                out_sky = sky_root / rel.parent / f"{rel.name}.png"
                out_sem.parent.mkdir(parents=True, exist_ok=True)
                out_sky.parent.mkdir(parents=True, exist_ok=True)

                pil = Image.open(img_path).convert("RGB")
                w, h = pil.size
                # Run SegFormer cleanly, store semantic map at 1/2 res (or max 1024px) for tiny fast I/O, sky at full res
                inputs = seg_proc(images=pil, return_tensors="pt").to(device)
                logits = seg_mod(**inputs).logits
                sw = min(w, 1280)
                sh = max(16, int(round(h * sw / w)))
                cls_small = F.interpolate(logits.float(), size=(sh, sw), mode="bilinear", align_corners=False).argmax(dim=1)[0].byte().cpu().numpy()
                cv2.imwrite(str(out_sem), cls_small)
                if not out_sky.is_file():
                    sky_full = cv2.resize(((cls_small == ADE20K_SKY).astype(np.uint8) * 255), (w, h), interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(str(out_sky), sky_full)
                if i % 200 == 0 or i == len(need_sem):
                    print(f"[Step 1B-SegFormer] {i}/{len(need_sem)}", flush=True)
        del seg_mod, seg_proc
        torch.cuda.empty_cache()

    # Part 2: Grounded-SAM2 on new frames needing high-precision car/person masks
    if need_sam:
        import inspect
        gd_id = "IDEA-Research/grounding-dino-base"
        gd_proc = AutoProcessor.from_pretrained(gd_id)
        gd_mod = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id).to(device).eval()
        sam_pred = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large", device=device)

        text_prompt = "car . bus . truck . van . motorcycle . scooter . bicycle . person . pedestrian . car hood . dashboard ."
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        params = inspect.signature(gd_proc.post_process_grounded_object_detection).parameters

        with torch.inference_mode():
            for i, img_path in enumerate(need_sam, 1):
                rel = img_path.relative_to(img_root)
                folder = rel.parent.name
                out_sfm = sfm_root / rel.parent / f"{rel.name}.png"
                out_dyn = dyn_root / rel.parent / f"{rel.name}.png"
                out_sky = sky_root / rel.parent / f"{rel.name}.png"
                out_sem = sem_root / rel.parent / f"{rel.name}.png"
                out_sfm.parent.mkdir(parents=True, exist_ok=True)
                out_dyn.parent.mkdir(parents=True, exist_ok=True)

                pil = Image.open(img_path).convert("RGB")
                w, h = pil.size
                # Run GDINO + SAM2 at 1280px max edge for speed + full precision, upscale mask to native
                scale = min(1.0, 1280.0 / max(w, h))
                sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
                pil_s = pil.resize((sw, sh), Image.BILINEAR) if scale < 1.0 else pil
                rgb_s = np.array(pil_s)

                inputs = gd_proc(images=pil_s, text=text_prompt, return_tensors="pt").to(device)
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                    outputs = gd_mod(**inputs)

                kw = {"outputs": outputs, "input_ids": inputs.input_ids, "text_threshold": 0.25, "target_sizes": [(sh, sw)]}
                kw["threshold" if "threshold" in params else "box_threshold"] = 0.26
                det = gd_proc.post_process_grounded_object_detection(**kw)[0]
                boxes = det["boxes"].detach().cpu().numpy() if len(det["boxes"]) else np.zeros((0, 4), dtype=np.float32)

                # Filter giant full-frame boxes
                if len(boxes):
                    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    boxes = boxes[areas < 0.65 * sw * sh]

                dyn_s = np.zeros((sh, sw), dtype=np.uint8)
                if len(boxes):
                    sam_pred.set_image(rgb_s)
                    for b0 in range(0, len(boxes), 16):
                        chunk = boxes[b0 : b0 + 16]
                        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                            masks, _, _ = sam_pred.predict(box=chunk, multimask_output=False)
                        if masks.ndim == 4:
                            masks = masks[:, 0]
                        elif masks.ndim == 2:
                            masks = masks[None]
                        dyn_s |= (masks.any(axis=0).astype(np.uint8) * 255)

                # Union with SegFormer dynamic classes (catches missed distant cars/pedestrians!)
                if out_sem.is_file():
                    sem_m = cv2.imread(str(out_sem), cv2.IMREAD_GRAYSCALE)
                    if sem_m is not None:
                        sem_s = cv2.resize(sem_m, (sw, sh), interpolation=cv2.INTER_NEAREST)
                        for cid in ADE20K_DYNAMIC_SET:
                            dyn_s |= ((sem_s == cid).astype(np.uint8) * 255)

                dyn_s = cv2.dilate(dyn_s, kernel, iterations=1)
                # Mask yellow subtitle strip at bottom of cam_zerktouni_cross
                if folder == "cam_zerktouni_cross":
                    dyn_s[int(sh * 0.87):, :] = 255

                dyn_full = cv2.resize(dyn_s, (w, h), interpolation=cv2.INTER_NEAREST)
                keep_dyn = 255 - dyn_full
                cv2.imwrite(str(out_dyn), keep_dyn)

                sky_full = cv2.imread(str(out_sky), cv2.IMREAD_GRAYSCALE)
                if sky_full is None:
                    sky_full = np.zeros((h, w), dtype=np.uint8)
                keep_sfm = np.where((keep_dyn > 127) & (sky_full < 127), 255, 0).astype(np.uint8)
                cv2.imwrite(str(out_sfm), keep_sfm)

                if i % 100 == 0 or i == len(need_sam):
                    print(f"[Step 1B-SAM2] {i}/{len(need_sam)}", flush=True)
        del gd_mod, gd_proc, sam_pred
        torch.cuda.empty_cache()

    done_flag.write_text("ok\n")
    print("[Step 1B] Masks & semantics complete.", flush=True)


def run_multidir_sfm_step() -> None:
    """Step 1C: Register ALL 5 directions + stills into ONE unified metric COLMAP sparse model."""
    done_flag = PILOT_RUN / ".step1c_sfm.ok"
    pose_dir = PILOT_RUN / "poses"
    if done_flag.exists() and (pose_dir / "sparse_metric/0/images.bin").is_file():
        print("[Step 1C] Multi-direction metric SfM already complete; skipping.", flush=True)
        return

    pose_dir.mkdir(parents=True, exist_ok=True)
    hloc_work = pose_dir / "hloc_work"
    hloc_work.mkdir(parents=True, exist_ok=True)
    db_path = pose_dir / "colmap.db"
    sparse_dir = pose_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    modality_json = pose_dir / "camera_modalities.json"
    modality_map = {
        "cam_aller_massira": "walking",
        "cam_retour_massira": "walking",
        "cam_shops_twin": "walking",
        "cam_center_road": "walking",  # wide clean GoPro/Osmo, SIMPLE_RADIAL handles better for MVS
        "cam_zerktouni_cross": "walking",
        "cam_stills_twin": "stills",
    }
    modality_json.write_text(json.dumps(modality_map, indent=2))

    # 1. hloc ALIKED + LightGlue + MegaLoc top-K=20 (fast ~2min LightGlue + 300 cross-direction bridge pairs!)
    db_ready = pose_dir / ".step1c_db_ready.ok"
    if not (db_ready.is_file() and db_path.is_file()):
        if db_path.is_file():
            db_path.unlink()
        run_cmd([
            "python3", str(V1_RUN / "03_poses/run_hloc_bridge.py"),
            "--images-dir", str(PILOT_RUN / "images"),
            "--masks-dir", str(PILOT_RUN / "masks/sfm_masks"),
            "--work-dir", str(hloc_work),
            "--db-path", str(db_path),
            "--modality-json", str(modality_json),
            "--top-k", "20",
            "--max-bridge-pairs", "300",
        ])
        run_cmd(["colmap", "geometric_verifier", "--database_path", str(db_path)])
        # Single-view focal calibration + view-graph calibration
        run_cmd(["colmap", "single_view_calibrator", "--database_path", str(db_path), "--image_path", str(PILOT_RUN / "images")], check=False)
        shutil.copy2(db_path, pose_dir / "colmap_pre_vgc.db")
        rc = run_cmd(["colmap", "view_graph_calibrator", "--database_path", str(db_path)], check=False)
        if rc != 0:
            shutil.copy2(pose_dir / "colmap_pre_vgc.db", db_path)
        db_ready.write_text("ok\n")

    # 2. COLMAP 4.2 global_mapper
    if not (sparse_dir / "0/images.bin").is_file():
        run_cmd([
            "colmap", "global_mapper",
            "--database_path", str(db_path),
            "--image_path", str(PILOT_RUN / "images"),
            "--output_path", str(sparse_dir),
        ])

    # Inspect all components & pick largest (and try merging sub-models if multiple!)
    import pycolmap
    comps = []
    for sub in sorted(sparse_dir.iterdir()):
        if (sub / "images.bin").is_file():
            rec = pycolmap.Reconstruction(str(sub))
            fc = Counter(im.name.split("/")[0] for im in rec.images.values())
            print(f"[Step 1C] Component {sub.name}: {len(rec.images)} imgs, {len(rec.points3D)} pts | {dict(fc)}", flush=True)
            comps.append((len(rec.images), sub))
    comps.sort(reverse=True)
    if not comps:
        raise RuntimeError("COLMAP global_mapper produced no sparse reconstruction!")

    best_src = comps[0][1]
    # Try merging secondary components if they overlap
    if len(comps) > 1:
        merged_dir = pose_dir / "sparse_merged"
        merged_dir.mkdir(parents=True, exist_ok=True)
        cur = best_src
        for _, sec in comps[1:]:
            tmp_out = pose_dir / f"sparse_merge_{sec.name}"
            tmp_out.mkdir(parents=True, exist_ok=True)
            rc = run_cmd([
                "colmap", "model_merger",
                "--input_path1", str(cur),
                "--input_path2", str(sec),
                "--output_path", str(tmp_out),
            ], check=False)
            if rc == 0 and (tmp_out / "images.bin").is_file():
                rec_m = pycolmap.Reconstruction(str(tmp_out))
                if len(rec_m.images) > len(pycolmap.Reconstruction(str(cur)).images):
                    print(f"[Step 1C] Merged {sec.name} -> {len(rec_m.images)} imgs!", flush=True)
                    cur = tmp_out
        if cur != best_src:
            ba_dir = pose_dir / "sparse_ba"
            ba_dir.mkdir(parents=True, exist_ok=True)
            run_cmd(["colmap", "bundle_adjuster", "--input_path", str(cur), "--output_path", str(ba_dir)])
            best_src = ba_dir

    # 3. Gravity / Manhattan verticality alignment (makes Y-down vertical in COLMAP)
    oriented_dir = pose_dir / "sparse_oriented"
    oriented_dir.mkdir(parents=True, exist_ok=True)
    rc = run_cmd([
        "colmap", "model_orientation_aligner",
        "--image_path", str(PILOT_RUN / "images"),
        "--input_path", str(best_src),
        "--output_path", str(oriented_dir),
    ], check=False)
    aligned_src = oriented_dir if (rc == 0 and (oriented_dir / "images.bin").is_file()) else best_src

    # 4. Calibrate exact metric scale & align to canonical RUB Y-up METERS (Y=+Up, ground at Y=0, road along Z)
    metric_dir = pose_dir / "sparse_metric/0"
    metric_dir.mkdir(parents=True, exist_ok=True)
    rec = pycolmap.Reconstruction(str(aligned_src))

    # Drop extreme outlier still cameras (e.g. > 50x median cam distance from centroid)
    vid_cams = [im for im in rec.images.values() if not im.name.startswith("cam_stills_")]
    vid_pos = np.array([im.projection_center() for im in vid_cams])
    med_pos = np.median(vid_pos, axis=0)
    med_rad = float(np.median(np.linalg.norm(vid_pos - med_pos, axis=1))) + 1e-6
    dropped_outliers = 0
    for im_id in list(rec.images.keys()):
        im = rec.images[im_id]
        if np.linalg.norm(im.projection_center() - med_pos) > 8.0 * med_rad:
            rec.deregister_image(im_id)
            dropped_outliers += 1
    if dropped_outliers:
        print(f"[Step 1C] Dropped {dropped_outliers} extreme outlier camera poses", flush=True)

    # Estimate true gravity UP vector from camera up-axes (camera -Y axis in world space!)
    cam_ups = []
    cam_pos = []
    for im in rec.images.values():
        if im.name.startswith("cam_stills_"):
            continue
        R_wc = im.cam_from_world().rotation.matrix().T
        # In COLMAP camera coords: +X right, +Y down, +Z forward => world UP is R_wc @ [0, -1, 0]
        cam_ups.append(R_wc @ np.array([0.0, -1.0, 0.0]))
        cam_pos.append(im.projection_center())
    cam_ups = np.array(cam_ups)
    cam_pos = np.array(cam_pos)
    up_vec = np.median(cam_ups, axis=0)
    up_vec /= np.linalg.norm(up_vec)

    # Estimate boulevard primary forward direction from PCA of camera positions projected onto horizontal plane
    cam_c = cam_pos - cam_pos.mean(axis=0)
    cam_horiz = cam_c - np.outer(cam_c @ up_vec, up_vec)
    _, _, vt = np.linalg.svd(cam_horiz, full_matrices=False)
    boulevard_axis = vt[0]
    boulevard_axis -= np.dot(boulevard_axis, up_vec) * up_vec
    boulevard_axis /= np.linalg.norm(boulevard_axis)

    # Orient boulevard_axis so -Z points toward Twin Center (higher density end of cam_aller_massira)
    aller_pos = [im.projection_center() for im in sorted(rec.images.values(), key=lambda x: x.name) if im.name.startswith("cam_aller_massira/")]
    if len(aller_pos) >= 10:
        aller_dir = np.array(aller_pos[-1]) - np.array(aller_pos[0])
        if np.dot(aller_dir, boulevard_axis) > 0:
            # Make -Z = direction toward Twin Center (matches Three.js RUB convention!)
            z_axis = -boulevard_axis
        else:
            z_axis = boulevard_axis
    else:
        z_axis = boulevard_axis

    y_axis = up_vec
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    # Right-handed rotation R_align maps raw COLMAP world -> RUB Y-up (X right/east, Y up, Z south)
    R_align = np.stack([x_axis, y_axis, z_axis], axis=0)  # 3x3

    # Rotate points & cameras temporarily to estimate exact metric scale from camera eye-height above ground!
    pts_raw = np.array([p.xyz for p in rec.points3D.values()])
    pts_rot = (R_align @ pts_raw.T).T
    cams_rot = (R_align @ cam_pos.T).T

    # Ground height near cameras: for each camera, take 5th-percentile Y of 3D points within horizontal radius
    # First get rough trajectory length in raw units
    traj_span = float(np.percentile(cams_rot[:, 2], 95) - np.percentile(cams_rot[:, 2], 5))
    # Estimate ground Y directly below camera strip (within 15% of traj_span horizontally)
    r_local = max(0.05 * traj_span, 1e-3)
    cam_heights_raw = []
    for cp in cams_rot[::max(1, len(cams_rot) // 80)]:
        d2 = (pts_rot[:, 0] - cp[0]) ** 2 + (pts_rot[:, 2] - cp[2]) ** 2
        near = pts_rot[d2 < r_local ** 2]
        if len(near) >= 20:
            g_y = float(np.percentile(near[:, 1], 8))
            h_est = cp[1] - g_y
            if h_est > 0:
                cam_heights_raw.append(h_est)

    # Cross-check scale: walking camera eye height = 1.62m (handheld gimbal/phone)
    # Also Twin Center approach span of frames 900..1744 (~320s walk @ ~1.1m/s or ~140-260m)
    if cam_heights_raw:
        med_eye_raw = float(np.median(cam_heights_raw))
        scale_eye = 1.62 / med_eye_raw
    else:
        scale_eye = 160.0 / max(traj_span, 1e-3)

    # Sanity bound scale so boulevard span is realistic (80m..320m)
    est_span_m = traj_span * scale_eye
    print(f"[Step 1C] Raw traj_span={traj_span:.3f}, med_eye_raw={np.median(cam_heights_raw) if cam_heights_raw else -1:.4f} -> scale={scale_eye:.3f} (span={est_span_m:.1f}m)", flush=True)
    if est_span_m < 60.0 or est_span_m > 380.0:
        # Clamp gracefully toward known Massira->Twin Center segment (~180m)
        scale_eye = 180.0 / max(traj_span, 1e-3)
        print(f"[Step 1C] Clamped metric scale to {scale_eye:.3f} (span=180.0m)", flush=True)

    # Center X & Z at median of cameras, set ground plane to Y = 0.0
    cams_m = cams_rot * scale_eye
    pts_m = pts_rot * scale_eye
    cx = float(np.median(cams_m[:, 0]))
    cz = float(np.median(cams_m[:, 2]))
    # Ground Y = median camera Y - 1.62m
    gy = float(np.median(cams_m[:, 1])) - 1.62
    origin_shift = np.array([cx, gy, cz], dtype=np.float64)

    # Apply exact Sim3 transform (R_align, scale_eye, -origin_shift) to pycolmap Reconstruction
    # x_new = s * R_align @ x_old - origin_shift
    sim3 = pycolmap.Sim3d(scale_eye, pycolmap.Rotation3d(R_align), -origin_shift)
    rec.transform(sim3)
    rec.write(str(metric_dir))

    # Print final summary
    fc_final = Counter(im.name.split("/")[0] for im in rec.images.values())
    final_cams = np.array([im.projection_center() for im in rec.images.values()])
    final_pts = np.array([p.xyz for p in rec.points3D.values()])
    report = {
        "total_registered_images": len(rec.images),
        "total_points3D": len(rec.points3D),
        "folders": dict(fc_final),
        "scale_applied": float(scale_eye),
        "cam_bbox_min_m": np.round(final_cams.min(0), 2).tolist(),
        "cam_bbox_max_m": np.round(final_cams.max(0), 2).tolist(),
        "pts_p5_m": np.round(np.percentile(final_pts, 5, axis=0), 2).tolist(),
        "pts_p95_m": np.round(np.percentile(final_pts, 95, axis=0), 2).tolist(),
        "mean_reproj_error_px": float(rec.compute_mean_reprojection_error()),
    }
    (pose_dir / "pilot_sfm_report.json").write_text(json.dumps(report, indent=2))
    print("[Step 1C] FINAL METRIC RUB SFM REPORT:", json.dumps(report, indent=2), flush=True)
    done_flag.write_text("ok\n")


if __name__ == "__main__":
    extract_frames_step()
    generate_masks_and_semantics_step()
    run_multidir_sfm_step()
