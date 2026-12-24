"""Stage 2: Zero-shot AI dynamic object masking (Grounded-SAM 2 + SegFormer 0px sky) for clean urban 3DGS."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from casa3d.config import ZoneConfig

MASK_WORKER_TEMPLATE = '''#!/usr/bin/env python3
"""GPU Worker: Grounded-SAM 2 dynamic masking + SegFormer 0px sky separation for Casa3D.

Produces three distinct mask trees using exact COLMAP naming (<rel.parent>/<rel.name>.png):
  1. sfm_masks/     : 255 = static keep, 0 = dynamic actors + hood + watermarks + 0px sky (for COLMAP)
  2. dynamic_masks/ : 255 = supervise, 0 = dynamic actors + cast shadows + hood + watermarks (NO sky)
                      Also writes <stem>_mask.png hardlinks for nv-tlabs/3dgrut compatibility.
  3. sky_masks/     : 255 = sky pixel (SegFormer ADE20K class 2, 0px dilation), 0 = non-sky
"""
import argparse
import contextlib
import inspect
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ADE20K_SKY_CLASS_ID = 2
VALID_EXTS = {".jpg", ".jpeg", ".png"}


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _post_process_gdino(processor, outputs, input_ids, box_thresh: float, text_thresh: float, target_sizes):
    """Version-safe call supporting transformers <4.55 (box_threshold) and >=4.55 (threshold)."""
    params = inspect.signature(processor.post_process_grounded_object_detection).parameters
    kwargs = {
        "outputs": outputs,
        "input_ids": input_ids,
        "text_threshold": text_thresh,
        "target_sizes": target_sizes,
    }
    if "threshold" in params:
        kwargs["threshold"] = box_thresh
    else:
        kwargs["box_threshold"] = box_thresh
    return processor.post_process_grounded_object_detection(**kwargs)[0]


def _predict_sky_mask_0px(pil_img: Image.Image, seg_processor, seg_model, device: str) -> np.ndarray:
    """Predict crisp 0px-dilated sky mask (255 = sky, 0 = non-sky) via SegFormer ADE20K."""
    w, h = pil_img.size
    if seg_processor is None or seg_model is None:
        return np.zeros((h, w), dtype=np.uint8)
    seg_inputs = seg_processor(images=pil_img, return_tensors="pt").to(device)
    logits = seg_model(**seg_inputs).logits  # [1, num_classes, h', w']
    upsampled = F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
    pred_cls = upsampled.argmax(dim=1)[0].cpu().numpy()
    return ((pred_cls == ADE20K_SKY_CLASS_ID).astype(np.uint8)) * 255


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--sfm-masks-dir", required=True)
    parser.add_argument("--dynamic-masks-dir", required=True)
    parser.add_argument("--sky-masks-dir", required=True)
    parser.add_argument("--prompts-json", required=True)
    parser.add_argument("--dilation", type=int, default=14)
    parser.add_argument("--max-box-area-ratio", type=float, default=0.70)
    parser.add_argument("--box-chunk-size", type=int, default=16)
    parser.add_argument("--segformer-model", default="nvidia/segformer-b2-finetuned-ade-512-512")
    parser.add_argument("--driving-groups", nargs="*", default=[])
    args = parser.parse_args()

    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from transformers import (
        AutoImageProcessor,
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        SegformerForSemanticSegmentation,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompts = [
        p.strip()
        for p in json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
        if p.strip() and p.strip().lower() not in {"sky", "windshield"}
    ]
    text_prompt = " . ".join(prompts) + " ."

    gd_id = "IDEA-Research/grounding-dino-base"
    gd_processor = AutoProcessor.from_pretrained(gd_id)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id).to(device).eval()
    sam_predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large", device=device)

    seg_processor = None
    seg_model = None
    try:
        seg_processor = AutoImageProcessor.from_pretrained(args.segformer_model)
        seg_model = SegformerForSemanticSegmentation.from_pretrained(args.segformer_model).to(device).eval()
    except Exception as exc:
        print(f"[WARN] SegFormer sky model ({args.segformer_model}) unavailable ({exc}); sky_masks will be zeros.")

    images_root = Path(args.images_dir)
    sfm_root = Path(args.sfm_masks_dir)
    dyn_root = Path(args.dynamic_masks_dir)
    sky_root = Path(args.sky_masks_dir)
    driving_set = set(args.driving_groups)

    r = max(1, int(args.dilation))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))
    # Subtle downward-biased kernel to capture harsh sunlit cast shadows below pedestrians/cars
    shadow_pad = max(2, r // 2)
    shadow_kernel = np.zeros((shadow_pad * 2 + 1, 3), dtype=np.uint8)
    shadow_kernel[shadow_pad:, :] = 1

    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device == "cuda"
        else contextlib.nullcontext()
    )

    image_paths = sorted(
        p for p in images_root.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS
    )

    with torch.inference_mode(), amp_ctx:
        for img_path in image_paths:
            rel = img_path.relative_to(images_root)
            colmap_mask_name = f"{rel.name}.png"
            out_sfm = sfm_root / rel.parent / colmap_mask_name
            out_dyn = dyn_root / rel.parent / colmap_mask_name
            out_grut = dyn_root / rel.parent / f"{rel.stem}_mask.png"
            out_sky = sky_root / rel.parent / colmap_mask_name

            out_sfm.parent.mkdir(parents=True, exist_ok=True)
            out_dyn.parent.mkdir(parents=True, exist_ok=True)
            out_sky.parent.mkdir(parents=True, exist_ok=True)

            if out_sfm.exists() and out_dyn.exists() and out_sky.exists():
                if not out_grut.exists():
                    _link_or_copy(out_dyn, out_grut)
                continue

            pil_img = Image.open(img_path).convert("RGB")
            w, h = pil_img.size
            img_area = float(max(1, w * h))

            # 1. Zero-shot GroundingDINO detection (dynamic objects only, no sky/windshield)
            inputs = gd_processor(images=pil_img, text=text_prompt, return_tensors="pt").to(device)
            outputs = gd_model(**inputs)
            results = _post_process_gdino(
                gd_processor,
                outputs,
                inputs.input_ids,
                box_thresh=0.28,
                text_thresh=0.24,
                target_sizes=[(h, w)],
            )

            # Filter out full-frame false positives (>70% image area)
            raw_boxes = results["boxes"].detach().float().cpu().numpy()
            kept_boxes = []
            for box in raw_boxes:
                bw = max(0.0, float(box[2] - box[0]))
                bh = max(0.0, float(box[3] - box[1]))
                if (bw * bh) / img_area <= args.max_box_area_ratio and bw >= 4.0 and bh >= 4.0:
                    kept_boxes.append(box)

            # 255 = static scene to keep, 0 = dynamic region to ignore
            dynamic_keep = np.full((h, w), 255, dtype=np.uint8)
            if kept_boxes:
                boxes_np = np.asarray(kept_boxes, dtype=np.float32)
                sam_predictor.set_image(np.array(pil_img))
                union_bool = np.zeros((h, w), dtype=bool)
                for start in range(0, len(boxes_np), max(1, args.box_chunk_size)):
                    chunk = boxes_np[start : start + args.box_chunk_size]
                    masks, _, _ = sam_predictor.predict(box=chunk, multimask_output=False)
                    if masks.ndim == 4:
                        masks = masks[:, 0]
                    elif masks.ndim == 2:
                        masks = masks[None, ...]
                    union_bool |= np.any(masks > 0.5, axis=0)
                union = union_bool.astype(np.uint8) * 255
                union = cv2.dilate(union, kernel, iterations=1)
                union = cv2.dilate(union, shadow_kernel, iterations=1)
                dynamic_keep[union > 0] = 0

            # Corner YouTube watermark/logo safety masks on video frames (skip DSLR/Mapillary stills)
            if "stills" not in img_path.parent.name:
                dynamic_keep[int(h * 0.88) :, int(w * 0.86) :] = 0
                dynamic_keep[: int(h * 0.09), int(w * 0.88) :] = 0

            # Extra safety mask for dashcam hood / dashboard on driving videos
            if img_path.parent.name in driving_set:
                dynamic_keep[int(h * 0.80) :, :] = 0

            # 2. Crisp 0px-dilated SegFormer sky mask (255 = sky, 0 = non-sky)
            sky_mask = _predict_sky_mask_0px(pil_img, seg_processor, seg_model, device)

            # 3. SfM mask excludes BOTH dynamic actors AND sky (0px eroded)
            sfm_keep = dynamic_keep.copy()
            sfm_keep[sky_mask > 127] = 0

            cv2.imwrite(str(out_sfm), sfm_keep)
            cv2.imwrite(str(out_dyn), dynamic_keep)
            _link_or_copy(out_dyn, out_grut)
            cv2.imwrite(str(out_sky), sky_mask)


if __name__ == "__main__":
    main()
'''


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _sync_legacy_masks_symlink(mask_dir: Path, sfm_masks_dir: Path) -> Path:
    """Point 02_masks/masks -> 02_masks/sfm_masks for backwards compatibility."""
    legacy = mask_dir / "masks"
    if legacy.is_symlink():
        if legacy.resolve() == sfm_masks_dir.resolve():
            return legacy
        legacy.unlink()
    elif legacy.is_dir():
        shutil.rmtree(legacy)
    elif legacy.exists():
        legacy.unlink()
    try:
        legacy.symlink_to(sfm_masks_dir.name)
    except OSError:
        shutil.copytree(sfm_masks_dir, legacy, dirs_exist_ok=True)
    return legacy


def generate_baseline_masks(
    images_dir: Path,
    sfm_masks_dir: Path,
    driving_groups: set[str],
    *,
    dynamic_masks_dir: Path | None = None,
    sky_masks_dir: Path | None = None,
) -> int:
    """CPU fallback mask builder: emits COLMAP-named (<name>.<ext>.png) + 3DGRUT (<stem>_mask.png) masks."""
    count = 0
    for img_path in sorted(images_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        rel = img_path.relative_to(images_dir)
        colmap_name = f"{rel.name}.png"
        out_sfm = sfm_masks_dir / rel.parent / colmap_name
        out_sfm.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(img_path) as im:
            w, h = im.size

        mask = Image.new("L", (w, h), 255)
        draw = ImageDraw.Draw(mask)
        # Mask top-right / bottom-right YouTube channel logo watermarks on video frames
        if "stills" not in img_path.parent.name:
            draw.rectangle([(int(w * 0.86), int(h * 0.88)), (w, h)], fill=0)
            draw.rectangle([(int(w * 0.88), 0), (w, int(h * 0.09))], fill=0)
        if img_path.parent.name in driving_groups:
            # Mask car dashboard / hood region (bottom 20%)
            draw.rectangle([(0, int(h * 0.80)), (w, h)], fill=0)
        mask.save(out_sfm)

        if dynamic_masks_dir is not None:
            out_dyn = dynamic_masks_dir / rel.parent / colmap_name
            out_dyn.parent.mkdir(parents=True, exist_ok=True)
            _link_or_copy(out_sfm, out_dyn)
            out_grut = dynamic_masks_dir / rel.parent / f"{rel.stem}_mask.png"
            _link_or_copy(out_dyn, out_grut)

        if sky_masks_dir is not None:
            out_sky = sky_masks_dir / rel.parent / colmap_name
            out_sky.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (w, h), 0).save(out_sky)

        count += 1
    return count


def run_dynamic_mask(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Write the Grounded-SAM 2 + SegFormer GPU worker and execute it or build CPU baseline masks."""
    mask_dir = workdir / "02_masks"
    sfm_masks_dir = mask_dir / "sfm_masks"
    dynamic_masks_dir = mask_dir / "dynamic_masks"
    sky_masks_dir = mask_dir / "sky_masks"
    images_dir = workdir / "01_ingest" / "images"

    mask_dir.mkdir(parents=True, exist_ok=True)
    sfm_masks_dir.mkdir(parents=True, exist_ok=True)
    dynamic_masks_dir.mkdir(parents=True, exist_ok=True)
    sky_masks_dir.mkdir(parents=True, exist_ok=True)

    # Filter out sky/windshield defensively even if a custom JSON config includes them
    clean_prompts = [
        p for p in zone.pipeline.dynamic_mask_prompts if p.strip().lower() not in {"sky", "windshield"}
    ]
    prompts_path = mask_dir / "dynamic_prompts.json"
    prompts_path.write_text(
        json.dumps(clean_prompts, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    worker_path = mask_dir / "run_grounded_sam2.py"
    worker_path.write_text(MASK_WORKER_TEMPLATE, encoding="utf-8")
    worker_path.chmod(0o755)

    driving_groups = sorted(
        {s.camera_group for s in zone.youtube_sources if s.modality == "driving"}
    )
    cmd = [
        sys.executable,
        str(worker_path),
        "--images-dir",
        str(images_dir),
        "--sfm-masks-dir",
        str(sfm_masks_dir),
        "--dynamic-masks-dir",
        str(dynamic_masks_dir),
        "--sky-masks-dir",
        str(sky_masks_dir),
        "--prompts-json",
        str(prompts_path),
        "--dilation",
        str(zone.pipeline.mask_dilation_px),
        "--driving-groups",
        *driving_groups,
    ]

    mode = "dry_run_baseline"
    masks_generated = 0
    if not dry_run:
        subprocess.run(cmd, check=True)
        mode = "grounded_sam2_segformer_gpu"
        masks_generated = sum(1 for _ in sfm_masks_dir.rglob("*.png"))
    elif images_dir.exists():
        masks_generated = generate_baseline_masks(
            images_dir,
            sfm_masks_dir,
            set(driving_groups),
            dynamic_masks_dir=dynamic_masks_dir,
            sky_masks_dir=sky_masks_dir,
        )

    legacy_masks_path = _sync_legacy_masks_symlink(mask_dir, sfm_masks_dir)

    report = {
        "stage": "s02_dynamic_mask",
        "mode": mode,
        "mask_filename_convention": {
            "colmap_and_gsplat": "<rel.parent>/<rel.name>.png (e.g. cam/frame_00001.jpg.png)",
            "3dgrut": "<rel.parent>/<rel.stem>_mask.png",
        },
        "mask_dirs": {
            "sfm_masks": str(sfm_masks_dir),
            "dynamic_masks": str(dynamic_masks_dir),
            "sky_masks": str(sky_masks_dir),
            "legacy_masks_symlink": str(legacy_masks_path),
        },
        "prompts": clean_prompts,
        "sky_model": "nvidia/segformer-b2-finetuned-ade-512-512 (ADE20K class 2, 0px dilation)",
        "dilation_px": zone.pipeline.mask_dilation_px,
        "driving_camera_groups": driving_groups,
        "worker_script": str(worker_path),
        "gpu_command": " ".join(cmd),
        "masks_generated": masks_generated,
    }
    (mask_dir / "mask_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
