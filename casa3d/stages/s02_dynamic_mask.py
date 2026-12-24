"""Stage 2: Zero-shot AI dynamic object masking (Grounded-SAM 2) for clean static urban 3DGS."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from casa3d.config import ZoneConfig

MASK_WORKER_TEMPLATE = '''#!/usr/bin/env python3
"""GPU Worker: Grounded-SAM 2 dynamic object & windshield masking for Casa3D."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--masks-dir", required=True)
    parser.add_argument("--prompts-json", required=True)
    parser.add_argument("--dilation", type=int, default=14)
    parser.add_argument("--driving-groups", nargs="*", default=[])
    args = parser.parse_args()

    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompts = json.loads(Path(args.prompts_json).read_text())
    text_prompt = " . ".join(prompts) + " ."

    gd_id = "IDEA-Research/grounding-dino-base"
    gd_processor = AutoProcessor.from_pretrained(gd_id)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id).to(device)
    sam_predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-large", device=device)

    images_root = Path(args.images_dir)
    masks_root = Path(args.masks_dir)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.dilation * 2 + 1, args.dilation * 2 + 1))

    for img_path in sorted(images_root.rglob("*.jpg")):
        rel = img_path.relative_to(images_root)
        out_mask = masks_root / rel.with_suffix(".png")
        out_mask.parent.mkdir(parents=True, exist_ok=True)
        if out_mask.exists():
            continue

        pil_img = Image.open(img_path).convert("RGB")
        w, h = pil_img.size
        inputs = gd_processor(images=pil_img, text=text_prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = gd_model(**inputs)
        results = gd_processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=0.28, text_threshold=0.24, target_sizes=[(h, w)]
        )[0]

        # COLMAP/gsplat convention: 255 = static scene to keep, 0 = dynamic region to ignore
        keep_mask = np.full((h, w), 255, dtype=np.uint8)
        boxes = results["boxes"].cpu().numpy()
        if len(boxes) > 0:
            sam_predictor.set_image(np.array(pil_img))
            masks, _, _ = sam_predictor.predict(box=boxes, multimask_output=False)
            if masks.ndim == 4:
                masks = masks[:, 0]
            union = np.any(masks > 0.5, axis=0).astype(np.uint8) * 255
            union = cv2.dilate(union, kernel, iterations=1)
            keep_mask[union > 0] = 0

        # Extra safety mask for dashcam hood / windshield reflections on driving videos
        if img_path.parent.name in set(args.driving_groups):
            keep_mask[int(h * 0.80):, :] = 0

        cv2.imwrite(str(out_mask), keep_mask)


if __name__ == "__main__":
    main()
'''


def generate_baseline_masks(
    images_dir: Path,
    masks_dir: Path,
    driving_groups: set[str],
) -> int:
    """CPU fallback mask builder: masks dashcam hoods & watermark corners for dry-run / testing."""
    count = 0
    for img_path in sorted(images_dir.rglob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        rel = img_path.relative_to(images_dir)
        out_mask = masks_dir / rel.with_suffix(".png")
        out_mask.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(img_path) as im:
            w, h = im.size
        mask = Image.new("L", (w, h), 255)
        draw = ImageDraw.Draw(mask)
        # Mask top-right / bottom-right YouTube channel logo watermarks
        draw.rectangle([(int(w * 0.86), int(h * 0.88)), (w, h)], fill=0)
        if img_path.parent.name in driving_groups:
            # Mask car dashboard / hood region (bottom 20%)
            draw.rectangle([(0, int(h * 0.80)), (w, h)], fill=0)
        mask.save(out_mask)
        count += 1
    return count


def run_dynamic_mask(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Write the Grounded-SAM 2 GPU worker and either execute it or build baseline masks."""
    mask_dir = workdir / "02_masks"
    masks_out = mask_dir / "masks"
    images_dir = workdir / "01_ingest" / "images"
    mask_dir.mkdir(parents=True, exist_ok=True)
    masks_out.mkdir(parents=True, exist_ok=True)

    prompts_path = mask_dir / "dynamic_prompts.json"
    prompts_path.write_text(
        json.dumps(zone.pipeline.dynamic_mask_prompts, indent=2, ensure_ascii=False),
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
        "--masks-dir",
        str(masks_out),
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
        mode = "grounded_sam2_gpu"
        masks_generated = sum(1 for _ in masks_out.rglob("*.png"))
    elif images_dir.exists():
        masks_generated = generate_baseline_masks(images_dir, masks_out, set(driving_groups))

    report = {
        "stage": "s02_dynamic_mask",
        "mode": mode,
        "prompts": zone.pipeline.dynamic_mask_prompts,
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
