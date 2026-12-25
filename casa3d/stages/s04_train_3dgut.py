"""Stage 4: SOTA 2026 3DGS Training (gsplat v1.6+ / 3DGUT / PPISP / DA3 Depth / Sky Alpha / Urban-GS / 3DGRUT)."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from typing import Any

from casa3d.config import ZoneConfig

PATCH_GSPLAT_SCRIPT = r'''#!/usr/bin/env python3
"""Generate Casa3D-patched gsplat colmap + simple_trainer modules without mutating /opt/gsplat.

Patches applied over upstream nerfstudio-project/gsplat@main:
1. colmap.py: fix nested camera_group/ directory crash in _resize_image_folder (gsplat#1066).
2. colmap.py: guard point_indices.get(image_name) against KeyError on 0-point images.
3. colmap.py: load & undistort Stage 2 dynamic_masks + sky_masks (COLMAP <name>.png or <stem>.png)
   and optional precomputed Depth Anything 3 metric depth maps (da3_depths/<rel>.npy).
4. simple_trainer.py:
   - Save parser.transform (4x4) to normalize_transform.json for exact ENU Z-up inversion.
   - Add --sky_alpha_lambda (alpha -> 0 on sky pixels under --random_bkgd).
   - Add --da3_depth_dir / --da3_depth_lambda (masked scale-invariant Pearson disparity loss).
   - Add --frame_weights_json (Urban-GS aerial-to-street modality-balanced WeightedRandomSampler).
   - Add --resume_ckpt (true training resume for coarse-to-fine 1080p -> 4K and Stage 5 distillation).
   - Guard all-False dynamic masks from producing NaN L1 loss.
"""

from __future__ import annotations

import argparse
import py_compile
import shutil
from pathlib import Path


def _patch_colmap(src: str) -> str:
    # 1. Follow symlinks in _get_rel_paths and parallelize _resize_image_folder (nested dirs + atomic Spot-safe writes)
    old_walk = '    for dp, dn, fn in os.walk(path_dir):'
    new_walk = '    for dp, dn, fn in os.walk(path_dir, followlinks=True):'
    if old_walk in src:
        src = src.replace(old_walk, new_walk, 1)

    old_resize_fn = (
        'def _resize_image_folder(image_dir: str, resized_dir: str, factor: int) -> str:\n'
        '    """Resize image folder."""\n'
        '    print(f"Downscaling images by {factor}x from {image_dir} to {resized_dir}.")\n'
        '    os.makedirs(resized_dir, exist_ok=True)\n'
        '\n'
        '    image_files = _get_rel_paths(image_dir)\n'
        '    for image_file in tqdm(image_files):\n'
        '        image_path = os.path.join(image_dir, image_file)\n'
        '        resized_path = os.path.join(\n'
        '            resized_dir, os.path.splitext(image_file)[0] + ".png"\n'
        '        )\n'
        '        if os.path.isfile(resized_path):\n'
        '            continue\n'
        '        image = imageio.imread(image_path)[..., :3]\n'
        '        resized_size = (\n'
        '            int(round(image.shape[1] / factor)),\n'
        '            int(round(image.shape[0] / factor)),\n'
        '        )\n'
        '        resized_image = np.array(\n'
        '            Image.fromarray(image).resize(resized_size, Image.BICUBIC)\n'
        '        )\n'
        '        imageio.imwrite(resized_path, resized_image)\n'
        '    return resized_dir'
    )
    new_resize_fn = (
        'def _resize_image_folder(image_dir: str, resized_dir: str, factor: int) -> str:\n'
        '    """Resize image folder in parallel with nested subdirs and Spot-safe atomic writes."""\n'
        '    print(f"Downscaling images by {factor}x from {image_dir} to {resized_dir} (parallel).")\n'
        '    os.makedirs(resized_dir, exist_ok=True)\n'
        '\n'
        '    image_files = _get_rel_paths(image_dir)\n'
        '    def _do_one(image_file: str) -> None:\n'
        '        image_path = os.path.join(image_dir, image_file)\n'
        '        resized_path = os.path.join(\n'
        '            resized_dir, os.path.splitext(image_file)[0] + ".png"\n'
        '        )\n'
        '        os.makedirs(os.path.dirname(resized_path), exist_ok=True)\n'
        '        if os.path.isfile(resized_path) and os.path.getsize(resized_path) > 1024:\n'
        '            return\n'
        '        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)\n'
        '        if bgr is None:\n'
        '            image = imageio.imread(image_path)[..., :3]\n'
        '            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)\n'
        '        resized_size = (\n'
        '            max(1, int(round(bgr.shape[1] / factor))),\n'
        '            max(1, int(round(bgr.shape[0] / factor))),\n'
        '        )\n'
        '        resized_bgr = cv2.resize(bgr, resized_size, interpolation=cv2.INTER_AREA)\n'
        '        tmp_path = resized_path + ".tmp.png"\n'
        '        cv2.imwrite(tmp_path, resized_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])\n'
        '        os.replace(tmp_path, resized_path)\n'
        '    workers = min(16, max(2, os.cpu_count() or 4))\n'
        '    with ThreadPoolExecutor(max_workers=workers) as pool:\n'
        '        list(tqdm(pool.map(_do_one, image_files), total=len(image_files)))\n'
        '    return resized_dir'
    )
    if old_resize_fn in src:
        src = src.replace(old_resize_fn, new_resize_fn, 1)
    else:
        old_resize = '        if os.path.isfile(resized_path):\n            continue'
        new_resize = (
            '        os.makedirs(os.path.dirname(resized_path), exist_ok=True)\n'
            '        if os.path.isfile(resized_path):\n'
            '            continue'
        )
        if old_resize in src and 'os.makedirs(os.path.dirname(resized_path)' not in src:
            src = src.replace(old_resize, new_resize, 1)

    # 1b. Auto-generate (or resume after Spot preemption) images_<factor> before upstream existence check
    old_dir_check = (
        '        colmap_image_dir = os.path.join(data_dir, "images")\n'
        '        image_dir = os.path.join(data_dir, "images" + image_dir_suffix)\n'
        '        for d in [image_dir, colmap_image_dir]:'
    )
    new_dir_check = (
        '        colmap_image_dir = os.path.join(data_dir, "images")\n'
        '        image_dir = os.path.join(data_dir, "images" + image_dir_suffix)\n'
        '        if factor > 1 and os.path.exists(colmap_image_dir) and (\n'
        '            not os.path.exists(image_dir)\n'
        '            or len(_get_rel_paths(image_dir)) < len(_get_rel_paths(colmap_image_dir))\n'
        '        ):\n'
        '            _resize_image_folder(colmap_image_dir, image_dir, factor=factor)\n'
        '        for d in [image_dir, colmap_image_dir]:'
    )
    if old_dir_check in src:
        src = src.replace(old_dir_check, new_dir_check, 1)

    # 2. Extend Dataset.__init__ to accept da3_depth_dir, normal_dir, frame_weights_json, & mask directories
    old_ds_init = (
        '    def __init__(\n'
        '        self,\n'
        '        parser: Parser,\n'
        '        split: str = "train",\n'
        '        patch_size: Optional[int] = None,\n'
        '        load_depths: bool = False,\n'
        '    ):'
    )
    new_ds_init = (
        '    def __init__(\n'
        '        self,\n'
        '        parser: Parser,\n'
        '        split: str = "train",\n'
        '        patch_size: Optional[int] = None,\n'
        '        load_depths: bool = False,\n'
        '        da3_depth_dir: Optional[str] = None,\n'
        '        normal_dir: Optional[str] = None,\n'
        '        frame_weights_json: Optional[str] = None,\n'
        '    ):'
    )
    if old_ds_init in src:
        src = src.replace(old_ds_init, new_ds_init, 1)

    old_ds_body = '        self.images: Optional[List[torch.Tensor]] = None'
    new_ds_body = (
        '        self.images: Optional[List[torch.Tensor]] = None\n'
        '        self.da3_depth_dir = da3_depth_dir\n'
        '        self.normal_dir = normal_dir\n'
        '        self.dynamic_masks_dir = os.path.join(self.parser.data_dir, "dynamic_masks")\n'
        '        if not os.path.isdir(self.dynamic_masks_dir):\n'
        '            self.dynamic_masks_dir = os.path.join(self.parser.data_dir, "masks")\n'
        '        self.sky_masks_dir = os.path.join(self.parser.data_dir, "sky_masks")\n'
        '        self.rgb_weight_map = {}\n'
        '        self.stills_rgb_weight = 1.45\n'
        '        self.pano360_rgb_weight = 1.15\n'
        '        if frame_weights_json and os.path.isfile(frame_weights_json):\n'
        '            import json as _json\n'
        '            _fw = _json.loads(open(frame_weights_json, "r", encoding="utf-8").read())\n'
        '            self.stills_rgb_weight = float(_fw.get("stills_rgb_loss_weight", 1.45))\n'
        '            self.pano360_rgb_weight = float(_fw.get("pano360_rgb_loss_weight", 1.15))\n'
        '            for _gk, _gv in (_fw.get("camera_groups") or {}).items():\n'
        '                self.rgb_weight_map[_gk] = float(_gv.get("rgb_loss_weight", 1.0))\n'
        '\n'
        '    def _rgb_weight_for(self, image_name: str) -> float:\n'
        '        grp = image_name.replace("\\\\", "/").split("/")[0]\n'
        '        grp_l = grp.lower()\n'
        '        if "pano360" in grp_l:\n'
        '            return self.pano360_rgb_weight\n'
        '        if "stills" in grp_l:\n'
        '            return self.stills_rgb_weight\n'
        '        base_grp = grp.rsplit("_shot", 1)[0] if "_shot" in grp else grp\n'
        '        return float(self.rgb_weight_map.get(grp, self.rgb_weight_map.get(base_grp, 1.0)))\n'
        '\n'
        '    @staticmethod\n'
        '    def _find_mask_path(mask_root: str, image_name: str) -> Optional[str]:\n'
        '        if not mask_root or not os.path.isdir(mask_root):\n'
        '            return None\n'
        '        cand1 = os.path.join(mask_root, image_name + ".png")\n'
        '        if os.path.isfile(cand1):\n'
        '            return cand1\n'
        '        stem = os.path.splitext(image_name)[0]\n'
        '        cand2 = os.path.join(mask_root, stem + ".png")\n'
        '        if os.path.isfile(cand2):\n'
        '            return cand2\n'
        '        return None\n'
        '\n'
        '    def _load_and_undistort_mask(self, mask_path: str, camera_id: int, target_hw: tuple, default_val: int = 255) -> np.ndarray:\n'
        '        m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)\n'
        '        if m is None:\n'
        '            return np.full(target_hw, default_val, dtype=np.uint8)\n'
        '        params = self.parser.params_dict[camera_id]\n'
        '        if len(params) > 0:\n'
        '            mapx = self.parser.mapx_dict[camera_id]\n'
        '            mapy = self.parser.mapy_dict[camera_id]\n'
        '            if m.shape[1] != mapx.shape[1] or m.shape[0] != mapx.shape[0]:\n'
        '                m = cv2.resize(m, (mapx.shape[1], mapx.shape[0]), interpolation=cv2.INTER_NEAREST)\n'
        '            m = cv2.remap(m, mapx, mapy, cv2.INTER_NEAREST)\n'
        '            x, y, w, h = self.parser.roi_undist_dict[camera_id]\n'
        '            m = m[y : y + h, x : x + w]\n'
        '        if m.shape[0] != target_hw[0] or m.shape[1] != target_hw[1]:\n'
        '            m = cv2.resize(m, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_NEAREST)\n'
        '        return m'
    )
    if old_ds_body in src:
        src = src.replace(old_ds_body, new_ds_body, 1)

    # 3. Load dynamic_masks, sky_masks, DA3 depth, and DSINE surface normals in Dataset.__getitem__
    old_getitem = (
        '        mask = self.parser.mask_dict[camera_id]\n\n'
        '        if self.patch_size is not None:\n'
        '            # Random crop.\n'
        '            h, w = image.shape[:2]\n'
        '            x = np.random.randint(0, max(w - self.patch_size, 1))\n'
        '            y = np.random.randint(0, max(h - self.patch_size, 1))\n'
        '            image = image[y : y + self.patch_size, x : x + self.patch_size]\n'
        '            K[0, 2] -= x\n'
        '            K[1, 2] -= y'
    )
    new_getitem = (
        '        mask = self.parser.mask_dict[camera_id]\n'
        '        img_h, img_w = int(image.shape[0]), int(image.shape[1])\n'
        '        image_name = self.parser.image_names[index]\n'
        '        dyn_path = self._find_mask_path(self.dynamic_masks_dir, image_name)\n'
        '        if dyn_path is not None:\n'
        '            # Stage 2 dynamic_masks convention: 255 = static scene to supervise, 0 = dynamic/hood/watermark\n'
        '            dyn_keep = self._load_and_undistort_mask(dyn_path, camera_id, (img_h, img_w), default_val=255) >= 128\n'
        '            mask = dyn_keep if mask is None else np.logical_and(mask, dyn_keep)\n'
        '        sky_mask = None\n'
        '        sky_path = self._find_mask_path(self.sky_masks_dir, image_name)\n'
        '        if sky_path is not None:\n'
        '            # Stage 2 sky_masks convention: 255 = sky pixel (SegFormer ADE20K class 2, 0px), 0 = non-sky\n'
        '            sky_mask = self._load_and_undistort_mask(sky_path, camera_id, (img_h, img_w), default_val=0) >= 128\n'
        '        da3_depth = None\n'
        '        if self.da3_depth_dir:\n'
        '            d_cand = os.path.join(self.da3_depth_dir, os.path.splitext(image_name)[0] + ".npy")\n'
        '            if os.path.isfile(d_cand):\n'
        '                d_arr = np.load(d_cand).astype(np.float32)\n'
        '                params = self.parser.params_dict[camera_id]\n'
        '                if len(params) > 0:\n'
        '                    mapx = self.parser.mapx_dict[camera_id]\n'
        '                    mapy = self.parser.mapy_dict[camera_id]\n'
        '                    if d_arr.shape[1] != mapx.shape[1] or d_arr.shape[0] != mapx.shape[0]:\n'
        '                        d_arr = cv2.resize(d_arr, (mapx.shape[1], mapx.shape[0]), interpolation=cv2.INTER_LINEAR)\n'
        '                    d_arr = cv2.remap(d_arr, mapx, mapy, cv2.INTER_LINEAR)\n'
        '                    ux, uy, uw, uh = self.parser.roi_undist_dict[camera_id]\n'
        '                    d_arr = d_arr[uy : uy + uh, ux : ux + uw]\n'
        '                if d_arr.shape[0] != img_h or d_arr.shape[1] != img_w:\n'
        '                    d_arr = cv2.resize(d_arr, (img_w, img_h), interpolation=cv2.INTER_LINEAR)\n'
        '                da3_depth = d_arr\n'
        '        normal_map = None\n'
        '        if self.normal_dir:\n'
        '            n_cand = os.path.join(self.normal_dir, os.path.splitext(image_name)[0] + ".npy")\n'
        '            if os.path.isfile(n_cand):\n'
        '                n_raw = np.load(n_cand)\n'
        '                n_arr = (n_raw.astype(np.float32) / 127.0) if n_raw.dtype == np.int8 else n_raw.astype(np.float32)\n'
        '                params = self.parser.params_dict[camera_id]\n'
        '                if len(params) > 0:\n'
        '                    mapx = self.parser.mapx_dict[camera_id]\n'
        '                    mapy = self.parser.mapy_dict[camera_id]\n'
        '                    if n_arr.shape[1] != mapx.shape[1] or n_arr.shape[0] != mapx.shape[0]:\n'
        '                        n_arr = cv2.resize(n_arr, (mapx.shape[1], mapx.shape[0]), interpolation=cv2.INTER_LINEAR)\n'
        '                    n_arr = cv2.remap(n_arr, mapx, mapy, cv2.INTER_LINEAR)\n'
        '                    ux, uy, uw, uh = self.parser.roi_undist_dict[camera_id]\n'
        '                    n_arr = n_arr[uy : uy + uh, ux : ux + uw]\n'
        '                if n_arr.shape[0] != img_h or n_arr.shape[1] != img_w:\n'
        '                    n_arr = cv2.resize(n_arr, (img_w, img_h), interpolation=cv2.INTER_LINEAR)\n'
        '                n_norm = np.linalg.norm(n_arr, axis=-1, keepdims=True)\n'
        '                n_arr = np.where(n_norm > 1e-4, n_arr / np.maximum(n_norm, 1e-6), 0.0).astype(np.float32)\n'
        '                normal_map = n_arr\n\n'
        '        if self.patch_size is not None:\n'
        '            # Random crop applied identically to image, masks, DA3 depth, and DSINE normals.\n'
        '            h, w = image.shape[:2]\n'
        '            x = np.random.randint(0, max(w - self.patch_size, 1))\n'
        '            y = np.random.randint(0, max(h - self.patch_size, 1))\n'
        '            image = image[y : y + self.patch_size, x : x + self.patch_size]\n'
        '            if mask is not None:\n'
        '                mask = mask[y : y + self.patch_size, x : x + self.patch_size]\n'
        '            if sky_mask is not None:\n'
        '                sky_mask = sky_mask[y : y + self.patch_size, x : x + self.patch_size]\n'
        '            if da3_depth is not None:\n'
        '                da3_depth = da3_depth[y : y + self.patch_size, x : x + self.patch_size]\n'
        '            if normal_map is not None:\n'
        '                normal_map = normal_map[y : y + self.patch_size, x : x + self.patch_size]\n'
        '            K[0, 2] -= x\n'
        '            K[1, 2] -= y'
    )
    if old_getitem in src:
        src = src.replace(old_getitem, new_getitem, 1)

    old_mask_assign = (
        '        if mask is not None:\n'
        '            data["mask"] = torch.from_numpy(mask).bool()'
    )
    new_mask_assign = (
        '        data["rgb_weight"] = torch.tensor(self._rgb_weight_for(image_name), dtype=torch.float32)\n'
        '        if mask is not None:\n'
        '            if int(mask.sum()) < 16:\n'
        '                mask = np.ones_like(mask, dtype=bool)\n'
        '            data["mask"] = torch.from_numpy(np.ascontiguousarray(mask)).bool()\n'
        '        if sky_mask is not None:\n'
        '            data["sky_mask"] = torch.from_numpy(np.ascontiguousarray(sky_mask)).bool()\n'
        '        if da3_depth is not None:\n'
        '            data["da3_depth"] = torch.from_numpy(np.ascontiguousarray(da3_depth)).float()\n'
        '        if normal_map is not None:\n'
        '            data["normal_map"] = torch.from_numpy(np.ascontiguousarray(normal_map)).float()'
    )
    if old_mask_assign in src:
        src = src.replace(old_mask_assign, new_mask_assign, 1)

    # 4. Guard point_indices lookup against KeyError on 0-point registered frames
    old_pts = '            point_indices = self.parser.point_indices[image_name]'
    new_pts = '            point_indices = self.parser.point_indices.get(image_name, np.empty((0,), dtype=np.int32))'
    if old_pts in src:
        src = src.replace(old_pts, new_pts, 1)

    # 5. Robust outlier-immune scene_scale (prevents a single distant telephoto/Wikimedia still from exploding means_lr)
    old_scale = (
        '        camera_locations = camtoworlds[:, :3, 3]\n'
        '        scene_center = np.mean(camera_locations, axis=0)\n'
        '        dists = np.linalg.norm(camera_locations - scene_center, axis=1)\n'
        '        self.scene_scale = np.max(dists)'
    )
    new_scale = (
        '        camera_locations = camtoworlds[:, :3, 3]\n'
        '        scene_center = np.median(camera_locations, axis=0)\n'
        '        dists = np.linalg.norm(camera_locations - scene_center, axis=1)\n'
        '        self.scene_scale = float(max(np.percentile(dists, 98), 1e-3))'
    )
    if old_scale in src:
        src = src.replace(old_scale, new_scale, 1)

    return src


def _patch_simple_trainer(src: str) -> str:
    # 1. Import patched colmap module + Sobel edge loss + edge-guarded depth-to-normal helper
    sobel_helper = (
        'from colmap_casa3d import Dataset, Parser\n\n'
        'def _casa3d_sobel_edge_loss(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:\n'
        '    """Lightweight 3x3 Sobel high-frequency architectural edge L1 loss (<80 MB VRAM at 4K)."""\n'
        '    p = pred.permute(0, 3, 1, 2)\n'
        '    g = target.permute(0, 3, 1, 2)\n'
        '    if mask is not None:\n'
        '        m = mask.unsqueeze(1).to(p.dtype)\n'
        '        p = p * m\n'
        '        g = g * m\n'
        '    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=p.device, dtype=p.dtype) / 8.0\n'
        '    ky = kx.t()\n'
        '    kx = kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1)\n'
        '    ky = ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1)\n'
        '    px = F.conv2d(p, kx, padding=1, groups=3)\n'
        '    gx = F.conv2d(g, kx, padding=1, groups=3)\n'
        '    py = F.conv2d(p, ky, padding=1, groups=3)\n'
        '    gy = F.conv2d(g, ky, padding=1, groups=3)\n'
        '    return 0.5 * (F.l1_loss(px, gx) + F.l1_loss(py, gy))\n\n'
        'def _casa3d_depth_to_normals(depths: torch.Tensor, Ks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:\n'
        '    """Derive camera-space outward normals (X=right, Y=down, Z=front; wall=(0,0,+1)) from rendered expected depth.\n'
        '    Uses +cross(dP/du, dP/dv) matching baegwangbin/DSINE exactly, plus an 8% depth-discontinuity edge guard."""\n'
        '    d = depths.squeeze(-1)\n'
        '    B, H, W = d.shape\n'
        '    device, dtype = d.device, d.dtype\n'
        '    if H < 3 or W < 3:\n'
        '        zeros = torch.zeros((B, H, W, 3), device=device, dtype=dtype)\n'
        '        zeros[..., 2] = 1.0\n'
        '        return zeros, torch.zeros((B, H, W), device=device, dtype=torch.bool)\n'
        '    ys = (torch.arange(H, device=device, dtype=dtype) + 0.5).view(1, H, 1)\n'
        '    xs = (torch.arange(W, device=device, dtype=dtype) + 0.5).view(1, 1, W)\n'
        '    fx = Ks[:, 0, 0].view(B, 1, 1).clamp(min=1e-3)\n'
        '    fy = Ks[:, 1, 1].view(B, 1, 1).clamp(min=1e-3)\n'
        '    cx = Ks[:, 0, 2].view(B, 1, 1)\n'
        '    cy = Ks[:, 1, 2].view(B, 1, 1)\n'
        '    pts = torch.stack([(xs - cx) / fx * d, (ys - cy) / fy * d, d], dim=-1)\n'
        '    dx = pts[:, 1:-1, 2:, :] - pts[:, 1:-1, :-2, :]\n'
        '    dy = pts[:, 2:, 1:-1, :] - pts[:, :-2, 1:-1, :]\n'
        '    cross = torch.linalg.cross(dx, dy, dim=-1)\n'
        '    norm_inner = F.normalize(cross, p=2.0, dim=-1, eps=1e-8)\n'
        '    d_c = d[:, 1:-1, 1:-1]\n'
        '    d_l = d[:, 1:-1, :-2]\n'
        '    d_r = d[:, 1:-1, 2:]\n'
        '    d_t = d[:, :-2, 1:-1]\n'
        '    d_b = d[:, 2:, 1:-1]\n'
        '    pos_ok = (d_c > 1e-3) & (d_l > 1e-3) & (d_r > 1e-3) & (d_t > 1e-3) & (d_b > 1e-3)\n'
        '    edge_ok = ((d_r - d_l).abs() < 0.08 * d_c) & ((d_b - d_t).abs() < 0.08 * d_c) & (cross.norm(dim=-1) > 1e-10)\n'
        '    normals = torch.zeros((B, H, W, 3), device=device, dtype=dtype)\n'
        '    normals[..., 2] = 1.0\n'
        '    normals[:, 1:-1, 1:-1, :] = norm_inner\n'
        '    valid = torch.zeros((B, H, W), device=device, dtype=torch.bool)\n'
        '    valid[:, 1:-1, 1:-1] = pos_ok & edge_ok\n'
        '    return normals, valid'
    )
    src = src.replace(
        'from datasets.colmap import Dataset, Parser',
        sobel_helper,
        1,
    )

    # 2. Add Casa3D Config fields
    old_cfg_anchor = '    # 3DGUT (uncented transform + eval 3D)\n    with_ut: bool = False\n    with_eval3d: bool = False'
    new_cfg_anchor = (
        '    # 3DGUT (unscented transform + eval 3D)\n'
        '    with_ut: bool = False\n'
        '    with_eval3d: bool = False\n\n'
        '    # --- Casa3D v1.2.0 ONLINE-MAX Hyper-Realism Extensions ---\n'
        '    # Sky alpha-zero suppression weight (requires sky_masks + --random_bkgd)\n'
        '    sky_alpha_lambda: float = 0.0\n'
        '    # Precomputed Depth Anything 3 float16 .npy depth maps directory\n'
        '    da3_depth_dir: Optional[str] = None\n'
        '    # Weight for masked scale-invariant DA3 disparity correlation loss\n'
        '    da3_depth_lambda: float = 0.05\n'
        '    # Precomputed DSINE camera-space int8 .npy surface normal maps directory\n'
        '    normal_dir: Optional[str] = None\n'
        '    # Weight for edge-guarded cosine + 0.5*L1 architectural surface normal loss\n'
        '    normal_loss_lambda: float = 0.0\n'
        '    # Step index where surface normal supervision activates after initial depth warm-up\n'
        '    normal_start_step: int = 3000\n'
        '    # Urban-GS modality-balanced sampling + Solar Photometric Core RGB weights JSON\n'
        '    frame_weights_json: Optional[str] = None\n'
        '    # Separate Solar Photometric Core RGB weighting (1.45x Hero/Stills, 1.15x Pano360, 0.35x Support) from 1.0x geometry\n'
        '    solar_photometric_core: bool = False\n'
        '    # Late-stage native-4K 512px patch LPIPS perceptual sharpening weight (stateless self.lpips.net)\n'
        '    lpips_loss_lambda: float = 0.0\n'
        '    # Late-stage full-frame Sobel architectural high-frequency edge loss weight\n'
        '    edge_loss_lambda: float = 0.0\n'
        '    # Step index where late-stage LPIPS + Sobel Edge Finisher activates (after geometry stabilizes)\n'
        '    finisher_start_step: int = 32000\n'
        '    # Patch size in native pixels for low-VRAM 4K LPIPS sharpening\n'
        '    lpips_patch_size: int = 512\n'
        '    # Save parser.transform (4x4) here so PLY export can invert back to ENU Z-up\n'
        '    save_normalize_transform: Optional[str] = None\n'
        '    # Resume training weights from a previous gsplat checkpoint (.pt) for coarse-to-fine\n'
        '    resume_ckpt: Optional[str] = None'
    )
    if old_cfg_anchor in src:
        src = src.replace(old_cfg_anchor, new_cfg_anchor, 1)

    # 2b. Upstream gsplat@main passes fused=True unconditionally, which crashes SelectiveAdam (--visible_adam) & SparseAdam
    old_fused = (
        '            betas=(1 - BS * (1 - 0.9), 1 - BS * (1 - 0.999)),\n'
        '            fused=True,\n'
        '        )'
    )
    new_fused = (
        '            betas=(1 - BS * (1 - 0.9), 1 - BS * (1 - 0.999)),\n'
        '            **({"fused": True} if optimizer_class is torch.optim.Adam else {}),\n'
        '        )'
    )
    if old_fused in src:
        src = src.replace(old_fused, new_fused, 1)

    # 3. Pass da3_depth_dir, normal_dir & frame_weights_json to Dataset and persist normalize_transform.json
    old_trainset = (
        '            self.trainset = Dataset(\n'
        '                self.parser,\n'
        '                split="train",\n'
        '                patch_size=cfg.patch_size,\n'
        '                load_depths=cfg.depth_loss,\n'
        '            )'
    )
    new_trainset = (
        '            self.trainset = Dataset(\n'
        '                self.parser,\n'
        '                split="train",\n'
        '                patch_size=cfg.patch_size,\n'
        '                load_depths=cfg.depth_loss,\n'
        '                da3_depth_dir=cfg.da3_depth_dir,\n'
        '                normal_dir=cfg.normal_dir,\n'
        '                frame_weights_json=cfg.frame_weights_json,\n'
        '            )\n'
        '            if world_rank == 0 and cfg.save_normalize_transform:\n'
        '                tf_path = Path(cfg.save_normalize_transform)\n'
        '                tf_path.parent.mkdir(parents=True, exist_ok=True)\n'
        '                tf_payload = {\n'
        '                    "normalize_world_space": bool(cfg.normalize_world_space),\n'
        '                    "transform_4x4": self.parser.transform.tolist(),\n'
        '                    "scene_scale": float(self.parser.scene_scale),\n'
        '                    "source_coordinate_frame": "enu_z_up",\n'
        '                }\n'
        '                tf_path.write_text(json.dumps(tf_payload, indent=2), encoding="utf-8")'
    )
    if old_trainset in src:
        src = src.replace(old_trainset, new_trainset, 1)

    # 4. Support --resume_ckpt inside Runner.train() before loop & Urban-GS WeightedRandomSampler
    old_loader = (
        '        trainloader = torch.utils.data.DataLoader(\n'
        '            self.trainset,\n'
        '            batch_size=cfg.batch_size,\n'
        '            shuffle=True,\n'
        '            num_workers=4,\n'
        '            persistent_workers=True,\n'
        '            pin_memory=True,\n'
        '        )'
    )
    new_loader = (
        '        if cfg.resume_ckpt and os.path.isfile(cfg.resume_ckpt):\n'
        '            print(f"[Casa3D] Resuming Gaussians from {cfg.resume_ckpt}")\n'
        '            ckpt_data = torch.load(cfg.resume_ckpt, map_location=device, weights_only=False)\n'
        '            sd_splats = ckpt_data["splats"]\n'
        '            for k in list(self.splats.keys()):\n'
        '                if k in sd_splats:\n'
        '                    t = sd_splats[k].to(device=device, dtype=self.splats[k].dtype)\n'
        '                    self.splats[k] = torch.nn.Parameter(t)\n'
        '            self.scene = GaussianScene.from_splats(self.splats, id="scene")\n'
        '            self.splats = self.scene.splats\n'
        '            for k in list(self.splats.keys()):\n'
        '                if k in self.optimizers:\n'
        '                    self.optimizers[k].param_groups[0]["params"] = [self.splats[k]]\n'
        '                    self.optimizers[k].state.clear()\n'
        '            self.stage = Stage()\n'
        '            self.stage.add_scene(self.scene, self.rasterize_splats)\n'
        '            if isinstance(self.cfg.strategy, DefaultStrategy):\n'
        '                self.strategy_state = self.cfg.strategy.initialize_state(scene_scale=self.scene_scale)\n'
        '            elif isinstance(self.cfg.strategy, MCMCStrategy):\n'
        '                self.strategy_state = self.cfg.strategy.initialize_state()\n'
        '            if self.post_processing_module is not None and "post_processing" in ckpt_data:\n'
        '                try:\n'
        '                    self.post_processing_module.load_state_dict(ckpt_data["post_processing"], strict=False)\n'
        '                except Exception as exc:\n'
        '                    print(f"[Casa3D] Warning: skipped post_processing state resume ({exc})")\n'
        '            init_step = int(ckpt_data.get("step", -1)) + 1\n'
        '            for _ in range(init_step):\n'
        '                for _sch in schedulers:\n'
        '                    _sch.step()\n'
        '            print(f"[Casa3D] Resumed {len(self.splats[\'means\'])} splats at step {init_step}/{max_steps}")\n'
        '\n'
        '        sampler = None\n'
        '        if cfg.frame_weights_json and os.path.isfile(cfg.frame_weights_json):\n'
        '            fw_cfg = json.loads(Path(cfg.frame_weights_json).read_text(encoding="utf-8"))\n'
        '            grp_map = fw_cfg.get("camera_groups", {})\n'
        '            drone_target = float(fw_cfg.get("target_drone_sampling_prob", 0.33))\n'
        '            raw_w, is_drone = [], []\n'
        '            for idx in self.trainset.indices:\n'
        '                grp = Path(self.parser.image_names[idx]).parts[0]\n'
        '                base_grp = grp.rsplit("_shot", 1)[0] if "_shot" in grp else grp\n'
        '                info_g = grp_map.get(grp) or grp_map.get(base_grp, {})\n'
        '                raw_w.append(max(0.1, float(info_g.get("weight", 1.25 if "stills" in grp.lower() else 1.0))))\n'
        '                is_drone.append(info_g.get("modality") == "drone")\n'
        '            sum_drone = sum(w for w, d in zip(raw_w, is_drone) if d)\n'
        '            sum_ground = sum(w for w, d in zip(raw_w, is_drone) if not d)\n'
        '            if sum_drone > 0 and sum_ground > 0:\n'
        '                norm_w = [\n'
        '                    (w / sum_drone) * drone_target if d else (w / sum_ground) * (1.0 - drone_target)\n'
        '                    for w, d in zip(raw_w, is_drone)\n'
        '                ]\n'
        '            else:\n'
        '                norm_w = raw_w\n'
        '            sampler = torch.utils.data.WeightedRandomSampler(\n'
        '                weights=torch.as_tensor(norm_w, dtype=torch.double),\n'
        '                num_samples=len(self.trainset),\n'
        '                replacement=True,\n'
        '            )\n'
        '            print(f"[Casa3D] Urban-GS modality-balanced sampler enabled (drone_prob={drone_target:.2f})")\n'
        '\n'
        '        trainloader = torch.utils.data.DataLoader(\n'
        '            self.trainset,\n'
        '            batch_size=cfg.batch_size,\n'
        '            shuffle=(sampler is None),\n'
        '            sampler=sampler,\n'
        '            num_workers=4,\n'
        '            persistent_workers=True,\n'
        '            pin_memory=True,\n'
        '        )'
    )
    if old_loader in src:
        src = src.replace(old_loader, new_loader, 1)

    # 5. Request RGB+ED when DA3 depth or DSINE surface normal supervision is active
    old_render_mode = '                render_mode="RGB+ED" if cfg.depth_loss else "RGB",'
    new_render_mode = (
        '                render_mode="RGB+ED" if (cfg.depth_loss or ("da3_depth" in data and cfg.da3_depth_lambda > 0) or ("normal_map" in data and cfg.normal_loss_lambda > 0 and step >= cfg.normal_start_step)) else "RGB",'
    )
    if old_render_mode in src:
        src = src.replace(old_render_mode, new_render_mode, 1)

    # 6. Guard masked L1 loss + inject Solar Core RGB weight, Late-Stage LPIPS/Edge Finisher, Sky Alpha-Zero, DA3 & DSINE Normals
    old_loss_block = (
        '            if masks is not None:\n'
        '                # Exclude masked pixels (e.g. ego vehicle) from L1.\n'
        '                # For SSIM (patch-based), zero out both sides at masked locations\n'
        '                # so masked patches don\'t pull colors toward an arbitrary value.\n'
        '                l1loss = l1_loss(colors[masks], pixels[masks]).mean()\n'
        '                colors_ssim = colors * masks[..., None]\n'
        '                pixels_ssim = pixels * masks[..., None]'
    )
    new_loss_block = (
        '            if masks is not None and masks.any():\n'
        '                # Exclude masked dynamic pixels from L1 and zero both sides for SSIM.\n'
        '                l1loss = l1_loss(colors[masks], pixels[masks]).mean()\n'
        '                colors_ssim = colors * masks[..., None]\n'
        '                pixels_ssim = pixels * masks[..., None]'
    )
    if old_loss_block in src:
        src = src.replace(old_loss_block, new_loss_block, 1)

    old_after_lerp = '            loss = torch.lerp(l1loss, ssimloss, cfg.ssim_lambda)'
    new_after_lerp = (
        '            photo_loss = torch.lerp(l1loss, ssimloss, cfg.ssim_lambda)\n'
        '            rgb_w = float(data["rgb_weight"].mean().item()) if (cfg.solar_photometric_core and "rgb_weight" in data) else 1.0\n'
        '            loss = photo_loss * rgb_w\n'
        '            if step >= cfg.finisher_start_step:\n'
        '                if cfg.edge_loss_lambda > 0.0:\n'
        '                    loss = loss + (cfg.edge_loss_lambda * rgb_w) * _casa3d_sobel_edge_loss(colors, pixels, masks)\n'
        '                if cfg.lpips_loss_lambda > 0.0 and hasattr(self, "lpips") and hasattr(self.lpips, "net"):\n'
        '                    _lh, _lw = int(colors.shape[1]), int(colors.shape[2])\n'
        '                    _ps = min(int(cfg.lpips_patch_size), _lh, _lw)\n'
        '                    if _ps >= 64:\n'
        '                        _by, _bx, _bcov = 0, 0, -1.0\n'
        '                        for _ in range(4):\n'
        '                            _cy = int(np.random.randint(0, max(_lh - _ps + 1, 1)))\n'
        '                            _cx = int(np.random.randint(0, max(_lw - _ps + 1, 1)))\n'
        '                            _cov = float(masks[:, _cy : _cy + _ps, _cx : _cx + _ps].float().mean().item()) if masks is not None else 1.0\n'
        '                            if _cov > _bcov:\n'
        '                                _bcov, _by, _bx = _cov, _cy, _cx\n'
        '                                if _cov >= 0.90:\n'
        '                                    break\n'
        '                        if _bcov >= 0.35:\n'
        '                            _pc = colors[:, _by : _by + _ps, _bx : _bx + _ps, :]\n'
        '                            _pg = pixels[:, _by : _by + _ps, _bx : _bx + _ps, :]\n'
        '                            if masks is not None:\n'
        '                                _pm = masks[:, _by : _by + _ps, _bx : _bx + _ps, None]\n'
        '                                _pc = _pc * _pm\n'
        '                                _pg = _pg * _pm\n'
        '                            _lpips_val = self.lpips.net(\n'
        '                                _pc.permute(0, 3, 1, 2).clamp(0.0, 1.0),\n'
        '                                _pg.permute(0, 3, 1, 2).clamp(0.0, 1.0),\n'
        '                                normalize=True,\n'
        '                            ).mean()\n'
        '                            loss = loss + (cfg.lpips_loss_lambda * rgb_w) * _lpips_val\n'
        '            sky_mask = data["sky_mask"].to(device) if "sky_mask" in data else None\n'
        '            if sky_mask is not None and cfg.sky_alpha_lambda > 0.0 and sky_mask.any():\n'
        '                # Drive sky opacity to 0 under random_bkgd for clean HDRI sky replacement (full 1.0x weight)\n'
        '                loss = loss + cfg.sky_alpha_lambda * alphas.squeeze(-1)[sky_mask].mean()\n'
        '            if (\n'
        '                "da3_depth" in data\n'
        '                and depths is not None\n'
        '                and cfg.da3_depth_lambda > 0.0\n'
        '            ):\n'
        '                # Dense metric DA3 depth supervision stays at full 1.0x across ALL videos (Hero + Support)\n'
        '                gt_d = data["da3_depth"].to(device)\n'
        '                pred_d = depths.squeeze(-1)\n'
        '                valid_d = (gt_d > 1e-3) & (pred_d > 1e-3) & torch.isfinite(gt_d)\n'
        '                if masks is not None:\n'
        '                    valid_d = valid_d & masks\n'
        '                if sky_mask is not None:\n'
        '                    valid_d = valid_d & (~sky_mask)\n'
        '                if int(valid_d.sum()) > 128:\n'
        '                    p_disp = 1.0 / pred_d[valid_d].clamp(min=1e-3)\n'
        '                    g_disp = 1.0 / gt_d[valid_d].clamp(min=1e-3)\n'
        '                    p_c = p_disp - p_disp.mean()\n'
        '                    g_c = g_disp - g_disp.mean()\n'
        '                    denom = (p_c.norm() * g_c.norm()).clamp(min=1e-6)\n'
        '                    pearson_loss = 1.0 - (p_c * g_c).sum() / denom\n'
        '                    loss = loss + cfg.da3_depth_lambda * pearson_loss\n'
        '            if (\n'
        '                "normal_map" in data\n'
        '                and depths is not None\n'
        '                and cfg.normal_loss_lambda > 0.0\n'
        '                and step >= cfg.normal_start_step\n'
        '            ):\n'
        '                # Dense DSINE/depth-derived architectural normal supervision (full 1.0x across ALL views)\n'
        '                gt_n = data["normal_map"].to(device)\n'
        '                pred_n, valid_n = _casa3d_depth_to_normals(depths, Ks)\n'
        '                valid_n = valid_n & (gt_n.norm(dim=-1) > 0.5) & torch.isfinite(gt_n).all(dim=-1)\n'
        '                if masks is not None:\n'
        '                    valid_n = valid_n & masks\n'
        '                if sky_mask is not None:\n'
        '                    valid_n = valid_n & (~sky_mask)\n'
        '                if int(valid_n.sum()) > 128:\n'
        '                    pn_v = pred_n[valid_n]\n'
        '                    gn_v = F.normalize(gt_n[valid_n], p=2.0, dim=-1, eps=1e-6)\n'
        '                    cos_loss = (1.0 - (pn_v * gn_v).sum(dim=-1)).mean()\n'
        '                    l1_n_loss = F.l1_loss(pn_v, gn_v)\n'
        '                    loss = loss + cfg.normal_loss_lambda * (cos_loss + 0.5 * l1_n_loss)'
    )
    if old_after_lerp in src:
        src = src.replace(old_after_lerp, new_after_lerp, 1)

    # 7. Guard optional PPISP PDF report plotting (upstream ppisp/report.py crashes with 1D traj IndexError on 1-image cameras)
    old_ppisp_rep = (
        '        runner.train()\n'
        '        runner.export_ppisp_reports()'
    )
    new_ppisp_rep = (
        '        runner.train()\n'
        '        try:\n'
        '            runner.export_ppisp_reports()\n'
        '        except Exception as _ppisp_exc:\n'
        '            print(f"[Casa3D] Warning: skipped optional PPISP PDF report ({_ppisp_exc})")'
    )
    if old_ppisp_rep in src:
        src = src.replace(old_ppisp_rep, new_ppisp_rep, 1)

    return src


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gsplat-examples", default="/opt/gsplat/examples")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    examples_dir = Path(args.gsplat_examples)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    colmap_src = examples_dir / "datasets" / "colmap.py"
    trainer_src = examples_dir / "simple_trainer.py"
    if not colmap_src.is_file() or not trainer_src.is_file():
        raise FileNotFoundError(
            f"Expected gsplat examples under {examples_dir} (missing datasets/colmap.py or simple_trainer.py)"
        )

    patched_colmap = _patch_colmap(colmap_src.read_text(encoding="utf-8"))
    patched_trainer = _patch_simple_trainer(trainer_src.read_text(encoding="utf-8"))

    # Copy normalize helper beside colmap_casa3d so relative import `.normalize` resolves cleanly
    norm_src = examples_dir / "datasets" / "normalize.py"
    if norm_src.is_file():
        shutil.copy2(norm_src, out_dir / "normalize.py")
    patched_colmap = patched_colmap.replace("from .normalize import", "from normalize import", 1)

    colmap_out = out_dir / "colmap_casa3d.py"
    trainer_out = out_dir / "simple_trainer_casa3d.py"
    colmap_out.write_text(patched_colmap, encoding="utf-8")
    trainer_out.write_text(patched_trainer, encoding="utf-8")

    py_compile.compile(str(colmap_out), doraise=True)
    py_compile.compile(str(trainer_out), doraise=True)
    print(f"[Casa3D] Patched gsplat trainer written & verified at {trainer_out}")


if __name__ == "__main__":
    main()
'''


PRECOMPUTE_DA3_SCRIPT = r'''#!/usr/bin/env python3
"""Precompute dense metric depth maps via Depth Anything 3 (DA3Metric-Large) for Stage 4 supervision."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _load_depth_model(model_id: str, device: str):
    try:
        from depth_anything_3.api import DepthAnything3  # type: ignore[import-not-found]

        model = DepthAnything3.from_pretrained(model_id).to(device).eval()
        return ("da3", model)
    except Exception as exc:
        print(f"[DA3] Native depth_anything_3 unavailable ({exc}); falling back to Transformers Depth Anything V2 Metric.")
        from transformers import pipeline

        pipe = pipeline(
            task="depth-estimation",
            model="depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
            device=0 if device == "cuda" else -1,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        )
        return ("hf_v2", pipe)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-id", default="depth-anything/DA3METRIC-LARGE")
    parser.add_argument("--max-edge", type=int, default=1024)
    args = parser.parse_args()

    images_root = Path(args.images_dir).resolve()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png"}
    image_paths = sorted(p for p in images_root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    pending = []
    for img_path in image_paths:
        rel = img_path.relative_to(images_root)
        out_npy = out_root / rel.with_suffix(".npy")
        if not out_npy.is_file():
            pending.append((img_path, out_npy))

    if not pending:
        print(f"[DA3] All {len(image_paths)} depth maps already cached in {out_root}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend, model = _load_depth_model(args.model_id, device)
    print(f"[DA3] Computing dense metric depth for {len(pending)} images via {backend} on {device}...")

    with torch.inference_mode():
        for idx, (img_path, out_npy) in enumerate(pending, start=1):
            out_npy.parent.mkdir(parents=True, exist_ok=True)
            pil_img = Image.open(img_path).convert("RGB")
            w, h = pil_img.size
            scale = min(1.0, args.max_edge / float(max(w, h)))
            if scale < 1.0:
                pil_small = pil_img.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.BILINEAR)
            else:
                pil_small = pil_img

            if backend == "da3":
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                    pred = model.inference([str(img_path)])
                depth = np.asarray(pred.depth[0], dtype=np.float32)
            else:
                res = model(pil_small)
                depth = np.asarray(res["predicted_depth"].detach().cpu().float().numpy(), dtype=np.float32)

            depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0, max=65000.0)
            np.save(out_npy, depth.astype(np.float16))
            if idx % 100 == 0 or idx == len(pending):
                print(f"[DA3] Progress: {idx}/{len(pending)}")


if __name__ == "__main__":
    main()
'''


PRECOMPUTE_NORMALS_SCRIPT = r'''#!/usr/bin/env python3
"""Precompute dense architectural surface normals via DSINE (CVPR 2024) with real COLMAP intrinsics.

Coordinate & sign convention (matching baegwangbin/DSINE exactly):
  - Right-handed OpenCV camera frame (X=right, Y=down, Z=front).
  - Outward normals: fronto-parallel wall facing camera = (0, 0, +1).
  - Saved as int8 quantized (H, W, 3) .npy (scale 127 -> <0.4 deg error, 2x smaller than float16).

Uses `predictor.infer_tensor(img_t, intrins=K_t)` directly because upstream `hugoycj/DSINE-hub`
`infer_pil()` drops the `intrins` argument. If DSINE weights or CUDA are unavailable, falls back
seamlessly to bilateral-smoothed DA3 depth-derived outward normals via `+cross(dP/du, dP/dv)`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


def _load_colmap_intrinsics(sparse_dir: Path | None) -> dict[str, tuple[float, float, float, float, int, int]]:
    """Read calibrated (fx, fy, cx, cy, width, height) per image from COLMAP sparse/0 via pycolmap."""
    out: dict[str, tuple[float, float, float, float, int, int]] = {}
    if sparse_dir is None or not sparse_dir.is_dir():
        return out
    try:
        import pycolmap  # type: ignore[import-not-found]

        recon = pycolmap.Reconstruction(str(sparse_dir))
        for img in recon.images.values():
            cam = recon.cameras.get(img.camera_id)
            if cam is None:
                continue
            try:
                K = np.asarray(cam.calibration_matrix(), dtype=np.float64)
                fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            except Exception:
                fx = float(getattr(cam, "focal_length_x", getattr(cam, "focal_length", cam.width * 0.85)))
                fy = float(getattr(cam, "focal_length_y", fx))
                cx = float(getattr(cam, "principal_point_x", cam.width * 0.5))
                cy = float(getattr(cam, "principal_point_y", cam.height * 0.5))
            rec = (fx, fy, cx, cy, int(cam.width), int(cam.height))
            norm_name = str(img.name).replace("\\", "/")
            out[norm_name] = rec
            out[Path(norm_name).name] = rec
    except Exception as exc:
        print(f"[DSINE] COLMAP intrinsics lookup skipped ({exc}); using FOV fallback.")
    return out


def _resolve_K(
    rel_posix: str,
    rw: int,
    rh: int,
    intrins_map: dict[str, tuple[float, float, float, float, int, int]],
) -> np.ndarray:
    rec = intrins_map.get(rel_posix) or intrins_map.get(Path(rel_posix).name)
    if rec is not None and rec[4] > 0 and rec[5] > 0:
        fx, fy, cx, cy, cw, ch = rec
        sx = rw / float(cw)
        sy = rh / float(ch)
        return np.array(
            [[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
    if "pano360" in rel_posix.lower():
        f = 0.5 * float(max(rw, rh))
    else:
        f = (0.5 * float(max(rw, rh))) / math.tan(math.radians(30.0))
    return np.array(
        [[f, 0.0, 0.5 * rw - 0.5], [0.0, f, 0.5 * rh - 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _normals_from_depth_np(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Derive DSINE-convention outward normals (+cross(dP/du, dP/dv), wall=(0,0,+1)) from a 2D depth map."""
    d = np.asarray(depth, dtype=np.float32)
    h, w = d.shape[:2]
    if h < 3 or w < 3:
        out = np.zeros((h, w, 3), dtype=np.float32)
        out[..., 2] = 1.0
        return out
    try:
        import cv2  # type: ignore

        d = cv2.bilateralFilter(d, d=5, sigmaColor=0.15, sigmaSpace=5.0)
    except Exception:
        pass
    xs = (np.arange(w, dtype=np.float32) + 0.5)[None, :]
    ys = (np.arange(h, dtype=np.float32) + 0.5)[:, None]
    fx = max(float(K[0, 0]), 1e-3)
    fy = max(float(K[1, 1]), 1e-3)
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    pts = np.stack([(xs - cx) / fx * d, (ys - cy) / fy * d, d], axis=-1)
    dx = pts[1:-1, 2:, :] - pts[1:-1, :-2, :]
    dy = pts[2:, 1:-1, :] - pts[:-2, 1:-1, :]
    cross = np.cross(dx, dy)
    norm = np.linalg.norm(cross, axis=-1, keepdims=True)
    inner = np.where(norm > 1e-8, cross / np.maximum(norm, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    out = np.zeros((h, w, 3), dtype=np.float32)
    out[..., 2] = 1.0
    out[1:-1, 1:-1, :] = inner
    return out


def _load_dsine_predictor():
    import torch

    if not torch.cuda.is_available():
        return None
    try:
        predictor = torch.hub.load("hugoycj/DSINE-hub", "DSINE", trust_repo=True)
        return predictor
    except Exception as exc:
        print(f"[DSINE] torch.hub DSINE unavailable ({exc}); falling back to DA3 depth-derived normals.")
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sparse-dir", default="")
    parser.add_argument("--da3-depth-dir", default="")
    parser.add_argument("--max-edge", type=int, default=1024)
    args = parser.parse_args()

    images_root = Path(args.images_dir).resolve()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    sparse_dir = Path(args.sparse_dir) if args.sparse_dir else None
    da3_root = Path(args.da3_depth_dir) if args.da3_depth_dir else None

    exts = {".jpg", ".jpeg", ".png"}
    image_paths = sorted(p for p in images_root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    pending: list[tuple[Path, Path, Path]] = []
    for img_path in image_paths:
        rel = img_path.relative_to(images_root)
        out_npy = out_root / rel.with_suffix(".npy")
        if not out_npy.is_file():
            pending.append((img_path, rel, out_npy))

    if not pending:
        print(f"[DSINE] All {len(image_paths)} surface normal maps already cached in {out_root}")
        return

    intrins_map = _load_colmap_intrinsics(sparse_dir)
    predictor = _load_dsine_predictor()

    if predictor is not None:
        import torch

        print(f"[DSINE] Computing calibrated architectural normals for {len(pending)} images via DSINE-hub on CUDA...")
        with torch.inference_mode():
            for idx, (img_path, rel, out_npy) in enumerate(pending, start=1):
                out_npy.parent.mkdir(parents=True, exist_ok=True)
                pil_img = Image.open(img_path).convert("RGB")
                w, h = pil_img.size
                scale = min(1.0, args.max_edge / float(max(w, h)))
                rw = max(32, int(round(w * scale)))
                rh = max(32, int(round(h * scale)))
                pil_small = pil_img.resize((rw, rh), Image.BILINEAR) if scale < 1.0 else pil_img

                K_np = _resolve_K(rel.as_posix(), rw, rh, intrins_map)
                img_np = np.asarray(pil_small, dtype=np.float32) / 255.0
                img_t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(predictor.device)
                K_t = torch.from_numpy(K_np).unsqueeze(0).to(predictor.device)

                # Call infer_tensor directly with K_t.clone() (infer_pil drops intrins; infer_tensor mutates K in-place)
                pred_norm = predictor.infer_tensor(img_t, intrins=K_t.clone())  # [1, 3, H, W]
                n_hw3 = pred_norm[0].permute(1, 2, 0).detach().cpu().float().numpy()
                n_hw3 = np.nan_to_num(n_hw3, nan=0.0, posinf=0.0, neginf=0.0)
                n_len = np.linalg.norm(n_hw3, axis=-1, keepdims=True)
                n_hw3 = np.where(n_len > 1e-6, n_hw3 / np.maximum(n_len, 1e-6), 0.0)
                q_int8 = np.clip(np.round(n_hw3 * 127.0), -127, 127).astype(np.int8)
                np.save(out_npy, q_int8)
                if idx % 100 == 0 or idx == len(pending):
                    print(f"[DSINE] Progress: {idx}/{len(pending)}")
        return

    if da3_root is not None and da3_root.is_dir():
        print(f"[DSINE Fallback] Deriving outward surface normals from DA3 depth maps in {da3_root}...")
        saved = 0
        for idx, (_img_path, rel, out_npy) in enumerate(pending, start=1):
            d_path = da3_root / rel.with_suffix(".npy")
            if not d_path.is_file():
                continue
            out_npy.parent.mkdir(parents=True, exist_ok=True)
            depth = np.load(d_path).astype(np.float32)
            dh, dw = depth.shape[:2]
            K_np = _resolve_K(rel.as_posix(), dw, dh, intrins_map)
            n_hw3 = _normals_from_depth_np(depth, K_np)
            q_int8 = np.clip(np.round(n_hw3 * 127.0), -127, 127).astype(np.int8)
            np.save(out_npy, q_int8)
            saved += 1
            if idx % 200 == 0 or idx == len(pending):
                print(f"[DSINE Fallback] Progress: {idx}/{len(pending)} (saved {saved})")
    else:
        print("[DSINE] Neither CUDA DSINE nor DA3 depth fallback available; skipping normal precompute cleanly.")


if __name__ == "__main__":
    main()
'''


INVERT_NORMALIZE_PLY_SCRIPT = r'''#!/usr/bin/env python3
"""Invert gsplat's parser.transform (Sim(3)) on a trained PLY to restore canonical ENU Z-up coordinates.

Applies exact Sim(3) inverse to:
- positions: x_enu = R_inv @ (x / s) + t_inv
- scales: log_scale_enu = log_scale - log(s)
- rotations (quaternions): q_enu = q(R_inv) * q
- higher-order Spherical Harmonics (f_rest, degrees 1..3): exact real SH basis rotation via
  64-point Fibonacci unit sphere change-of-basis (machine-precision SO(3) Wigner-D without
  Condon-Shortley convention errors).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def _fibonacci_sphere(n: int = 64) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * idx / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = idx * math.pi * (3.0 - math.sqrt(5.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)


def _eval_sh_basis_gsplat(dirs: np.ndarray, degree: int) -> np.ndarray:
    """Real SH basis matching gsplat / 3DGS convention for l=1..degree (excluding l=0)."""
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    cols = []
    if degree >= 1:
        c1 = 0.4886025119029199
        cols.extend([-c1 * y, c1 * z, -c1 * x])
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        cols.extend([
            1.0925484305920792 * xy,
            -1.0925484305920792 * yz,
            0.31539156525252005 * (2.0 * zz - xx - yy),
            -1.0925484305920792 * xz,
            0.5462742152960396 * (xx - yy),
        ])
    if degree >= 3:
        xx, yy, zz = x * x, y * y, z * z
        cols.extend([
            -0.5900435899266435 * y * (3.0 * xx - yy),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4.0 * zz - xx - yy),
            0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            -0.4570457994644658 * x * (4.0 * zz - xx - yy),
            1.445305721320277 * z * (xx - yy),
            -0.5900435899266435 * x * (xx - 3.0 * yy),
        ])
    return np.stack(cols, axis=-1)


def _sh_rotation_matrix(R: np.ndarray, degree: int) -> np.ndarray:
    """Compute exact block-diagonal real SH rotation matrix M such that Y(R^T d) @ c == Y(d) @ (M @ c)."""
    dirs = _fibonacci_sphere(96)
    Y_d = _eval_sh_basis_gsplat(dirs, degree)
    Y_rot = _eval_sh_basis_gsplat(dirs @ R, degree)  # (R^T d)^T = d^T R
    # Solve Y_d @ M = Y_rot -> M = pinv(Y_d) @ Y_rot
    M, *_ = np.linalg.lstsq(Y_d, Y_rot, rcond=None)
    return M.astype(np.float32)


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    out = np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(norms, 1e-12)


def invert_ply(in_ply: Path, out_ply: Path, transform_json: Path | None) -> None:
    if transform_json is None or not transform_json.is_file():
        out_ply.parent.mkdir(parents=True, exist_ok=True)
        out_ply.write_bytes(in_ply.read_bytes())
        print(f"[Casa3D] No normalize_transform.json found; copied {in_ply} -> {out_ply}")
        return

    meta = json.loads(transform_json.read_text(encoding="utf-8"))
    T = np.asarray(meta.get("transform_4x4", np.eye(4).tolist()), dtype=np.float64)
    if np.allclose(T, np.eye(4), atol=1e-7):
        out_ply.parent.mkdir(parents=True, exist_ok=True)
        out_ply.write_bytes(in_ply.read_bytes())
        print(f"[Casa3D] Transform is identity; copied {in_ply} -> {out_ply}")
        return

    T_inv = np.linalg.inv(T)
    A = T_inv[:3, :3]
    t_inv = T_inv[:3, 3]
    col_norms = np.linalg.norm(A, axis=0)
    scale_inv = float(np.mean(col_norms))
    R_inv = A / max(scale_inv, 1e-12)
    # Enforce proper rotation (det=+1) via SVD projection
    U, _, Vt = np.linalg.svd(R_inv)
    R_inv = U @ Vt
    if np.linalg.det(R_inv) < 0:
        U[:, -1] *= -1.0
        R_inv = U @ Vt

    ply = PlyData.read(str(in_ply))
    v = np.array(ply["vertex"].data, copy=True)
    names = v.dtype.names or ()

    # 1. Positions
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float64)
    xyz_enu = (xyz @ (scale_inv * R_inv.T)) + t_inv[None, :]
    v["x"], v["y"], v["z"] = xyz_enu[:, 0].astype(np.float32), xyz_enu[:, 1].astype(np.float32), xyz_enu[:, 2].astype(np.float32)

    # 2. Log-scales
    log_s = math.log(max(scale_inv, 1e-12))
    for k in ("scale_0", "scale_1", "scale_2"):
        if k in names:
            v[k] = (v[k].astype(np.float64) + log_s).astype(np.float32)

    # 3. Quaternions (rot_0..rot_3 in wxyz order)
    if all(k in names for k in ("rot_0", "rot_1", "rot_2", "rot_3")):
        q_in = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=-1).astype(np.float64)
        q_r = _rotmat_to_quat_wxyz(R_inv)
        q_out = _quat_mul_wxyz(q_r, q_in).astype(np.float32)
        v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"] = q_out[:, 0], q_out[:, 1], q_out[:, 2], q_out[:, 3]

    # 4. Higher-order SH coefficients (f_rest_0 .. f_rest_{3*K-1}, channel-major: [R_k, G_k, B_k])
    f_rest_cols = sorted(
        [n for n in names if n.startswith("f_rest_")],
        key=lambda s: int(s.split("_")[-1]),
    )
    n_rest = len(f_rest_cols)
    if n_rest in (9, 24, 45):
        k_per_ch = n_rest // 3
        degree = {3: 1, 8: 2, 15: 3}[k_per_ch]
        M_sh = _sh_rotation_matrix(R_inv, degree)  # (K, K)
        # Apply per RGB channel in chunks to bound peak RAM
        raw_rest = np.stack([v[c] for c in f_rest_cols], axis=-1).astype(np.float32)  # (N, 3*K)
        raw_rest = raw_rest.reshape(-1, 3, k_per_ch)
        rot_rest = np.einsum("ij,ncj->nci", M_sh, raw_rest).reshape(-1, n_rest)
        for idx_c, col in enumerate(f_rest_cols):
            v[col] = rot_rest[:, idx_c]

    out_ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(v, "vertex")], text=False).write(str(out_ply))
    print(f"[Casa3D] Inverted normalize_transform (scale_inv={scale_inv:.5f}) -> ENU Z-up PLY: {out_ply}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-ply", required=True)
    parser.add_argument("--output-ply", required=True)
    parser.add_argument("--transform-json", default=None)
    args = parser.parse_args()
    invert_ply(
        Path(args.input_ply),
        Path(args.output_ply),
        Path(args.transform_json) if args.transform_json else None,
    )


if __name__ == "__main__":
    main()
'''


def _build_camera_group_weights(zone: ZoneConfig) -> dict[str, Any]:
    """Compute Urban-GS modality-balanced sampling + Solar Photometric Core RGB weights metadata."""
    groups: dict[str, dict[str, Any]] = {}
    for src in zone.youtube_sources:
        existing = groups.get(src.camera_group)
        if existing is None or src.weight > existing["weight"]:
            groups[src.camera_group] = {
                "modality": src.modality,
                "weight": float(src.weight),
                "photometric_role": src.photometric_role,
                "rgb_loss_weight": float(src.rgb_loss_weight),
                "source_id": src.id,
            }
    return {
        "zone_id": zone.zone_id,
        "target_drone_sampling_prob": 0.33,
        "solar_photometric_core": bool(zone.pipeline.enable_solar_photometric_core),
        "stills_rgb_loss_weight": 1.45,
        "pano360_rgb_loss_weight": 1.15,
        "camera_groups": groups,
    }


def build_gsplat_command(
    zone: ZoneConfig,
    workdir: Path,
    *,
    trainer_script: str | None = None,
    data_factor: int = 1,
    steps_override: int | None = None,
    save_steps: list[int] | None = None,
    resume_ckpt: Path | None = None,
    use_patched_trainer: bool = True,
) -> list[str]:
    """Assemble the exact gsplat@main (v1.6+) CLI command shared 1:1 between cli_preview and train_3dgut.sh."""
    p = zone.pipeline
    colmap_dataset = workdir / "03_poses"
    out_dir = workdir / "04_splats"
    steps = int(steps_override if steps_override is not None else p.gsplat_steps)
    save_steps_vals = [str(int(s)) for s in save_steps] if save_steps else [str(steps)]
    refine_stop = max(1000, int(round(steps * 0.8333)))
    finisher_start = max(1000, int(round(p.gsplat_steps * p.finisher_start_frac)))
    script_path = trainer_script or str(out_dir / "trainer_casa3d" / "simple_trainer_casa3d.py")

    # Explicit max_steps + save_steps + ply_steps + strategy.refine-stop-iter with steps_scaler=1.0
    # avoids gsplat's double-scaling trap (passing --steps_scaler alongside --max_steps multiplies max_steps!).
    cmd = [
        "python3",
        script_path,
        p.gsplat_strategy,
        "--data_dir",
        str(colmap_dataset),
        "--data_factor",
        str(data_factor),
        "--result_dir",
        str(out_dir),
        "--max_steps",
        str(steps),
        "--save_steps",
        *save_steps_vals,
        "--ply_steps",
        str(steps),
        "--eval_steps",
        "-1",
        "--strategy.cap-max",
        str(p.gsplat_max_splats),
        "--strategy.refine-stop-iter",
        str(refine_stop),
        "--disable_viewer",
        "--disable_video",
        "--sh_fp16",
        "--visible_adam",
        "--save_ply",
    ]

    if p.enable_3dgut:
        # NVIDIA 3DGUT (Unscented Transform + 3D Gaussian response evaluation).
        # Note: gsplat@main forbids --packed (Rendering.cpp:349) and --antialiased (rendering.py:170)
        # with --with_eval3d/--with_ut, and has 0 viewmat gradients in eval3d (gsplat#1093).
        cmd.extend(["--no-packed", "--with_ut", "--with_eval3d"])
    else:
        # Pre-undistorted COLMAP pinhole mode: unlocks --packed, Mip-Splatting --antialiased, and --pose_opt
        cmd.extend(["--packed", "--antialiased", "--pose_opt", "--pose_opt_lr", "1e-5"])

    if p.enable_ppisp:
        # CVPR 2026 NVIDIA PPISP (replaces removed --use_bilateral_grid in gsplat@main).
        # --no-ppisp-use-controller prevents freezing Gaussians from step 25k..45k when exporting PLY/SPZ!
        cmd.extend(["--post_processing", "ppisp", "--no-ppisp-use-controller"])

    if p.enable_sky_alpha_loss:
        cmd.append("--random_bkgd")
        if use_patched_trainer:
            cmd.extend(["--sky_alpha_lambda", "0.05"])

    if p.enable_da3_depth and use_patched_trainer:
        cmd.extend([
            "--da3_depth_dir",
            str(out_dir / "da3_depths"),
            "--da3_depth_lambda",
            "0.05",
        ])
    elif p.enable_depth_loss:
        cmd.extend(["--depth_loss", "--depth_lambda", "1e-2"])

    if p.enable_normal_prior and p.normal_loss_lambda > 0.0 and use_patched_trainer:
        cmd.extend([
            "--normal_dir",
            str(out_dir / "normal_maps"),
            "--normal_loss_lambda",
            f"{p.normal_loss_lambda:.4f}",
            "--normal_start_step",
            str(int(p.normal_start_step)),
        ])

    if use_patched_trainer:
        cmd.extend([
            "--frame_weights_json",
            str(out_dir / "camera_group_weights.json"),
            "--save_normalize_transform",
            str(out_dir / "normalize_transform.json"),
        ])
        if p.enable_solar_photometric_core:
            cmd.append("--solar_photometric_core")
        if p.enable_lpips_edge_finisher:
            cmd.extend([
                "--lpips_loss_lambda",
                f"{p.lpips_loss_lambda:.4f}",
                "--edge_loss_lambda",
                f"{p.edge_loss_lambda:.4f}",
                "--finisher_start_step",
                str(finisher_start),
                "--lpips_patch_size",
                "512",
            ])
        if resume_ckpt is not None:
            cmd.extend(["--resume_ckpt", str(resume_ckpt)])

    return cmd


def _format_shell_cmd(cmd: list[str]) -> str:
    quoted = [shlex.quote(arg) for arg in cmd]
    if len(quoted) <= 3:
        return " ".join(quoted)
    lines = [" ".join(quoted[:3]) + " \\"]
    i = 3
    while i < len(quoted):
        if i + 1 < len(quoted) and quoted[i].startswith("--") and not quoted[i + 1].startswith("--"):
            lines.append(f"  {quoted[i]} {quoted[i + 1]} \\")
            i += 2
        else:
            lines.append(f"  {quoted[i]} \\")
            i += 1
    lines[-1] = lines[-1].rstrip(" \\")
    return "\n".join(lines)


def _build_3dgrut_script(zone: ZoneConfig, workdir: Path, out_dir: Path) -> str:
    """Build ready-to-run nv-tlabs/3dgrut v2.0.0 RT-core glass-reflection launch script."""
    poses_dir = workdir / "03_poses"
    rt_out = out_dir / "3dgrut"
    grut_dataset = out_dir / "3dgrut_dataset"
    enu_ply_path = out_dir / f"{zone.zone_id}_enu_z_up.ply"
    return f"""#!/usr/bin/env bash
set -euo pipefail

# Casa3D Stage 4B — NVIDIA 3DGRUT v2.0.0 (RT-Core Glass Reflections + Neural Harmonic Textures + PPISP)
# Requires an RT-core GPU (GCP g4-standard-48 RTX PRO 6000 96GB, L40S 48GB, RTX 4090/5090).
# Modes:
#   3DGRUT_CONFIG=apps/colmap_3dgut_mcmc_nht.yaml  (default: Neural Harmonic Textures — crisp glass speculars)
#   3DGRUT_CONFIG=apps/colmap_3dgrt_mcmc.yaml      (hybrid OptiX ray tracing — secondary reflections)

THREEDGRUT_REPO="${{THREEDGRUT_REPO:-/opt/3dgrut}}"
THREEDGRUT_CONFIG="${{THREEDGRUT_CONFIG:-apps/colmap_3dgut_mcmc_nht.yaml}}"
POSES_DIR="{poses_dir}"
RESTORED_IMAGES="{workdir / '03b_restored_images' / 'images'}"
RAW_INGEST_IMAGES="{workdir / '01_ingest' / 'images'}"
if [ -d "$RESTORED_IMAGES" ] && [ -n "$(find "$RESTORED_IMAGES" -type f \\( -name '*.jpg' -o -name '*.jpeg' -o -name '*.png' \\) | head -n 1)" ]; then
  SRC_IMAGES="$RESTORED_IMAGES"
  echo "[3DGRUT] Using Stage 3.5 SeedVR2 temporally restored 4K images: $SRC_IMAGES"
else
  SRC_IMAGES="$RAW_INGEST_IMAGES"
fi
DYN_MASKS="{workdir / '02_masks' / 'dynamic_masks'}"
GRUT_DATA="{grut_dataset}"
RT_OUT="{rt_out}"
ENU_PLY="{enu_ply_path}"

if [ ! -f "$THREEDGRUT_REPO/train.py" ]; then
  echo "ERROR: nv-tlabs/3dgrut not found at $THREEDGRUT_REPO. Clone https://github.com/nv-tlabs/3dgrut first."
  exit 1
fi

# Build an isolated symlinked COLMAP mirror (04_splats/3dgrut_dataset/{{sparse,images}}) so co-located
# <image_stem>_mask.png symlinks NEVER mutate 01_ingest/images or 03b_restored_images/images.
rm -rf "$GRUT_DATA"
mkdir -p "$GRUT_DATA/images"
ln -sfn "$POSES_DIR/sparse" "$GRUT_DATA/sparse"

python3 - "$SRC_IMAGES" "$DYN_MASKS" "$GRUT_DATA/images" <<'PY'
import os, sys
from pathlib import Path

img_root = Path(sys.argv[1]).resolve()
mask_root = Path(sys.argv[2]).resolve()
dst_root = Path(sys.argv[3]).resolve()
img_count = 0
mask_count = 0

for img in sorted(img_root.rglob("*")):
    if not img.is_file() or img.suffix.lower() not in {{".jpg", ".jpeg", ".png"}} or img.name.endswith("_mask.png"):
        continue
    rel = img.relative_to(img_root)
    dst_img = dst_root / rel
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(img, dst_img)
    img_count += 1

    if mask_root.is_dir():
        cands = [
            mask_root / rel.parent / f"{{rel.stem}}_mask.png",
            mask_root / rel.parent / f"{{rel.name}}.png",
            mask_root / rel.with_suffix(".png"),
        ]
        for c in cands:
            if c.is_file():
                os.symlink(c, dst_img.with_name(f"{{dst_img.stem}}_mask.png"))
                mask_count += 1
                break

print(f"[3DGRUT] Built isolated mirror at {{dst_root}} ({{img_count}} images, {{mask_count}} co-located *_mask.png).")
PY

python3 "$THREEDGRUT_REPO/train.py" \\
  --config-name "$THREEDGRUT_CONFIG" \\
  path="$GRUT_DATA" \\
  out_dir="$RT_OUT" \\
  experiment_name="{zone.zone_id}" \\
  dataset.downsample_factor=1 \\
  n_iterations={zone.pipeline.gsplat_steps} \\
  post_processing.method=ppisp \\
  optimizer.type=selective_adam \\
  export_ply.enabled=true

# Sync newest exported 3DGRUT PLY (trained directly in ENU Z-up COLMAP space) to canonical latest_splat.json path
EXPORTED_PLY="$(find "$RT_OUT" -type f -name '*.ply' -printf '%T@ %p\\n' 2>/dev/null | sort -nr | head -n1 | cut -d' ' -f2- || true)"
if [ -n "$EXPORTED_PLY" ] && [ -f "$EXPORTED_PLY" ]; then
  ln -sfn "$EXPORTED_PLY" "$ENU_PLY"
  echo "[3DGRUT] Linked canonical ENU Z-up PLY: $ENU_PLY -> $EXPORTED_PLY"
else
  echo "ERROR: 3DGRUT finished without producing an exported .ply under $RT_OUT" >&2
  exit 1
fi
"""


def run_train_3dgut(
    zone: ZoneConfig,
    workdir: Path,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Generate patched gsplat 3DGUT/PPISP/DA3/DSINE-Normals/Solar-Core/LPIPS-Edge training scripts + 3DGRUT RT script."""
    p = zone.pipeline
    out_dir = workdir / "04_splats"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write real helper scripts & modality + Solar Core weights consumed during GPU execution
    patch_script = out_dir / "patch_gsplat_casa3d.py"
    patch_script.write_text(PATCH_GSPLAT_SCRIPT, encoding="utf-8")
    patch_script.chmod(0o755)

    da3_script = out_dir / "precompute_da3_depths.py"
    da3_script.write_text(PRECOMPUTE_DA3_SCRIPT, encoding="utf-8")
    da3_script.chmod(0o755)

    normal_script = out_dir / "precompute_normals.py"
    normal_script.write_text(PRECOMPUTE_NORMALS_SCRIPT, encoding="utf-8")
    normal_script.chmod(0o755)

    invert_script = out_dir / "invert_normalize_ply.py"
    invert_script.write_text(INVERT_NORMALIZE_PLY_SCRIPT, encoding="utf-8")
    invert_script.chmod(0o755)

    weights_path = out_dir / "camera_group_weights.json"
    weights_path.write_text(
        json.dumps(_build_camera_group_weights(zone), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Off-by-one fix: gsplat simple_trainer.py saves at 0-indexed step == max_steps - 1
    final_step_idx = p.gsplat_steps - 1
    raw_ply_path = out_dir / "ply" / f"point_cloud_{final_step_idx}.ply"
    final_ckpt_path = out_dir / "ckpts" / f"ckpt_{final_step_idx}_rank0.pt"
    enu_ply_path = out_dir / f"{zone.zone_id}_enu_z_up.ply"
    norm_tf_path = out_dir / "normalize_transform.json"
    latest_splat_path = out_dir / "latest_splat.json"

    # Build exact command(s) — zero drift between cli_preview and train_3dgut.sh
    use_ctf = bool(p.coarse_to_fine and p.max_image_width_px >= 3000 and p.gsplat_steps >= 15_000)
    coarse_steps = max(5_000, int(round(p.gsplat_steps / 3.0)))
    coarse_ckpt = out_dir / "ckpts" / f"ckpt_{coarse_steps - 1}_rank0.pt"

    # Spot-resilient checkpoints every 5,000 steps during long Stage 4B / single-pass 4K training
    fine_save_steps = sorted(
        {s for s in range(coarse_steps + 5_000, p.gsplat_steps, 5_000)} | {p.gsplat_steps}
    )
    single_save_steps = sorted(
        {s for s in range(10_000, p.gsplat_steps, 5_000)} | {p.gsplat_steps}
    )

    fine_cmd = build_gsplat_command(
        zone,
        workdir,
        data_factor=1,
        steps_override=p.gsplat_steps,
        save_steps=fine_save_steps,
        resume_ckpt=coarse_ckpt if use_ctf else None,
        use_patched_trainer=True,
    )
    fine_cmd_dynamic = build_gsplat_command(
        zone,
        workdir,
        data_factor=1,
        steps_override=p.gsplat_steps,
        save_steps=fine_save_steps,
        resume_ckpt=None,
        use_patched_trainer=True,
    )
    single_pass_cmd = build_gsplat_command(
        zone,
        workdir,
        data_factor=1,
        steps_override=p.gsplat_steps,
        save_steps=single_save_steps,
        resume_ckpt=None,
        use_patched_trainer=True,
    )
    coarse_cmd = build_gsplat_command(
        zone,
        workdir,
        data_factor=2,
        steps_override=coarse_steps,
        save_steps=[coarse_steps],
        resume_ckpt=None,
        use_patched_trainer=True,
    )

    da3_block = ""
    if p.enable_da3_depth:
        da3_block = f"""
# 2) Precompute dense metric depth via Depth Anything 3 (DA3Metric-Large)
python3 "{da3_script}" \\
  --images-dir "{workdir / '03_poses' / 'images'}" \\
  --out-dir "{out_dir / 'da3_depths'}"
"""

    normal_block = ""
    if p.enable_normal_prior and p.normal_loss_lambda > 0.0:
        normal_block = f"""
# 2b) Precompute dense calibrated architectural surface normals via DSINE (with DA3 fallback)
python3 "{normal_script}" \\
  --images-dir "{workdir / '03_poses' / 'images'}" \\
  --out-dir "{out_dir / 'normal_maps'}" \\
  --sparse-dir "{workdir / '03_poses' / 'sparse' / '0'}" \\
  --da3-depth-dir "{out_dir / 'da3_depths'}"
"""

    if use_ctf:
        train_block = f"""# 3) Coarse-to-Fine 3DGS Training (1080p global geometry lock -> 4K native + LPIPS/Sobel Edge Finisher)
COARSE_TO_FINE="${{COARSE_TO_FINE:-1}}"
if [ "$COARSE_TO_FINE" = "1" ]; then
  if [ ! -f "{coarse_ckpt}" ]; then
    echo ">>> [Stage 4A] Coarse pass: {coarse_steps} steps @ data_factor=2"
{_format_shell_cmd(coarse_cmd)}
  else
    echo ">>> [Stage 4A] Coarse checkpoint already cached ({coarse_ckpt}); skipping to Stage 4B"
  fi
  if [ -f "{raw_ply_path}" ] && [ -f "{final_ckpt_path}" ]; then
    echo ">>> [Stage 4B] Final checkpoint & PLY already cached ({raw_ply_path}); skipping training"
  else
    FINE_RESUME_CKPT="$(python3 - "{out_dir / 'ckpts'}" "{coarse_ckpt}" "{coarse_steps - 1}" "{final_step_idx}" <<'PY'
import re, sys, zipfile
from pathlib import Path
ckpts_dir, fallback, min_step, max_step = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
candidates = []
if ckpts_dir.is_dir():
    for p in ckpts_dir.glob("ckpt_*_rank0.pt"):
        m = re.match(r"ckpt_(\\d+)_rank0\\.pt$", p.name)
        if m:
            step = int(m.group(1))
            if min_step <= step < max_step:
                candidates.append((step, p))
for step, p in sorted(candidates, reverse=True):
    try:
        if p.stat().st_size > 10_000_000:
            with zipfile.ZipFile(p, "r") as zf:
                if zf.namelist():
                    print(str(p))
                    raise SystemExit(0)
    except Exception:
        continue
print(fallback)
PY
)"
    echo ">>> [Stage 4B] Fine pass: resuming from $FINE_RESUME_CKPT to {p.gsplat_steps} steps @ data_factor=1 (4K native + Finisher)"
{_format_shell_cmd(fine_cmd_dynamic)} \\
  --resume_ckpt "$FINE_RESUME_CKPT"
  fi
else
  echo ">>> [Stage 4] Single-pass 4K native: {p.gsplat_steps} steps"
{_format_shell_cmd(single_pass_cmd)}
fi"""
    else:
        train_block = f"""# 3) Single-pass 3DGS Training ({p.gsplat_steps} steps @ data_factor=1)
{_format_shell_cmd(single_pass_cmd)}"""

    launch_script = out_dir / "train_3dgut.sh"
    script_body = f"""#!/usr/bin/env bash
set -euo pipefail

# Casa3D Stage 4 (v1.2.0 ONLINE-MAX) — gsplat v1.6+ / MCMC / PPISP / DA3 / DSINE Normals / Solar Core / LPIPS+Edge Finisher
GSPLAT_EXAMPLES="${{GSPLAT_EXAMPLES:-/opt/gsplat/examples}}"
PATCHED_DIR="{out_dir / 'trainer_casa3d'}"
export PYTHONPATH="$PATCHED_DIR:$GSPLAT_EXAMPLES:${{PYTHONPATH:-}}"

# 0) Link training images (prefer Stage 3.5 SeedVR2 temporally restored 4K frames when available) + Stage 2 masks
RESTORED_IMAGES="{workdir / '03b_restored_images' / 'images'}"
RAW_INGEST_IMAGES="{workdir / '01_ingest' / 'images'}"
if [ -d "$RESTORED_IMAGES" ] && [ -n "$(find "$RESTORED_IMAGES" -type f \\( -name '*.jpg' -o -name '*.jpeg' -o -name '*.png' \\) | head -n 1)" ]; then
  TRAIN_IMAGES="$RESTORED_IMAGES"
  echo ">>> [Stage 4] Using Stage 3.5 SeedVR2 restored 4K images: $TRAIN_IMAGES (SfM poses locked on untouched originals)"
else
  TRAIN_IMAGES="$RAW_INGEST_IMAGES"
  echo ">>> [Stage 4] Using Stage 1 curated images: $TRAIN_IMAGES"
fi
PREV_TARGET="$(readlink -f "{workdir / '03_poses' / 'images'}" 2>/dev/null || true)"
NEW_TARGET="$(readlink -f "$TRAIN_IMAGES" 2>/dev/null || echo "$TRAIN_IMAGES")"
if [ -n "$PREV_TARGET" ] && [ "$PREV_TARGET" != "$NEW_TARGET" ]; then
  echo ">>> [Stage 4] Image source changed ($PREV_TARGET -> $NEW_TARGET); clearing stale images_2/images_4 cache"
  rm -rf "{workdir / '03_poses' / 'images_2'}" "{workdir / '03_poses' / 'images_4'}"
fi
ln -sfn "$NEW_TARGET" "{workdir / '03_poses' / 'images'}"
if [ -d "{workdir / '02_masks' / 'dynamic_masks'}" ]; then
  ln -sfn "$(readlink -f "{workdir / '02_masks' / 'dynamic_masks'}")" "{workdir / '03_poses' / 'dynamic_masks'}"
elif [ -d "{workdir / '02_masks' / 'masks'}" ]; then
  ln -sfn "$(readlink -f "{workdir / '02_masks' / 'masks'}")" "{workdir / '03_poses' / 'dynamic_masks'}"
fi
if [ -d "{workdir / '02_masks' / 'sky_masks'}" ]; then
  ln -sfn "$(readlink -f "{workdir / '02_masks' / 'sky_masks'}")" "{workdir / '03_poses' / 'sky_masks'}"
fi

# 1) Generate Casa3D-patched gsplat trainer (masks + DA3 + DSINE Normals + Solar Core + LPIPS/Sobel + Urban-GS + transform)
python3 "{patch_script}" --gsplat-examples "$GSPLAT_EXAMPLES" --out-dir "$PATCHED_DIR"
{da3_block}{normal_block}
{train_block}

# 4) Invert parser.transform back to canonical Casablanca ENU Z-up PLY (positions + scales + quats + Wigner-D SH)
if [ -f "{raw_ply_path}" ]; then
  python3 "{invert_script}" \\
    --input-ply "{raw_ply_path}" \\
    --output-ply "{enu_ply_path}" \\
    --transform-json "{norm_tf_path}"
else
  echo "ERROR: Expected gsplat output PLY not found at {raw_ply_path}" >&2
  exit 1
fi
"""
    launch_script.write_text(script_body, encoding="utf-8")
    launch_script.chmod(0o755)

    # Ready-to-run nv-tlabs/3dgrut v2.0.0 RT-core glass-reflection script
    rt_script = out_dir / "train_3dgrut_rt.sh"
    rt_script.write_text(_build_3dgrut_script(zone, workdir, out_dir), encoding="utf-8")
    rt_script.chmod(0o755)

    # Write Stage 4 -> Stage 5/6 contract pointer
    latest_splat_payload = {
        "zone_id": zone.zone_id,
        "ply_path": str(enu_ply_path),
        "raw_normalized_ply_path": str(raw_ply_path),
        "checkpoint_path": str(final_ckpt_path),
        "coordinate_frame": "enu_z_up",
        "normalize_transform": str(norm_tf_path),
        "steps": p.gsplat_steps,
        "final_step_index": final_step_idx,
        "trainer_backend": p.trainer_backend,
        "with_ut": bool(p.enable_3dgut),
        "with_eval3d": bool(p.enable_3dgut),
    }
    latest_splat_path.write_text(
        json.dumps(latest_splat_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    active_script = rt_script if p.trainer_backend in {"3dgrut", "3dgrt"} else launch_script
    executed = False
    if not dry_run:
        subprocess.run(["bash", str(active_script)], check=True)
        executed = True

    report = {
        "stage": "s04_train_3dgut",
        "zone_id": zone.zone_id,
        "dry_run": dry_run,
        "executed_training": executed,
        "trainer_backend": p.trainer_backend,
        "strategy": p.gsplat_strategy,
        "max_splats": p.gsplat_max_splats,
        "steps": p.gsplat_steps,
        "coarse_to_fine": use_ctf,
        "features": {
            "nvidia_3dgut": p.enable_3dgut,
            "ppisp_appearance_harmonization": p.enable_ppisp,
            "ppisp_controller_disabled_for_ply": p.enable_ppisp,
            "da3_dense_depth_supervision": p.enable_da3_depth,
            "dsine_surface_normal_supervision": bool(p.enable_normal_prior and p.normal_loss_lambda > 0.0),
            "sky_alpha_zero_loss": p.enable_sky_alpha_loss,
            "solar_photometric_core": p.enable_solar_photometric_core,
            "late_stage_lpips_edge_finisher": p.enable_lpips_edge_finisher,
            "seedvr2_restored_images_preferred": p.enable_seedvr2_restore,
            "urban_gs_modality_balanced_sampling": True,
            "pose_refinement": not p.enable_3dgut,
            "antialiased_pinhole": not p.enable_3dgut,
        },
        "launch_script": str(launch_script),
        "rt_3dgrut_script": str(rt_script),
        "patch_script": str(patch_script),
        "da3_script": str(da3_script),
        "normal_script": str(normal_script),
        "invert_script": str(invert_script),
        "latest_splat_manifest": str(latest_splat_path),
        "cli_preview": " ".join(fine_cmd if use_ctf else single_pass_cmd),
        "expected_raw_ply": str(raw_ply_path),
        "expected_ply": str(enu_ply_path),
        "expected_checkpoint": str(final_ckpt_path),
    }
    (out_dir / "train_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
