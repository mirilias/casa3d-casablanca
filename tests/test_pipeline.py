"""Comprehensive automated tests for Casa3D v1.0.0 HYPER-REAL Casablanca 3DGS pipeline."""

from __future__ import annotations

import contextlib
import io
import json
import math
import py_compile
import re
import struct
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

import casa3d
from casa3d.cli import _apply_quality_override, main as cli_main
from casa3d.config import list_zones, load_zone_config
from casa3d.estimator import GPU_PROFILES, estimate_build
from casa3d.geo import (
    Sim3Transform,
    apply_sim3_to_colmap_sparse,
    enu_to_ecef_matrix_column_major,
    estimate_sim3_ransac,
    estimate_sim3_umeyama,
    wgs84_to_enu,
)
from casa3d.stages.s01_video_ingest import (
    PANO360_VIEW_SPECS,
    build_flickr_cc_query_url,
    build_kartaview_v2_pano_query_url,
    build_kartaview_v2_query_url,
    build_mapillary_v4_pano_query_url,
    build_mapillary_v4_query_url,
    build_panoramax_stac_query_url,
    build_wikimedia_geosearch_url,
    compute_image_metrics,
    reproject_equirect_to_pinhole_views,
    run_video_ingest,
    score_and_select_frames,
)
from casa3d.stages.s02_dynamic_mask import run_dynamic_mask
from casa3d.stages.s03_pose_align import run_pose_align
from casa3d.stages.s03b_seedvr2_restore import (
    blend_images_conservative,
    normalize_seedvr2_batch_size,
    run_seedvr2_restore,
)
from casa3d.stages.s04_train_3dgut import build_gsplat_command, run_train_3dgut
from casa3d.stages.s05_difix_refine import generate_novel_refinement_cameras, run_difix_refine
from casa3d.stages.s06_export_tiles import resolve_input_ply, run_export_tiles

REPO_ROOT = Path(__file__).resolve().parent.parent


def _draw_sharp_facade(path: Path, shift_x: int = 0) -> None:
    """Create a crisp high-contrast synthetic architectural frame."""
    im = Image.new("RGB", (320, 180), (160, 170, 180))
    draw = ImageDraw.Draw(im)
    for x in range(shift_x, 320, 12):
        draw.rectangle([x, 10, x + 5, 170], fill=(25, 30, 35))
    for y in range(0, 180, 14):
        draw.line([(0, y), (320, y)], fill=(235, 235, 235), width=2)
    im.save(path)


def _qvec_to_rotmat(q: tuple[float, float, float, float]) -> list[list[float]]:
    qw, qx, qy, qz = q
    return [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
    ]


def _camera_center_from_colmap(
    q: tuple[float, float, float, float],
    t: tuple[float, float, float],
) -> tuple[float, float, float]:
    r = _qvec_to_rotmat(q)
    return (
        -(r[0][0] * t[0] + r[1][0] * t[1] + r[2][0] * t[2]),
        -(r[0][1] * t[0] + r[1][1] * t[1] + r[2][1] * t[2]),
        -(r[0][2] * t[0] + r[1][2] * t[1] + r[2][2] * t[2]),
    )


class TestCasa3DPipeline(unittest.TestCase):
    def test_version_and_curated_casablanca_zones(self) -> None:
        self.assertEqual(casa3d.__version__, "1.2.0")

        zones = list_zones()
        ids = {z.zone_id for z in zones}
        self.assertIn("twin_center_massira", ids)
        self.assertIn("casa_anfa_cfc", ids)

        twin = load_zone_config("twin_center_massira")
        # 21 coherent post-renovation 2025-2026 sources (5 Solar Hero Core + 3 Drone Core + 13 Support)
        self.assertEqual(len(twin.youtube_sources), 21)
        modalities = {s.modality for s in twin.youtube_sources}
        self.assertTrue({"walking", "driving", "drone"}.issubset(modalities))
        hero_sources = [s for s in twin.youtube_sources if s.photometric_role == "hero_core"]
        drone_sources = [s for s in twin.youtube_sources if s.photometric_role == "drone_core"]
        support_sources = [s for s in twin.youtube_sources if s.photometric_role == "support"]
        self.assertEqual(len(hero_sources), 5)
        self.assertEqual(len(drone_sources), 3)
        self.assertEqual(len(support_sources), 13)
        self.assertTrue(all(s.rgb_loss_weight >= 1.3 for s in hero_sources))
        self.assertTrue(all(s.rgb_loss_weight <= 0.5 for s in support_sources))
        self.assertEqual(twin.pipeline.quality_profile, "ultra")
        self.assertEqual(twin.pipeline.max_image_width_px, 3840)
        self.assertEqual(twin.pipeline.gsplat_max_splats, 6_500_000)
        self.assertEqual(twin.pipeline.gsplat_steps, 45_000)
        self.assertEqual(twin.pipeline.difix_passes, 3)
        self.assertEqual(twin.pipeline.difix_novel_views, 96)
        self.assertTrue(twin.pipeline.enable_kartaview_stills)
        self.assertTrue(twin.pipeline.enable_panoramax_stills)
        self.assertTrue(twin.pipeline.enable_flickr_stills)
        self.assertTrue(twin.pipeline.enable_pano360_reproject)
        self.assertTrue(twin.pipeline.enable_normal_prior)
        self.assertTrue(twin.pipeline.enable_seedvr2_restore)
        self.assertTrue(twin.pipeline.enable_solar_photometric_core)
        self.assertTrue(twin.pipeline.enable_lpips_edge_finisher)
        self.assertTrue(twin.pipeline.enable_360_difix_sweeps)
        self.assertTrue(twin.pipeline.enable_cosmos_fixer_final_pass)

        cfc = load_zone_config("casa_anfa_cfc")
        self.assertIn("drone", {s.modality for s in cfc.youtube_sources})
        self.assertIn("walking", {s.modality for s in cfc.youtube_sources})

        for z in (twin, cfc):
            prompts_lower = {p.strip().lower() for p in z.pipeline.dynamic_mask_prompts}
            self.assertNotIn("windshield", prompts_lower)
            self.assertNotIn("sky", prompts_lower)
            self.assertEqual(z.pipeline.sfm_backend, "colmap_global")
            self.assertEqual(z.pipeline.feature_matcher, "hloc_aliked_lightglue")
            self.assertEqual(z.pipeline.trainer_backend, "gsplat")
            self.assertTrue(z.pipeline.enable_da3_depth)
            self.assertTrue(z.pipeline.enable_normal_prior)
            self.assertTrue(z.pipeline.enable_panoramax_stills)
            self.assertTrue(z.pipeline.enable_pano360_reproject)
            self.assertTrue(z.pipeline.enable_sky_alpha_loss)
            self.assertTrue(z.pipeline.coarse_to_fine)
            self.assertTrue(z.pipeline.enable_kartaview_stills)
            self.assertTrue(z.pipeline.enable_solar_photometric_core)
            self.assertTrue(z.pipeline.enable_lpips_edge_finisher)
            self.assertTrue(z.pipeline.enable_360_difix_sweeps)

    def test_wgs84_enu_distances_casablanca(self) -> None:
        twin = load_zone_config("twin_center_massira")
        tw = next(lm for lm in twin.landmarks if lm.id == "twin_center_west")
        te = next(lm for lm in twin.landmarks if lm.id == "twin_center_east")
        e1, n1, _ = wgs84_to_enu(tw.lat, tw.lon, twin.origin_wgs84.alt, twin.origin_wgs84)
        e2, n2, _ = wgs84_to_enu(te.lat, te.lon, twin.origin_wgs84.alt, twin.origin_wgs84)
        dist = math.hypot(e2 - e1, n2 - n1)
        # Twin Center towers are ~45-60m apart center-to-center
        self.assertGreater(dist, 35.0)
        self.assertLess(dist, 80.0)

        # Verify Cesium 4x4 ENU->ECEF rotation columns are unit length and mutually orthogonal
        mat = enu_to_ecef_matrix_column_major(twin.origin_wgs84)
        self.assertEqual(len(mat), 16)
        c0 = mat[0:3]
        c1 = mat[4:7]
        c2 = mat[8:11]
        for c in (c0, c1, c2):
            self.assertAlmostEqual(math.sqrt(sum(v * v for v in c)), 1.0, places=6)
        self.assertAlmostEqual(sum(a * b for a, b in zip(c0, c1)), 0.0, places=6)
        self.assertAlmostEqual(sum(a * b for a, b in zip(c1, c2)), 0.0, places=6)

    def test_sim3_umeyama_and_ransac_recovery(self) -> None:
        # Known transform: scale=2.75, 90 deg rotation around Z, translation=(12.5, -40.0, 5.2)
        src = [
            (1.0, 0.0, 0.0),
            (0.0, 2.0, 1.0),
            (-1.5, 1.0, 3.0),
            (2.0, -1.0, 2.5),
            (0.5, 0.5, -1.0),
        ]
        scale_true = 2.75
        tx, ty, tz = 12.5, -40.0, 5.2
        dst = [
            (scale_true * (-y) + tx, scale_true * x + ty, scale_true * z + tz)
            for (x, y, z) in src
        ]
        tf = estimate_sim3_umeyama(src, dst)
        self.assertAlmostEqual(tf.scale, scale_true, places=5)
        self.assertLess(tf.rmse_m, 1e-5)
        for sp, dp in zip(src, dst):
            pred = tf.apply(sp)
            for a, b in zip(pred, dp):
                self.assertAlmostEqual(a, b, places=4)

        # Inject a gross 200m outlier and verify RANSAC rejects it
        src_noisy = src + [(3.0, -2.0, 1.5)]
        dst_noisy = dst + [(500.0, -400.0, 200.0)]
        tf_r, inliers = estimate_sim3_ransac(src_noisy, dst_noisy, inlier_threshold_m=1.0)
        self.assertEqual(len(inliers), len(src))
        self.assertAlmostEqual(tf_r.scale, scale_true, places=4)
        self.assertLess(tf_r.rmse_m, 1e-3)

    def test_sharpness_scoring_rejects_blur_keeps_crisp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cam_dir = Path(tmp) / "cam_walk"
            cam_dir.mkdir(parents=True)

            blur = Image.new("RGB", (320, 180), (128, 128, 128))
            blur_path = cam_dir / "blur.jpg"
            blur.save(blur_path)

            sharp_path = cam_dir / "sharp.jpg"
            _draw_sharp_facade(sharp_path)

            s_blur, _, _ = compute_image_metrics(blur_path)
            s_sharp, _, _ = compute_image_metrics(sharp_path)
            self.assertGreater(s_sharp, s_blur * 10.0 + 50.0)

            results = score_and_select_frames(Path(tmp), min_sharpness=40.0, max_frames=10)
            by_name = {Path(r.path).name: r for r in results}
            self.assertFalse(by_name["blur.jpg"].keep)
            self.assertTrue(by_name["sharp.jpg"].keep)

    def test_stage1_hdr_sdr_mapillary_and_static_redlight_dedup(self) -> None:
        twin = load_zone_config("twin_center_massira")

        mly_url = build_mapillary_v4_query_url(twin)
        self.assertIn("graph.mapillary.com/images", mly_url)
        self.assertIn("is_pano=false", mly_url)
        self.assertIn("min_megapixels=4.0", mly_url)
        self.assertIn("altitude", mly_url)
        self.assertIn("sequence", mly_url)

        wm_url = build_wikimedia_geosearch_url(twin)
        self.assertIn("commons.wikimedia.org/w/api.php", wm_url)
        self.assertIn("geosearch", wm_url)

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "s1_run"
            fake_cookies = Path(tmp) / "yt_cookies.txt"
            fake_cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

            # Seed red-light static duplicate frames (frame_0001 == frame_0002) + moved frame_0003
            drive_dir = work / "01_ingest" / "frames_raw" / "cam_drive_massira_2025"
            drive_dir.mkdir(parents=True)
            _draw_sharp_facade(drive_dir / "frame_0001.jpg", shift_x=0)
            _draw_sharp_facade(drive_dir / "frame_0002.jpg", shift_x=0)
            # Frame 3 has a distinct bright urban pattern -> high MAD -> kept
            im3 = Image.new("RGB", (320, 180), (40, 50, 60))
            d3 = ImageDraw.Draw(im3)
            for y in range(0, 180, 10):
                d3.rectangle([20, y, 300, y + 4], fill=(220, 210, 200))
            im3.save(drive_dir / "frame_0003.jpg")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "ingest",
                        "--zone",
                        "twin_center_massira",
                        "--workdir",
                        str(work),
                        "--cookies",
                        str(fake_cookies),
                    ]
                )
            self.assertEqual(rc, 0)

            script_path = work / "01_ingest" / "harvest_4k.sh"
            script = script_path.read_text(encoding="utf-8")
            # HDR SDR-preference + ffprobe tonemapping + %(ext)s + no --force-keyframes-at-cuts
            self.assertIn("dynamic_range=SDR", script)
            self.assertIn("ffprobe", script)
            self.assertIn("color_transfer", script)
            self.assertIn("smpte2084", script)
            self.assertIn("arib-std-b67", script)
            self.assertIn("zscale=t=linear", script)
            self.assertIn("tonemap=tonemap=hable", script)
            self.assertIn("%(ext)s", script)
            self.assertNotIn("--force-keyframes-at-cuts", script)
            self.assertIn("--cookies", script)
            self.assertIn("3840", script)
            self.assertIn("harvest_stills.py", script)
            self.assertIn("gps_priors_enu.txt", script)

            stills_script = work / "01_ingest" / "harvest_stills.py"
            self.assertTrue(stills_script.is_file())
            py_compile.compile(str(stills_script), doraise=True)

            # Verify static red-light deduplication dropped exactly 1 duplicate and kept 2
            report = json.loads((work / "01_ingest" / "ingest_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["frames_scanned"], 3)
            self.assertEqual(report["static_duplicates_dropped"], 1)
            self.assertEqual(report["frames_kept"], 2)

    def test_stage2_colmap_mask_naming_three_dirs_and_threshold_compat(self) -> None:
        twin = load_zone_config("twin_center_massira")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "s2_run"
            walk_dir = work / "01_ingest" / "images" / "cam_osmo_walk_1"
            drive_dir = work / "01_ingest" / "images" / "cam_dash_anfa_2026"
            stills_dir = work / "01_ingest" / "images" / "cam_stills_wikimedia"
            for d in (walk_dir, drive_dir, stills_dir):
                d.mkdir(parents=True)
            _draw_sharp_facade(walk_dir / "frame_0001.jpg")
            _draw_sharp_facade(drive_dir / "frame_0002.jpg")
            _draw_sharp_facade(stills_dir / "wiki_0001.png")

            report = run_dynamic_mask(twin, work, dry_run=True)
            self.assertEqual(report["masks_generated"], 3)

            # Verify all 3 mask directories and exact COLMAP <filename>.<ext>.png naming
            sfm_dir = work / "02_masks" / "sfm_masks"
            dyn_dir = work / "02_masks" / "dynamic_masks"
            sky_dir = work / "02_masks" / "sky_masks"

            for rel_img in (
                Path("cam_osmo_walk_1/frame_0001.jpg"),
                Path("cam_dash_anfa_2026/frame_0002.jpg"),
                Path("cam_stills_wikimedia/wiki_0001.png"),
            ):
                colmap_name = f"{rel_img.name}.png"
                self.assertTrue((sfm_dir / rel_img.parent / colmap_name).is_file())
                self.assertTrue((dyn_dir / rel_img.parent / colmap_name).is_file())
                self.assertTrue((dyn_dir / rel_img.parent / f"{rel_img.stem}_mask.png").is_file())
                self.assertTrue((sky_dir / rel_img.parent / colmap_name).is_file())

            # Sky baseline must be 0 (non-sky) matching 255=sky / 0=non-sky contract
            with Image.open(sky_dir / "cam_osmo_walk_1" / "frame_0001.jpg.png") as sky_im:
                self.assertEqual(sky_im.getpixel((10, 10)), 0)

            # Driving mask must zero out bottom 20% hood region
            with Image.open(dyn_dir / "cam_dash_anfa_2026" / "frame_0002.jpg.png") as drv_im:
                self.assertEqual(drv_im.getpixel((50, 175)), 0)
                self.assertEqual(drv_im.getpixel((50, 50)), 255)

            # Prompts JSON excludes windshield & sky
            prompts = json.loads((work / "02_masks" / "dynamic_prompts.json").read_text(encoding="utf-8"))
            prompts_lower = {p.lower() for p in prompts}
            self.assertNotIn("windshield", prompts_lower)
            self.assertNotIn("sky", prompts_lower)

            # Worker script compiles cleanly and uses version-safe threshold= inspection (no bare box_threshold= call)
            worker_path = work / "02_masks" / "run_grounded_sam2.py"
            py_compile.compile(str(worker_path), doraise=True)
            worker_src = worker_path.read_text(encoding="utf-8")
            self.assertIn('if "threshold" in params:', worker_src)
            self.assertIn('kwargs["threshold"] = box_thresh', worker_src)
            self.assertIsNone(
                re.search(r"post_process_grounded_object_detection\([^)]*box_threshold\s*=", worker_src)
            )

    def test_stage3_colmap42_global_mapper_hloc_and_apply_sim3_colmap_sparse(self) -> None:
        twin = load_zone_config("twin_center_massira")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "s3_run"
            report = run_pose_align(twin, work, dry_run=True)

            sfm_script = (work / "03_poses" / "run_sfm_glomap.sh").read_text(encoding="utf-8")
            self.assertIn("colmap global_mapper", sfm_script)
            self.assertIn("run_hloc_bridge.py", sfm_script)
            self.assertIn("single_view_calibrator", sfm_script)
            self.assertIn("view_graph_calibrator", sfm_script)
            self.assertIn("--ref_is_gps 0", sfm_script)
            self.assertIn("--alignment_type custom", sfm_script)
            sfm_code_lines = "\n".join(
                ln for ln in sfm_script.splitlines() if not ln.lstrip().startswith("#")
            )
            self.assertNotIn("exhaustive_matcher", sfm_code_lines)

            py_compile.compile(str(work / "03_poses" / "run_hloc_bridge.py"), doraise=True)
            py_compile.compile(str(work / "03_poses" / "apply_sim3_sparse.py"), doraise=True)

            gcp_tpl = json.loads((work / "03_poses" / "gcp_template.json").read_text(encoding="utf-8"))
            self.assertEqual(gcp_tpl["coordinate_frame"], "enu_z_up")
            self.assertEqual(len(gcp_tpl["control_points"]), len(twin.landmarks))
            self.assertEqual(report["gcp_landmarks_count"], len(twin.landmarks))

            # Verify apply_sim3_to_colmap_sparse on BOTH .txt and .bin COLMAP sparse models
            # Sim(3): scale=2.5, 90 deg rotation around Z, translation=(10, -20, 5)
            sim3 = Sim3Transform(
                scale=2.5,
                rotation=[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                translation=(10.0, -20.0, 5.0),
                rmse_m=0.0,
            )
            # Initial camera: identity rotation, t_cw = (-1, -2, -3) => camera center C_w = (1, 2, 3)
            # Initial 3D point: P_w = (2, 4, 6)
            expected_c = sim3.apply((1.0, 2.0, 3.0))
            expected_p = sim3.apply((2.0, 4.0, 6.0))

            # 1) Text sparse model
            txt_dir = Path(tmp) / "sparse_txt"
            txt_dir.mkdir()
            (txt_dir / "cameras.txt").write_text("1 SIMPLE_RADIAL 1920 1080 1500 960 540 0\n", encoding="utf-8")
            (txt_dir / "images.txt").write_text(
                "# Image list\n"
                "1 1.0 0.0 0.0 0.0 -1.0 -2.0 -3.0 1 cam/frame_0001.jpg\n"
                "100.0 200.0 1\n",
                encoding="utf-8",
            )
            (txt_dir / "points3D.txt").write_text(
                "# 3D points\n"
                "1 2.0 4.0 6.0 128 128 128 0.5 1 0\n",
                encoding="utf-8",
            )
            txt_res = apply_sim3_to_colmap_sparse(txt_dir, sim3)
            self.assertEqual(txt_res["format"], "txt")
            self.assertEqual(txt_res["images_transformed"], 1)
            self.assertEqual(txt_res["points3d_transformed"], 1)

            img_line = [
                ln for ln in (txt_dir / "images.txt").read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")
            ][0].split()
            q_out = tuple(float(v) for v in img_line[1:5])
            t_out = tuple(float(v) for v in img_line[5:8])
            c_out = _camera_center_from_colmap(q_out, t_out)
            for a, b in zip(c_out, expected_c):
                self.assertAlmostEqual(a, b, places=5)

            pt_line = [
                ln for ln in (txt_dir / "points3D.txt").read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")
            ][0].split()
            p_out = tuple(float(v) for v in pt_line[1:4])
            for a, b in zip(p_out, expected_p):
                self.assertAlmostEqual(a, b, places=5)

            # 2) Binary sparse model
            bin_dir = Path(tmp) / "sparse_bin"
            bin_dir.mkdir()
            img_blob = (
                struct.pack("<Q", 1)
                + struct.pack("<I4d3dI", 1, 1.0, 0.0, 0.0, 0.0, -1.0, -2.0, -3.0, 1)
                + b"cam/frame_0001.jpg\x00"
                + struct.pack("<Q", 1)
                + struct.pack("<ddq", 100.0, 200.0, 1)
            )
            (bin_dir / "images.bin").write_bytes(img_blob)
            pts_blob = (
                struct.pack("<Q", 1)
                + struct.pack("<Q3d3BdQ", 1, 2.0, 4.0, 6.0, 128, 128, 128, 0.5, 1)
                + struct.pack("<II", 1, 0)
            )
            (bin_dir / "points3D.bin").write_bytes(pts_blob)

            bin_res = apply_sim3_to_colmap_sparse(bin_dir, sim3)
            self.assertEqual(bin_res["format"], "bin")
            raw_img = (bin_dir / "images.bin").read_bytes()
            _, qw, qx, qy, qz, tx, ty, tz, _ = struct.unpack_from("<I4d3dI", raw_img, 8)
            c_bin = _camera_center_from_colmap((qw, qx, qy, qz), (tx, ty, tz))
            for a, b in zip(c_bin, expected_c):
                self.assertAlmostEqual(a, b, places=5)
            raw_pts = (bin_dir / "points3D.bin").read_bytes()
            _, px, py, pz, _, _, _, _, _ = struct.unpack_from("<Q3d3BdQ", raw_pts, 8)
            for a, b in zip((px, py, pz), expected_p):
                self.assertAlmostEqual(a, b, places=5)

    def test_stage4_gsplat_ppisp_off_by_one_sky_seam_and_trainer_override(self) -> None:
        twin = load_zone_config("twin_center_massira")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "s4_run"
            cmd = build_gsplat_command(twin, work)
            cmd_str = " ".join(cmd)
            self.assertIn("--post_processing ppisp --no-ppisp-use-controller", cmd_str)
            self.assertIn("--disable_viewer", cmd_str)
            self.assertIn("--no-packed", cmd_str)
            self.assertIn("--sh_fp16", cmd_str)
            self.assertIn("--visible_adam", cmd_str)
            self.assertNotIn("--use_bilateral_grid", cmd_str)

            report = run_train_3dgut(twin, work, dry_run=True)
            train_sh = (work / "04_splats" / "train_3dgut.sh").read_text(encoding="utf-8")
            self.assertIn("--post_processing ppisp", train_sh)
            self.assertIn("--no-ppisp-use-controller", train_sh)
            self.assertIn("--disable_viewer", train_sh)
            self.assertNotIn("--use_bilateral_grid", train_sh)
            # Off-by-one PLY & checkpoint fix (steps - 1 = 44999)
            self.assertIn("point_cloud_44999.ply", train_sh)
            self.assertNotIn("point_cloud_45000.ply", train_sh)

            latest = json.loads((work / "04_splats" / "latest_splat.json").read_text(encoding="utf-8"))
            self.assertEqual(latest["coordinate_frame"], "enu_z_up")
            self.assertEqual(latest["steps"], 45_000)
            self.assertEqual(latest["final_step_index"], 44_999)
            self.assertTrue(latest["raw_normalized_ply_path"].endswith("point_cloud_44999.ply"))
            self.assertTrue(latest["checkpoint_path"].endswith("ckpt_44999_rank0.pt"))
            self.assertEqual(report["expected_raw_ply"], latest["raw_normalized_ply_path"])

            # Verify helper scripts compile and S2->S4 sky_masks polarity seam matches (255 = sky => >= 128)
            for script_name in (
                "patch_gsplat_casa3d.py",
                "precompute_da3_depths.py",
                "invert_normalize_ply.py",
            ):
                p = work / "04_splats" / script_name
                self.assertTrue(p.is_file())
                py_compile.compile(str(p), doraise=True)

            patch_src = (work / "04_splats" / "patch_gsplat_casa3d.py").read_text(encoding="utf-8")
            self.assertIn("default_val=0) >= 128", patch_src)
            self.assertTrue((work / "04_splats" / "train_3dgrut_rt.sh").is_file())
            self.assertTrue((work / "04_splats" / "camera_group_weights.json").is_file())

            # Test CLI --trainer override on train command
            work_rt = Path(tmp) / "s4_3dgrut"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "train",
                        "--zone",
                        "twin_center_massira",
                        "--workdir",
                        str(work_rt),
                        "--trainer",
                        "3dgrut",
                    ]
                )
            self.assertEqual(rc, 0)
            rt_report = json.loads(buf.getvalue())
            self.assertEqual(rt_report["trainer_backend"], "3dgrut")
            rt_latest = json.loads((work_rt / "04_splats" / "latest_splat.json").read_text(encoding="utf-8"))
            self.assertEqual(rt_latest["trainer_backend"], "3dgrut")

    def test_cli_apply_quality_override(self) -> None:
        cfc = load_zone_config("casa_anfa_cfc")
        _apply_quality_override(cfc, "ultra")
        self.assertEqual(cfc.pipeline.quality_profile, "ultra")
        self.assertEqual(cfc.pipeline.max_image_width_px, 3840)
        self.assertGreaterEqual(cfc.pipeline.target_max_frames, 3000)
        self.assertGreaterEqual(cfc.pipeline.gsplat_max_splats, 6_500_000)
        self.assertGreaterEqual(cfc.pipeline.gsplat_steps, 45_000)
        self.assertGreaterEqual(cfc.pipeline.difix_passes, 3)
        self.assertGreaterEqual(cfc.pipeline.difix_novel_views, 96)

        twin = load_zone_config("twin_center_massira")
        _apply_quality_override(twin, "standard")
        self.assertEqual(twin.pipeline.quality_profile, "standard")
        self.assertEqual(twin.pipeline.max_image_width_px, 1920)
        self.assertLessEqual(twin.pipeline.target_max_frames, 1800)
        self.assertLessEqual(twin.pipeline.gsplat_max_splats, 3_500_000)
        self.assertLessEqual(twin.pipeline.gsplat_steps, 30_000)
        self.assertLessEqual(twin.pipeline.difix_passes, 2)
        self.assertLessEqual(twin.pipeline.difix_novel_views, 48)

    def test_stage5_difix_pipeline_and_refined_splat_manifest(self) -> None:
        twin = load_zone_config("twin_center_massira")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "s5_run"
            report = run_difix_refine(twin, work, dry_run=True)

            worker_path = work / "05_difix_refine" / "difix3d_worker.py"
            self.assertTrue(worker_path.is_file())
            py_compile.compile(str(worker_path), doraise=True)
            worker_src = worker_path.read_text(encoding="utf-8")
            self.assertIn("DifixPipeline", worker_src)
            self.assertIn("remove degradation", worker_src)
            worker_body = worker_src.split('"""', 2)[-1]
            self.assertNotIn("inference_difix.py", worker_body)

            loop_sh = (work / "05_difix_refine" / "run_difix3d_loop.sh").read_text(encoding="utf-8")
            self.assertIn("/opt/difix_venv/bin/python", loop_sh)
            self.assertIn("latest_splat.json", loop_sh)
            self.assertIn("refined_splat.json", loop_sh)

            refined = json.loads((work / "05_difix_refine" / "refined_splat.json").read_text(encoding="utf-8"))
            self.assertEqual(refined["coordinate_frame"], "enu_z_up")
            self.assertEqual(refined["passes_planned"], 3)
            self.assertEqual(refined["difix_model"], "nvidia/difix_ref")
            self.assertEqual(refined["prompt"], "remove degradation")
            self.assertTrue(refined["ply_path"].endswith("twin_center_massira_refined_enu_z_up.ply"))
            self.assertEqual(report["refined_splat_manifest"], str(work / "05_difix_refine" / "refined_splat.json"))

    def test_stage6_transform_script_tileset11_and_scene_manifest(self) -> None:
        twin = load_zone_config("twin_center_massira")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "s6_run"
            viewer_dir = Path(tmp) / "viewer"

            # Verify resolve_input_ply fallback order: point_cloud_{steps-1} -> latest -> refined
            p_fallback, _ = resolve_input_ply(twin, work)
            self.assertTrue(str(p_fallback).endswith("point_cloud_44999.ply"))

            run_train_3dgut(twin, work, dry_run=True)
            p_s4, frame_s4 = resolve_input_ply(twin, work)
            self.assertTrue(str(p_s4).endswith("twin_center_massira_enu_z_up.ply"))
            self.assertEqual(frame_s4, "enu_z_up")

            run_difix_refine(twin, work, dry_run=True)
            p_s5, frame_s5 = resolve_input_ply(twin, work)
            self.assertTrue(str(p_s5).endswith("twin_center_massira_refined_enu_z_up.ply"))
            self.assertEqual(frame_s5, "enu_z_up")

            run_export_tiles(twin, work, viewer_dir=viewer_dir, dry_run=True)

            tf_script = work / "06_export" / "transform_enu_to_rub_ply.py"
            self.assertTrue(tf_script.is_file())
            py_compile.compile(str(tf_script), doraise=True)
            tf_src = tf_script.read_text(encoding="utf-8")
            self.assertIn("def prune_enu(", tf_src)
            self.assertIn("def transform_enu_to_rub(", tf_src)
            self.assertIn("def compute_sh_rotation_matrix(", tf_src)
            self.assertIn("coordinate_system=rub_y_up", tf_src)
            self.assertIn("epsg=4979", tf_src)

            # OGC 3D Tiles 1.1 schema contract
            tileset = json.loads((work / "06_export" / "3dtiles" / "tileset.json").read_text(encoding="utf-8"))
            self.assertEqual(tileset["asset"]["version"], "1.1")
            self.assertIn("3DTILES_content_gltf", tileset["extensionsUsed"])
            self.assertNotIn("KHR_gaussian_splatting", tileset["extensionsUsed"])
            gltf_ext = tileset["extensions"]["3DTILES_content_gltf"]
            self.assertIn("KHR_gaussian_splatting", gltf_ext["extensionsUsed"])
            self.assertIn("KHR_gaussian_splatting_compression_spz_2", gltf_ext["extensionsUsed"])

            # Viewer scene_manifest.json contract
            manifest = json.loads(
                (viewer_dir / "assets" / "twin_center_massira" / "scene_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["coordinate_frame"], "rub_y_up")
            self.assertTrue(manifest["rad_lod_url"].endswith("twin_center_massira-lod.rad"))
            self.assertTrue(manifest["spz_url"].endswith("twin_center_massira.spz"))
            self.assertEqual(manifest["splat_url"], manifest["spz_url"])
            self.assertTrue(manifest["sog_url"].endswith("twin_center_massira.sog"))
            self.assertTrue(manifest["fallback_ply_url"].endswith("twin_center_massira_clean.ply"))

    def test_estimator_scaling_ultra_vram_and_cli_estimate(self) -> None:
        e_small = estimate_build(corridor_length_m=300, gpu_key="rtx4090", difix_passes=1)
        e_big = estimate_build(corridor_length_m=1200, gpu_key="h100", difix_passes=2, include_field_360=True)
        self.assertGreater(e_big.estimated_splats, e_small.estimated_splats)
        self.assertLess(e_small.spz_size_mb, e_small.ply_size_mb * 0.15)
        self.assertTrue(e_big.fits_single_gpu)
        self.assertGreater(e_small.estimated_cloud_cost_eur, 0.0)

        # ULTRA 4K / 6.5M splats VRAM contract on Twin Center
        twin = load_zone_config("twin_center_massira")
        e_4090 = estimate_build(zone=twin, gpu_key="rtx4090")
        e_g4 = estimate_build(zone=twin, gpu_key="gcp_g4")
        e_l40s = estimate_build(zone=twin, gpu_key="l40s")
        e_h100 = estimate_build(zone=twin, gpu_key="h100")

        self.assertFalse(e_4090.fits_single_gpu)
        self.assertGreater(e_4090.peak_vram_gb, 24.0)
        self.assertEqual(e_g4.quality_profile, "ultra")
        self.assertEqual(e_g4.max_image_width_px, 3840)
        self.assertEqual(e_g4.estimated_splats, 6_500_000)
        self.assertEqual(e_g4.training_steps, 45_000)
        self.assertTrue(e_g4.fits_single_gpu)
        self.assertTrue(e_l40s.fits_single_gpu)
        self.assertTrue(e_h100.fits_single_gpu)

        # Verify CLI estimate wires zone & quality_profile across all GPU_PROFILES keys
        for gpu_key in sorted(GPU_PROFILES.keys()):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["estimate", "--zone", "twin_center_massira", "--gpu", gpu_key])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["gpu_key"], gpu_key)
            self.assertEqual(payload["quality_profile"], "ultra")
            self.assertEqual(payload["max_image_width_px"], 3840)
            self.assertEqual(payload["estimated_splats"], 6_500_000)
            self.assertEqual(payload["training_steps"], 45_000)
            if gpu_key in {"rtx4090", "gcp_l4"}:
                self.assertFalse(payload["fits_single_gpu"])
            else:
                self.assertTrue(payload["fits_single_gpu"])

        # Verify CLI --quality standard makes rtx4090 fit cleanly
        buf_std = io.StringIO()
        with contextlib.redirect_stdout(buf_std):
            rc = cli_main(
                ["estimate", "--zone", "twin_center_massira", "--gpu", "rtx4090", "--quality", "standard"]
            )
        self.assertEqual(rc, 0)
        std_payload = json.loads(buf_std.getvalue())
        self.assertEqual(std_payload["quality_profile"], "standard")
        self.assertEqual(std_payload["max_image_width_px"], 1920)
        self.assertTrue(std_payload["fits_single_gpu"])

    def test_viewer_spark24_and_gcp_g4_script_contracts(self) -> None:
        index_html = (REPO_ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
        self.assertIn("three@0.180.0", index_html)
        self.assertIn("spark/2.4.0", index_html)

        viewer_js = (REPO_ROOT / "viewer" / "viewer.js").read_text(encoding="utf-8")
        self.assertIn("SparkRenderer", viewer_js)
        self.assertIn("new SparkRenderer", viewer_js)
        self.assertIn("rad_lod_url", viewer_js)
        self.assertIn("NoToneMapping", viewer_js)
        self.assertIn("antialias: false", viewer_js)

        gcp_sh = (REPO_ROOT / "deploy" / "gcp_gpu_vm.sh").read_text(encoding="utf-8")
        self.assertIn("europe-west4-b", gcp_sh)
        self.assertIn("g4-standard-48", gcp_sh)
        self.assertIn("hyperdisk-balanced", gcp_sh)
        self.assertIn("a3-highgpu-1g", gcp_sh)
        self.assertIn("FLEX_START", gcp_sh)

    def test_end_to_end_cli_dry_run_with_synthetic_frames_and_gcp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "run_twin"
            raw_walk = work / "01_ingest" / "frames_raw" / "cam_osmo_walk_1"
            raw_drive = work / "01_ingest" / "frames_raw" / "cam_dash_anfa_2026"
            raw_walk.mkdir(parents=True)
            raw_drive.mkdir(parents=True)

            for folder in (raw_walk, raw_drive):
                _draw_sharp_facade(folder / "frame_0001.jpg")

            gcp_file = Path(tmp) / "gcp.json"
            gcp_file.write_text(
                json.dumps(
                    {
                        "zone_id": "twin_center_massira",
                        "control_points": [
                            {"landmark_id": "a", "sfm_point_xyz": [0.0, 0.0, 0.0], "target_enu_m": [10.0, 20.0, 115.0]},
                            {"landmark_id": "b", "sfm_point_xyz": [1.0, 0.0, 0.0], "target_enu_m": [60.0, 20.0, 115.0]},
                            {"landmark_id": "c", "sfm_point_xyz": [0.0, 1.0, 0.0], "target_enu_m": [10.0, 70.0, 115.0]},
                            {"landmark_id": "d", "sfm_point_xyz": [0.0, 0.0, 1.0], "target_enu_m": [10.0, 20.0, 165.0]},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "run",
                        "--zone",
                        "twin_center_massira",
                        "--workdir",
                        str(work),
                        "--offline",
                        "--gcp",
                        str(gcp_file),
                    ]
                )
            self.assertEqual(rc, 0)

            # Verify all 8 stage outputs (00 -> 03 -> 03b SeedVR2 -> 04 -> 05 -> 06) match v1.1.0 contracts
            self.assertTrue((work / "00_osm_prior" / "massing_enu.obj").is_file())
            self.assertTrue((work / "00_osm_prior" / "buildings.geojson").is_file())
            self.assertTrue((work / "01_ingest" / "harvest_4k.sh").is_file())
            self.assertEqual(len(list((work / "02_masks" / "sfm_masks").rglob("*.jpg.png"))), 2)
            self.assertEqual(len(list((work / "02_masks" / "dynamic_masks").rglob("*.jpg.png"))), 2)
            self.assertEqual(len(list((work / "02_masks" / "dynamic_masks").rglob("*_mask.png"))), 2)
            self.assertEqual(len(list((work / "02_masks" / "sky_masks").rglob("*.jpg.png"))), 2)
            self.assertTrue((work / "03_poses" / "geo_transform.json").is_file())
            geo_tf = json.loads((work / "03_poses" / "geo_transform.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(geo_tf["scale"], 50.0, places=3)
            self.assertTrue((work / "03b_restored_images" / "run_seedvr2.sh").is_file())
            self.assertTrue((work / "03b_restored_images" / "seedvr2_worker.py").is_file())
            self.assertTrue((work / "03b_restored_images" / "restore_manifest.json").is_file())
            self.assertTrue((work / "04_splats" / "train_3dgut.sh").is_file())
            self.assertTrue((work / "04_splats" / "latest_splat.json").is_file())
            self.assertTrue((work / "05_difix_refine" / "novel_trajectories.json").is_file())
            self.assertTrue((work / "05_difix_refine" / "refined_splat.json").is_file())
            self.assertTrue((work / "06_export" / "transform_enu_to_rub_ply.py").is_file())
            tileset = json.loads((work / "06_export" / "3dtiles" / "tileset.json").read_text(encoding="utf-8"))
            self.assertIn("3DTILES_content_gltf", tileset["extensionsUsed"])
            self.assertIn(
                "KHR_gaussian_splatting",
                tileset["extensions"]["3DTILES_content_gltf"]["extensionsUsed"],
            )

    def test_v110_kartaview_and_stage3b_seedvr2_restore(self) -> None:
        twin = load_zone_config("twin_center_massira")

        kv_url = build_kartaview_v2_query_url(twin)
        self.assertIn("api.kartaview.org/2.0/photo/", kv_url)
        self.assertIn("projection=PLANE", kv_url)
        self.assertIn("join=sequence", kv_url)

        # Causal 3D-VAE 4n+1 batch size clamping
        self.assertEqual(normalize_seedvr2_batch_size(13, 3), 1)
        self.assertEqual(normalize_seedvr2_batch_size(13, 7), 5)
        self.assertEqual(normalize_seedvr2_batch_size(14, 50), 13)
        self.assertEqual(normalize_seedvr2_batch_size(13, 50), 13)

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "v110_s3b"
            # Verify conservative blend preserves exact original (W, H) even when restored PNG was rounded/padded
            orig_p = Path(tmp) / "orig.png"
            rest_p = Path(tmp) / "restored.png"
            out_p = Path(tmp) / "blended.png"
            Image.new("RGB", (100, 62), (100, 100, 100)).save(orig_p)
            Image.new("RGB", (112, 64), (200, 200, 200)).save(rest_p)
            size_out = blend_images_conservative(orig_p, rest_p, out_p, alpha=0.72)
            self.assertEqual(size_out, (100, 62))
            with Image.open(out_p) as im_b:
                self.assertEqual(im_b.size, (100, 62))
                px = im_b.getpixel((50, 30))
                self.assertAlmostEqual(px[0], 172, delta=2)

            # Verify Stage 1 harvest script wires KartaView URL + sizeprefix replacement
            ing = run_video_ingest(twin, work, dry_run=True)
            self.assertIn("api.kartaview.org/2.0/photo/", ing["kartaview_v2_url"])
            harvest_sh = (work / "01_ingest" / "harvest_4k.sh").read_text(encoding="utf-8")
            self.assertIn("--kartaview-url", harvest_sh)
            stills_py = (work / "01_ingest" / "harvest_stills.py").read_text(encoding="utf-8")
            self.assertIn("[[sizeprefix]]", stills_py)
            py_compile.compile(str(work / "01_ingest" / "harvest_stills.py"), doraise=True)

            # Verify Stage 3.5 SeedVR2 CLI command in --quality max
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    ["restore", "--zone", "twin_center_massira", "--workdir", str(work), "--quality", "max"]
                )
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertTrue(rep["enabled"])
            self.assertEqual(rep["dit_model"], "seedvr2_ema_7b_fp16.safetensors")
            self.assertTrue(rep["preserves_sfm_geometry"])
            self.assertTrue(rep["preserves_hd_stills_untouched"])

            worker_py = work / "03b_restored_images" / "seedvr2_worker.py"
            launch_sh = work / "03b_restored_images" / "run_seedvr2.sh"
            py_compile.compile(str(worker_py), doraise=True)
            worker_src = worker_py.read_text(encoding="utf-8")
            self.assertIn("--vae_encode_tiled", worker_src)
            self.assertIn("--vae_decode_tiled", worker_src)
            self.assertIn("--color_correction", worker_src)
            self.assertIn("inference_cli.py", worker_src)
            sh_src = launch_sh.read_text(encoding="utf-8")
            self.assertIn("/opt/seedvr2_venv/bin/python", sh_src)
            self.assertIn("seedvr2_ema_7b_fp16.safetensors", sh_src)
            self.assertIn("--color-correction wavelet", sh_src)

    def test_v110_solar_core_lpips_edge_finisher_and_quality_max(self) -> None:
        twin = load_zone_config("twin_center_massira")
        _apply_quality_override(twin, "max")
        self.assertEqual(twin.pipeline.quality_profile, "max")
        self.assertEqual(twin.pipeline.gsplat_max_splats, 10_000_000)
        self.assertEqual(twin.pipeline.gsplat_steps, 60_000)
        self.assertEqual(twin.pipeline.difix_passes, 4)
        self.assertEqual(twin.pipeline.difix_novel_views, 128)
        self.assertEqual(twin.pipeline.seedvr2_model, "seedvr2_ema_7b_fp16.safetensors")
        self.assertTrue(twin.pipeline.enable_cosmos_fixer_final_pass)

        # Estimator VRAM & SeedVR2 timing contract for --quality max
        est_g4 = estimate_build(zone=twin, gpu_key="gcp_g4", quality_profile="max")
        est_h100 = estimate_build(zone=twin, gpu_key="h100", quality_profile="max")
        est_l40s = estimate_build(zone=twin, gpu_key="l40s", quality_profile="max")
        self.assertEqual(est_g4.estimated_splats, 10_000_000)
        self.assertEqual(est_g4.training_steps, 60_000)
        self.assertGreater(est_g4.stage_minutes["s03b_seedvr2_restore"], 0.0)
        self.assertTrue(est_g4.fits_single_gpu)
        self.assertTrue(est_h100.fits_single_gpu)
        self.assertFalse(est_l40s.fits_single_gpu)

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "v110_max"
            rep = run_train_3dgut(twin, work, dry_run=True)
            self.assertTrue(rep["features"]["solar_photometric_core"])
            self.assertTrue(rep["features"]["late_stage_lpips_edge_finisher"])
            self.assertTrue(rep["features"]["seedvr2_restored_images_preferred"])

            cmd_str = rep["cli_preview"]
            self.assertIn("--solar_photometric_core", cmd_str)
            self.assertIn("--lpips_loss_lambda", cmd_str)
            self.assertIn("--edge_loss_lambda", cmd_str)
            self.assertIn("--finisher_start_step 43200", cmd_str)
            self.assertIn("--lpips_patch_size 512", cmd_str)

            weights = json.loads((work / "04_splats" / "camera_group_weights.json").read_text(encoding="utf-8"))
            self.assertTrue(weights["solar_photometric_core"])
            self.assertAlmostEqual(weights["stills_rgb_loss_weight"], 1.45, places=2)
            self.assertEqual(weights["camera_groups"]["cam_walk_twin_massira_oct26"]["photometric_role"], "hero_core")
            self.assertGreaterEqual(weights["camera_groups"]["cam_walk_twin_massira_oct26"]["rgb_loss_weight"], 1.4)
            self.assertEqual(weights["camera_groups"]["cam_drive_massira_2025"]["photometric_role"], "support")
            self.assertLessEqual(weights["camera_groups"]["cam_drive_massira_2025"]["rgb_loss_weight"], 0.5)

            patch_src = (work / "04_splats" / "patch_gsplat_casa3d.py").read_text(encoding="utf-8")
            self.assertIn("_casa3d_sobel_edge_loss", patch_src)
            self.assertIn("self.lpips.net(", patch_src)
            self.assertNotIn("self.lpips(_pc", patch_src)
            self.assertIn('data["rgb_weight"]', patch_src)

            train_sh = (work / "04_splats" / "train_3dgut.sh").read_text(encoding="utf-8")
            rt_sh = (work / "04_splats" / "train_3dgrut_rt.sh").read_text(encoding="utf-8")
            self.assertIn("03b_restored_images/images", train_sh)
            self.assertIn("03b_restored_images/images", rt_sh)

    def test_v110_stage5_360_sweeps_cosmos_fixer_and_360_viewer_deploy(self) -> None:
        twin = load_zone_config("twin_center_massira")
        cams = generate_novel_refinement_cameras(twin, num_views=96, enable_360_sweeps=True)
        pano_views = [v for v in cams if v.get("ring") == "pano_360_sweep"]
        self.assertEqual(len(pano_views), 32)
        headings = {v["yaw_deg"] for v in pano_views}
        self.assertEqual(headings, {0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0})

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "v110_s5"
            rep = run_difix_refine(twin, work, dry_run=True)
            self.assertTrue(rep["enable_360_sweeps"])
            self.assertEqual(rep["pano_360_views"], 32)
            self.assertTrue(rep["cosmos_fixer_final_pass_enabled"])

            loop_sh = (work / "05_difix_refine" / "run_difix3d_loop.sh").read_text(encoding="utf-8")
            self.assertIn("ENABLE_COSMOS_FIXER", loop_sh)
            self.assertIn("inference_pretrained_model.py", loop_sh)
            self.assertIn("pretrained_fixer.pkl", loop_sh)
            self.assertIn("--edge-loss-lambda 0.025", loop_sh)

            worker_py = work / "05_difix_refine" / "difix3d_worker.py"
            py_compile.compile(str(worker_py), doraise=True)
            self.assertIn("_sobel_l1", worker_py.read_text(encoding="utf-8"))

        # Verify 360° immersive web viewer & SeedVR2 isolated venv in deploy scripts
        index_html = (REPO_ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
        self.assertIn('data-nav="walk360"', index_html)
        self.assertIn("toggle-autopan", index_html)
        self.assertIn("toggle-sharp360", index_html)
        self.assertIn("fov-slider", index_html)
        self.assertIn("btn-vr", index_html)
        self.assertIn("compass-text", index_html)

        viewer_js = (REPO_ROOT / "viewer" / "viewer.js").read_text(encoding="utf-8")
        self.assertIn("stepWalk360", viewer_js)
        self.assertIn("behindFoveate: 0.65", viewer_js)
        self.assertIn("renderer.setAnimationLoop(animate)", viewer_js)
        self.assertIn("immersive-vr", viewer_js)
        self.assertIn("updateCompassTelemetry", viewer_js)

        dockerfile = (REPO_ROOT / "deploy" / "Dockerfile").read_text(encoding="utf-8")
        bootstrap = (REPO_ROOT / "deploy" / "cloud_bootstrap.sh").read_text(encoding="utf-8")
        gcp_sh = (REPO_ROOT / "deploy" / "gcp_gpu_vm.sh").read_text(encoding="utf-8")
        self.assertIn("/opt/seedvr2_venv", dockerfile)
        self.assertIn("/opt/SeedVR2", dockerfile)
        self.assertIn("/opt/seedvr2_venv", bootstrap)
        self.assertIn("SEEDVR2_PYTHON=/opt/seedvr2_venv/bin/python", bootstrap)
        self.assertIn("700GB", gcp_sh)

    def test_v111_preflight_audit_hardening(self) -> None:
        # 1. Dockerfile & cloud_bootstrap.sh dependency parity (pycolmap 4.2, DA3 build+runtime, SAM2, yt-dlp[default])
        for rel in ("deploy/Dockerfile", "deploy/cloud_bootstrap.sh"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for needle in (
                "pycolmap>=4.2.0,<5",
                "hatchling>=1.25",
                "hatch-vcs>=0.4",
                "hydra-core>=1.3.2",
                "iopath>=0.1.10",
                "moviepy==1.0.3",
                "evo",
                "yt-dlp[default]",
                "SEEDVR2_MODEL_DIR",
            ):
                self.assertIn(needle, txt, f"{needle} missing in {rel}")

        twin = load_zone_config("twin_center_massira")
        _apply_quality_override(twin, "max")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "v111_audit"

            # 2. Stage 1: Node.js JS runtime for 2026 yt-dlp
            run_video_ingest(twin, work, dry_run=True)
            harvest_sh = (work / "01_ingest" / "harvest_4k.sh").read_text(encoding="utf-8")
            self.assertIn("--js-runtimes node", harvest_sh)
            self.assertIn('YTDLP_JS_ARGS=(--js-runtimes node)', harvest_sh)

            # 3. Stage 3: native pycolmap 4.2.1 DB + hloc@main open-DB + Y-down->Z-up fallback
            run_pose_align(twin, work, dry_run=True)
            bridge_py = work / "03_poses" / "run_hloc_bridge.py"
            py_compile.compile(str(bridge_py), doraise=True)
            bridge_src = bridge_py.read_text(encoding="utf-8")
            self.assertNotIn("hloc.utils.database", bridge_src)
            self.assertNotIn("COLMAPDatabase", bridge_src)
            self.assertNotIn("DELETE FROM cameras", bridge_src)
            self.assertIn("pycolmap.import_images", bridge_src)
            self.assertIn("pycolmap.Database.open", bridge_src)
            self.assertIn("CameraMode.PER_FOLDER", bridge_src)
            self.assertIn("CameraMode.PER_IMAGE", bridge_src)
            self.assertIn("inspect.signature(import_features)", bridge_src)
            self.assertIn("features=feat_h5,", bridge_src)
            self.assertIn('matches=work_dir / "matches_lightglue.h5"', bridge_src)
            self.assertIn("def _run_fast_lightglue_matching(", bridge_src)
            self.assertIn("enable_cudnn_sdp(False)", bridge_src)
            self.assertIn("def _import_matches_fast(", bridge_src)
            self.assertIn("DatabaseTransaction", bridge_src)
            self.assertIn("casa3d_masks_filtered", bridge_src)

            sfm_sh = (work / "03_poses" / "run_sfm_glomap.sh").read_text(encoding="utf-8")
            self.assertIn("ALIGNED_TO_Z_UP=0", sfm_sh)
            self.assertIn("ydown_to_zup_fallback.json", sfm_sh)
            self.assertIn("num_reg_images()", sfm_sh)

            # 4. Pure-Python apply_sim3_to_colmap_sparse removes stale COLMAP 4.x frames.bin/rigs.bin sidecars
            sparse_dir = Path(tmp) / "sparse_sidecars"
            sparse_dir.mkdir()
            (sparse_dir / "images.bin").write_bytes(
                struct.pack("<Q", 1)
                + struct.pack("<I4d3dI", 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1)
                + b"cam/f.jpg\x00"
                + struct.pack("<Q", 0)
            )
            (sparse_dir / "points3D.bin").write_bytes(
                struct.pack("<Q", 1)
                + struct.pack("<Q3d3BdQ", 1, 0.0, -10.0, 5.0, 255, 255, 255, 0.1, 0)
            )
            (sparse_dir / "frames.bin").write_bytes(b"stale")
            (sparse_dir / "rigs.bin").write_bytes(b"stale")
            ydown_to_zup = Sim3Transform(
                scale=1.0,
                rotation=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
                translation=(0.0, 0.0, 0.0),
                rmse_m=0.0,
            )
            apply_sim3_to_colmap_sparse(sparse_dir, ydown_to_zup)
            self.assertFalse((sparse_dir / "frames.bin").exists())
            self.assertFalse((sparse_dir / "rigs.bin").exists())
            _, px, py, pz, _, _, _, _, _ = struct.unpack_from(
                "<Q3d3BdQ", (sparse_dir / "points3D.bin").read_bytes(), 8
            )
            # COLMAP Y-down (0, -10 [10m up], 5 [5m fwd]) -> Z-up (0, +5 [North/fwd], +10 [Up])
            self.assertAlmostEqual(px, 0.0, places=5)
            self.assertAlmostEqual(py, 5.0, places=5)
            self.assertAlmostEqual(pz, 10.0, places=5)

            # 5. Stage 3.5 SeedVR2: strict CFR + even dims + persistent --model_dir + sparse/0 filter
            run_seedvr2_restore(twin, work, dry_run=True)
            s3b_py = work / "03b_restored_images" / "seedvr2_worker.py"
            py_compile.compile(str(s3b_py), doraise=True)
            s3b_src = s3b_py.read_text(encoding="utf-8")
            self.assertNotIn("-vsync", s3b_src)
            self.assertIn("-fps_mode", s3b_src)
            self.assertIn("w_even", s3b_src)
            self.assertIn("h_even", s3b_src)
            self.assertIn("--model_dir", s3b_src)
            self.assertIn("def _load_registered_images(", s3b_src)
            self.assertIn("--sparse-dir", s3b_src)
            s3b_sh = (work / "03b_restored_images" / "run_seedvr2.sh").read_text(encoding="utf-8")
            self.assertIn("SEEDVR2_MODEL_DIR", s3b_sh)
            self.assertIn("--model-dir", s3b_sh)
            self.assertIn("--sparse-dir", s3b_sh)

            # 6. Stage 4: stale images_2/images_4 cache clear + absolute symlinks + auto-resize images_<factor> + resume_ckpt
            run_train_3dgut(twin, work, dry_run=True)
            train_sh = (work / "04_splats" / "train_3dgut.sh").read_text(encoding="utf-8")
            self.assertIn("images_2", train_sh)
            self.assertIn("PREV_TARGET", train_sh)
            self.assertIn('ln -sfn "$NEW_TARGET"', train_sh)
            patch_src = (work / "04_splats" / "patch_gsplat_casa3d.py").read_text(encoding="utf-8")
            self.assertIn("isinstance(self.cfg.strategy, DefaultStrategy)", patch_src)
            self.assertIn("followlinks=True", patch_src)
            self.assertIn("_resize_image_folder(colmap_image_dir, image_dir, factor=factor)", patch_src)
            self.assertIn("optimizer_class is torch.optim.Adam", patch_src)
            self.assertIn("np.percentile(dists, 98)", patch_src)

            # 7. Stage 5: NVIDIA Fixer V2 Docker --entrypoint python + src bind mount + base tokenizer check
            run_difix_refine(twin, work, dry_run=True)
            loop_sh = (work / "05_difix_refine" / "run_difix3d_loop.sh").read_text(encoding="utf-8")
            self.assertIn("--entrypoint python", loop_sh)
            self.assertIn('FIXER_REPO/src:/work/src:ro', loop_sh)
            self.assertIn("model_fast_tokenizer.pt", loop_sh)
            self.assertIn("--warmup-iters 2", loop_sh)
            self.assertIn("--batch_size 1", loop_sh)

            # 8. Stage 6: idempotent 3dgsconverter --force
            run_export_tiles(twin, work, viewer_dir=Path(tmp) / "viewer", dry_run=True)
            exp_sh = (work / "06_export" / "convert_and_package.sh").read_text(encoding="utf-8")
            self.assertEqual(exp_sh.count("3dgsconverter --force"), 2)

    def test_v120_pano360_reprojection_panoramax_flickr_and_dsine_normals(self) -> None:
        twin = load_zone_config("twin_center_massira")

        # 1. Verify all 5 stills + 360° provider URL builders
        mly_pano = build_mapillary_v4_pano_query_url(twin)
        self.assertIn("graph.mapillary.com/images", mly_pano)
        self.assertIn("is_pano=true", mly_pano)

        kv_pano = build_kartaview_v2_pano_query_url(twin)
        self.assertIn("api.kartaview.org/2.0/photo/", kv_pano)
        self.assertIn("projection=SPHERE", kv_pano)

        px_url = build_panoramax_stac_query_url(twin)
        self.assertIn("api.panoramax.xyz/api/search", px_url)
        self.assertIn("bbox=", px_url)

        fk_url = build_flickr_cc_query_url(twin)
        self.assertIn("api.flickr.com/services/rest/", fk_url)
        self.assertIn("flickr.photos.search", fk_url)
        self.assertIn("license=", fk_url)

        # 2. Numerical geometry verification of 360° equirectangular -> 8 distortion-free 90 deg pinhole views
        self.assertEqual(len(PANO360_VIEW_SPECS), 8)
        with tempfile.TemporaryDirectory() as tmp:
            eq_w, eq_h = 360, 180
            eq_im = Image.new("RGB", (eq_w, eq_h), (120, 120, 120))
            px = eq_im.load()
            for y in range(eq_h):
                lat_deg = 90.0 - (y + 0.5) * 180.0 / eq_h
                for x in range(eq_w):
                    lon_deg = (x + 0.5) * 360.0 / eq_w - 180.0
                    if lat_deg > 18.0:
                        # Upper elevation band (+32 deg facade tilt views) -> GREEN
                        px[x, y] = (20, 220, 40)
                    elif abs(lon_deg) < 25.0:
                        # Forward center (yaw = 0 deg) -> RED
                        px[x, y] = (235, 25, 25)
                    elif abs(lon_deg) > 155.0:
                        # Rear seam (yaw = 180 deg) -> BLUE
                        px[x, y] = (25, 45, 235)
            eq_path = Path(tmp) / "synthetic_360.png"
            eq_im.save(eq_path)

            out_dir = Path(tmp) / "pinhole_crops"
            crops = reproject_equirect_to_pinhole_views(eq_path, out_dir, "casa360", out_size=64)
            self.assertEqual(len(crops), 8)
            by_name = {p.name: p for p in crops}
            for tag, _, _, _ in PANO360_VIEW_SPECS:
                self.assertIn(f"casa360_{tag}.jpg", by_name)

            with Image.open(by_name["casa360_h000.jpg"]) as im_fwd:
                self.assertEqual(im_fwd.size, (64, 64))
                r, g, b = im_fwd.getpixel((32, 32))
                self.assertGreater(r, 180)
                self.assertLess(b, 80)

            with Image.open(by_name["casa360_h180.jpg"]) as im_rear:
                self.assertEqual(im_rear.size, (64, 64))
                r, g, b = im_rear.getpixel((32, 32))
                self.assertGreater(b, 180)
                self.assertLess(r, 80)

            for up_name in ("casa360_up090.jpg", "casa360_up270.jpg"):
                with Image.open(by_name[up_name]) as im_up:
                    self.assertEqual(im_up.size, (64, 64))
                    r, g, b = im_up.getpixel((32, 32))
                    self.assertGreater(g, 170)
                    self.assertLess(r, 80)
                    self.assertLess(b, 80)

            # 3. Verify Stage 1, 3, 4 wiring + --quality max overrides
            _apply_quality_override(twin, "max")
            self.assertGreaterEqual(twin.pipeline.target_max_frames, 4000)
            self.assertGreaterEqual(twin.pipeline.pano360_max_panos, 60)
            self.assertGreaterEqual(twin.pipeline.normal_loss_lambda, 0.05)

            work = Path(tmp) / "v120_run"
            ing = run_video_ingest(twin, work, dry_run=True)
            self.assertTrue(ing["enable_pano360_reproject"])
            self.assertEqual(ing["pano360_views_per_sphere"], 8)
            self.assertIn("api.panoramax.xyz", ing["panoramax_stac_url"])
            self.assertIn("api.flickr.com", ing["flickr_cc_url"])
            harvest_sh = (work / "01_ingest" / "harvest_4k.sh").read_text(encoding="utf-8")
            for flag in (
                "--mapillary-pano-url",
                "--kartaview-pano-url",
                "--panoramax-url",
                "--flickr-url",
                "--enable-pano360",
                "--pano360-size 1280",
                "--pano360-max-panos 60",
            ):
                self.assertIn(flag, harvest_sh)
            py_compile.compile(str(work / "01_ingest" / "harvest_stills.py"), doraise=True)

            # Stage 3: exact SIMPLE_PINHOLE + default_focal_length_factor=0.5 in both hloc bridge and native fallback
            run_pose_align(twin, work, dry_run=True)
            bridge_src = (work / "03_poses" / "run_hloc_bridge.py").read_text(encoding="utf-8")
            self.assertIn('"SIMPLE_PINHOLE"', bridge_src)
            self.assertIn("default_focal_length_factor = 0.5", bridge_src)
            sfm_sh = (work / "03_poses" / "run_sfm_glomap.sh").read_text(encoding="utf-8")
            self.assertIn("cam_stills_pano360_*", sfm_sh)
            self.assertIn("--ImageReader.default_focal_length_factor 0.5", sfm_sh)

            # Stage 4: DSINE calibrated normals precompute + edge-guarded depth-to-normal loss
            t_rep = run_train_3dgut(twin, work, dry_run=True)
            self.assertTrue(t_rep["features"]["dsine_surface_normal_supervision"])
            norm_py = work / "04_splats" / "precompute_normals.py"
            self.assertTrue(norm_py.is_file())
            py_compile.compile(str(norm_py), doraise=True)
            norm_src = norm_py.read_text(encoding="utf-8")
            self.assertIn('torch.hub.load("hugoycj/DSINE-hub", "DSINE"', norm_src)
            self.assertIn("predictor.infer_tensor(img_t, intrins=K_t.clone())", norm_src)
            self.assertNotIn("predictor.infer_pil(", norm_src)
            self.assertIn("astype(np.int8)", norm_src)
            self.assertIn("np.cross(dx, dy)", norm_src)

            patch_src = (work / "04_splats" / "patch_gsplat_casa3d.py").read_text(encoding="utf-8")
            self.assertIn("def _casa3d_depth_to_normals(", patch_src)
            self.assertIn("torch.linalg.cross(dx, dy, dim=-1)", patch_src)
            self.assertIn("0.08 * d_c", patch_src)
            self.assertIn("normal_loss_lambda", patch_src)
            self.assertIn("pano360_rgb_weight", patch_src)

            train_sh = (work / "04_splats" / "train_3dgut.sh").read_text(encoding="utf-8")
            self.assertIn("precompute_normals.py", train_sh)
            self.assertIn("--normal_dir", train_sh)
            self.assertIn("--normal_loss_lambda 0.0500", train_sh)
            self.assertIn("--normal_start_step 3000", train_sh)

            weights = json.loads((work / "04_splats" / "camera_group_weights.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(weights["pano360_rgb_loss_weight"], 1.15, places=2)

            # Deploy parity: geffnet, COLMAP 4.2.1 OpenGL/GLEW/FAISS deps, and gsplat --no-build-isolation prereqs
            for rel in ("deploy/Dockerfile", "deploy/cloud_bootstrap.sh"):
                deploy_txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
                for needle in (
                    "geffnet",
                    "python3-pip",
                    "libglew-dev",
                    "libopengl-dev",
                    "libglm-dev",
                    "libopenblas-dev",
                    "liblapack-dev",
                    "-DOPENGL_ENABLED=OFF",
                    "-DONNX_ENABLED=OFF",
                    "--recursive",
                    "editables",
                    "rich",
                    "pillow_heif",
                ):
                    self.assertIn(needle, deploy_txt, f"{needle} missing in {rel}")


if __name__ == "__main__":
    unittest.main()
