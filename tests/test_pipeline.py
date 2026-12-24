"""Comprehensive automated tests for Casa3D Casablanca 3DGS pipeline."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from casa3d.cli import main as cli_main
from casa3d.config import list_zones, load_zone_config
from casa3d.estimator import estimate_build
from casa3d.geo import (
    enu_to_ecef_matrix_column_major,
    estimate_sim3_umeyama,
    wgs84_to_enu,
)
from casa3d.stages.s01_video_ingest import compute_image_metrics, score_and_select_frames


class TestCasa3DPipeline(unittest.TestCase):
    def test_load_both_curated_casablanca_zones(self) -> None:
        zones = list_zones()
        ids = {z.zone_id for z in zones}
        self.assertIn("twin_center_massira", ids)
        self.assertIn("casa_anfa_cfc", ids)

        twin = load_zone_config("twin_center_massira")
        self.assertGreaterEqual(len(twin.youtube_sources), 6)
        modalities = {s.modality for s in twin.youtube_sources}
        self.assertTrue({"walking", "driving", "drone"}.issubset(modalities))

        cfc = load_zone_config("casa_anfa_cfc")
        self.assertIn("drone", {s.modality for s in cfc.youtube_sources})
        self.assertIn("walking", {s.modality for s in cfc.youtube_sources})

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

    def test_sim3_umeyama_exact_recovery(self) -> None:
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
        # Rot 90 deg around Z: (x, y, z) -> (-y, x, z)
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

    def test_sharpness_scoring_rejects_blur_keeps_crisp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cam_dir = Path(tmp) / "cam_walk"
            cam_dir.mkdir(parents=True)

            # Flat gray blurry image
            blur = Image.new("RGB", (320, 180), (128, 128, 128))
            blur_path = cam_dir / "blur.jpg"
            blur.save(blur_path)

            # High-contrast sharp architectural grid image
            sharp = Image.new("RGB", (320, 180), (160, 170, 180))
            draw = ImageDraw.Draw(sharp)
            for x in range(0, 320, 12):
                draw.rectangle([x, 10, x + 5, 170], fill=(25, 30, 35))
            for y in range(0, 180, 14):
                draw.line([(0, y), (320, y)], fill=(235, 235, 235), width=2)
            sharp_path = cam_dir / "sharp.jpg"
            sharp.save(sharp_path)

            s_blur, _, _ = compute_image_metrics(blur_path)
            s_sharp, _, _ = compute_image_metrics(sharp_path)
            self.assertGreater(s_sharp, s_blur * 10.0 + 50.0)

            results = score_and_select_frames(Path(tmp), min_sharpness=40.0, max_frames=10)
            by_name = {Path(r.path).name: r for r in results}
            self.assertFalse(by_name["blur.jpg"].keep)
            self.assertTrue(by_name["sharp.jpg"].keep)

    def test_estimator_scaling_and_vram(self) -> None:
        e_small = estimate_build(corridor_length_m=300, gpu_key="rtx4090", difix_passes=1)
        e_big = estimate_build(corridor_length_m=1200, gpu_key="h100", difix_passes=2, include_field_360=True)
        self.assertGreater(e_big.estimated_splats, e_small.estimated_splats)
        self.assertLess(e_small.spz_size_mb, e_small.ply_size_mb * 0.15)
        self.assertTrue(e_big.fits_single_gpu)
        self.assertGreater(e_small.estimated_cloud_cost_eur, 0.0)

    def test_end_to_end_cli_dry_run_with_synthetic_frames_and_gcp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "run_twin"
            # Seed synthetic raw frames so ingest + mask stages actively process real images
            raw_walk = work / "01_ingest" / "frames_raw" / "cam_osmo_walk_1"
            raw_drive = work / "01_ingest" / "frames_raw" / "cam_dash_anfa_2026"
            raw_walk.mkdir(parents=True)
            raw_drive.mkdir(parents=True)

            for folder in (raw_walk, raw_drive):
                im = Image.new("RGB", (320, 180), (140, 150, 165))
                d = ImageDraw.Draw(im)
                for x in range(0, 320, 10):
                    d.rectangle([x, 15, x + 4, 165], fill=(30, 35, 40))
                im.save(folder / "frame_0001.jpg")

            # Seed valid GCP file to exercise Sim(3) geo-alignment in Stage 3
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

            # Verify all 7 stage outputs exist and are valid
            self.assertTrue((work / "00_osm_prior" / "massing_enu.obj").is_file())
            self.assertTrue((work / "00_osm_prior" / "buildings.geojson").is_file())
            self.assertTrue((work / "01_ingest" / "harvest_4k.sh").is_file())
            self.assertEqual(len(list((work / "02_masks" / "masks").rglob("*.png"))), 2)
            self.assertTrue((work / "03_poses" / "geo_transform.json").is_file())
            geo_tf = json.loads((work / "03_poses" / "geo_transform.json").read_text())
            self.assertAlmostEqual(geo_tf["scale"], 50.0, places=3)
            self.assertTrue((work / "04_splats" / "train_3dgut.sh").is_file())
            self.assertTrue((work / "05_difix_refine" / "novel_trajectories.json").is_file())
            tileset = json.loads((work / "06_export" / "3dtiles" / "tileset.json").read_text())
            self.assertIn("KHR_gaussian_splatting", tileset["extensionsUsed"])

    def test_ultra_twin_center_sources_stills_and_cookies(self) -> None:
        from casa3d.stages.s01_video_ingest import (
            build_mapillary_v4_query_url,
            build_wikimedia_geosearch_url,
        )

        twin = load_zone_config("twin_center_massira")
        self.assertGreaterEqual(len(twin.youtube_sources), 18)
        self.assertEqual(twin.pipeline.quality_profile, "ultra")
        self.assertEqual(twin.pipeline.max_image_width_px, 3840)
        self.assertEqual(twin.pipeline.gsplat_max_splats, 6_500_000)
        self.assertEqual(twin.pipeline.difix_novel_views, 96)

        mly_url = build_mapillary_v4_query_url(twin)
        self.assertIn("graph.mapillary.com/images", mly_url)
        self.assertIn("min_megapixels=4.0", mly_url)

        wm_url = build_wikimedia_geosearch_url(twin)
        self.assertIn("commons.wikimedia.org/w/api.php", wm_url)
        self.assertIn("geosearch", wm_url)

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "ultra_run"
            fake_cookies = Path(tmp) / "yt_cookies.txt"
            fake_cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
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
            script = (work / "01_ingest" / "harvest_4k.sh").read_text(encoding="utf-8")
            self.assertIn("--cookies", script)
            self.assertIn("3840", script)
            self.assertIn("harvest_stills.py", script)
            self.assertTrue((work / "01_ingest" / "harvest_stills.py").is_file())


if __name__ == "__main__":
    unittest.main()
