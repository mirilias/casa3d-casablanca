# Casa3D v1.0.0 HYPER-REAL — Pipeline 2026 de Reconstruction 3D de Casablanca (Maarif & Anfa)

Pipeline modulaire open-source combinant **Gaussian Splatting nouvelle génération (`gsplat` v1.6+ 3DGUT + MCMC + PPISP + Depth Anything 3, ou `nv-tlabs/3dgrut` v2.0.0 RT-Core)**, **masquage dynamique Grounded-SAM 2 + séparation ciel SegFormer 0 px**, **alignement multi-vidéos `hloc` (ALIKED + LightGlue + MegaLoc + pont aérien-sol RoMa v2) + COLMAP 4.2 `global_mapper`**, **raffinage génératif NVIDIA Difix3D+ (`nvidia/difix_ref`) / Fixer**, **ancrage géospatial OpenStreetMap / RANSAC Sim(3) ENU Z-up** et **streaming Web Spark 2.4 (`.rad` LoD / `.spz` v4) + OGC 3D Tiles 1.1 + Unreal Engine 5.8**.

## Zones pré-configurées (prêtes à lancer)

| ID de zone | Boulevard / Secteur | Profil |
| :--- | :--- | :--- |
| `twin_center_massira` | **Carrefour Twin Center → Bd Al Massira Al Khadra** (Maarif) | **#1 ULTRA 4K** — 16 sources 4K diurnes cohérentes post-rénovation (2025–2026) + drones + Mapillary v4 & Wikimedia (`6.5M` splats, `45k` steps, `3×` Difix3D+) |
| `casa_anfa_cfc` | **Casa Anfa / CFC → Bd de l'Aéropostale & Anfa Park** | **#1 bis Futuriste / POC rapide** — Champion drones 4K HDR + avenues très larges (`4.0M` splats, `30k` steps, extensible en `--quality ultra`) |

## Architecture en 7 étapes (`00` → `06`)

1. **`s00_osm_prior`** — Télécharge les empreintes OpenStreetMap (Overpass API avec support multipolygones `relation["building"]` + repli hors-ligne sur les repères calibrés de Casablanca), extrude le maillage métrique (`massing_enu.obj`, Three.js RUB Y-up), et calcule la matrice Cesium 4×4 `ENU → ECEF` (avec helpers géoïde EGM2008 Casablanca `+43.3 m`).
2. **`s01_video_ingest`** — Télécharge en préférence **SDR 4K** (`[dynamic_range=SDR]`) avec détection automatique **`ffprobe` HDR10/HLG (`smpte2084` / `arib-std-b67`)** → tonemapping float32 `zscale`/`libplacebo` BT.709 (sans `--force-keyframes-at-cuts`, sorties `%(ext)s`), supporte **`--cookies`** sur VM Cloud, déduplique les arrêts feux rouges (MAD + optical flow), découpe les coupes de montage drone (`_shotNN`), et collecte les photos perspective **Mapillary API v4 (`is_pano=false`)** + **Wikimedia Commons** avec ancres métriques `01_ingest/gps_priors_enu.txt`.
3. **`s02_dynamic_mask`** — Génère 3 arbres de masques au format exact COLMAP `<frame>.jpg.png` via **Grounded-SAM 2** (`threshold=` compatible `transformers >= 4.55`, sans `windshield` ni `sky`) + **SegFormer ADE20K (ciel 0 px)** :
   - `02_masks/sfm_masks/` (`255` = statique, `0` = dynamique + capot + watermarks + ciel 0 px),
   - `02_masks/dynamic_masks/` (`255` = supervisé, `0` = dynamique + ombres + capot + watermarks, + liens `<stem>_mask.png` pour 3DGRUT),
   - `02_masks/sky_masks/` (`255` = ciel 0 px, `0` = non-ciel, pour perte `alpha → 0`).
4. **`s03_pose_align`** — Extrait et apparie les vues hétérogènes via **`hloc` (`ALIKED + LightGlue + MegaLoc top-K=40 + RoMa v2` pont rue↔drone)** puis reconstruit en **COLMAP 4.2.1** (`single_view_calibrator` + `view_graph_calibrator` + `colmap global_mapper` — GLOMAP intégré, sans `exhaustive_matcher`), avec alignement vertical, `model_aligner` ENU et recalage métrique **RANSAC Sim(3)** appliqué directement sur `sparse/0` (`apply_sim3_to_colmap_sparse`).
5. **`s04_train_3dgut`** — Entraîne en mode **`gsplat@main`** (`--with_ut --with_eval3d`, MCMC, `--post_processing ppisp --no-ppisp-use-controller`, `--disable_viewer --packed --sh_fp16 --visible_adam`, Depth Anything 3 `DA3METRIC-LARGE`, perte ciel `alpha → 0`, équilibrage aérien/sol Urban-GS ~33 % drone, coarse-to-fine 1080p→4K, inversion Sim(3)+SH → ENU Z-up, export `latest_splat.json`) **ou** via **`--trainer 3dgrut` / `3dgrt`** (`nv-tlabs/3dgrut` v2.0.0 RT-Core pour reflets vitrés réalistes sur Twin Center / Tour CFC).
6. **`s05_difix_refine`** — Boucle complète **NVIDIA Difix3D+** (`DifixPipeline` sur `nvidia/difix_ref`, prompt `"remove degradation"`, venv isolé `/opt/difix_venv` `diffusers==0.25.1`) sur 96 vues virtuelles le long de l'axe du boulevard (3 passes en ULTRA), distillation 3D (+5 000 steps/passe) et export ENU Z-up (`05_difix_refine/refined_splat.json`).
7. **`s06_export_tiles`** — Nettoie le PLY canonique ENU Z-up (`transform_enu_to_rub_ply.py` : NaN, opacité `< 0.05`, plafond 135 m, clamp `|xyz| < 2046 m` anti-wrap SPZ) puis produit 3 branches dédiées :
   - **Web Spark 2.4** : rotation exacte `Rx(-90°)` ENU Z-up → RUB Y-up (positions, quaternions, SH Wigner-D l=1..3) → **SPZ v4**, **SOG v3**, **`.rad` LoD chunked** (`build-lod --quality --rad-chunked`) + synchronisation automatique vers `viewer/assets/<zone_id>/`,
   - **Cesium OGC 3D Tiles 1.1** : `tileset.json` conforme `3DTILES_content_gltf` (`KHR_gaussian_splatting` + `KHR_gaussian_splatting_compression_spz_2`) tuilé directement sur le PLY ENU Z-up,
   - **Unreal Engine 5.5–5.8+** : recette `ue5_import_recipe.json` (Cesium for Unreal v2.x, XGRIDS LCC, Volinga 0.11+, XScene).

## Dimensionnement GPU Cloud (ULTRA 4K vs Standard 1080p)

En profil **`--quality ultra`** (`3840 px`, `6.5M` splats, `45 000` steps, `3×` Difix3D+), le pic VRAM atteint **~36.1 Go** : les GPU 24 Go (RTX 4090 / GCP L4) sont réservés au mode **`--quality standard`** (1080p / ≤ 3.5M splats).

| Profil `--gpu` | Instance / GPU | VRAM | RT Cores (3DGRUT) | Recommandation |
| :--- | :--- | :--- | :---: | :--- |
| **`gcp_g4`** *(défaut)* | **GCP `g4-standard-48`** (RTX PRO 6000 Blackwell, `hyperdisk-balanced`, `europe-west4-b`) | **96 Go** | ✅ | **#1 Recommandé ULTRA 4K & 3DGRUT** (~2.6 h, ~5.40 € Flex-Start) |
| **`l40s`** | **NVIDIA L40S** (RunPod / Vast.ai / Neo-Cloud) | **48 Go** | ✅ | **#1 Budget ULTRA 4K & 3DGRUT** (~4.6 h, ~5.20 €) |
| **`h100`** | **NVIDIA H100 80GB SXM** (`a3-highgpu-1g` Spot/Flex sur GCP) | **80 Go** | ❌ | ULTRA 4K ultra-rapide en `gsplat` |
| **`a100` / `gcp_a100_80`** | **NVIDIA A100 80GB** (`a2-ultragpu-1g` sur GCP) | **80 Go** | ❌ | ULTRA 4K stable en `gsplat` |
| **`rtx4090` / `gcp_l4`** | **RTX 4090 / GCP `g2-standard-8` (L4)** | **24 Go** | ✅ | Mode **`--quality standard`** (1080p / ≤ 3.5M splats) uniquement |

## Démarrage rapide

```bash
# 1. Lister les zones et estimer VRAM / RAM / disque / coût GPU Cloud
make zones
make estimate ZONE=twin_center_massira GPU=gcp_g4
make estimate ZONE=twin_center_massira GPU=l40s

# 2. Générer le maillage OSM 3D, tous les scripts GPU et les manifests Spark 2.4 (CPU)
make plan-offline ZONE=twin_center_massira
make plan-offline ZONE=casa_anfa_cfc

# 3. Lancer la suite de tests unitaires
make test

# 4. Provisionner une VM GPU GCP g4-standard-48 (96GB Blackwell + RT cores, hyperdisk-balanced)
bash deploy/gcp_gpu_vm.sh <GCP_PROJECT_ID> g4 europe-west4-b --flex

# 5. Sur la VM GPU (GCP G4 / L40S / H100) : installer le stack 2026 et lancer en LIVE
bash deploy/cloud_bootstrap.sh twin_center_massira
casa3d run --zone twin_center_massira --quality ultra --cookies cookies.txt --live

# Variante RT-Core (reflets vitrés Twin Center / Tour CFC via nv-tlabs/3dgrut v2.0.0) :
casa3d run --zone twin_center_massira --quality ultra --trainer 3dgrut --cookies cookies.txt --live

# Variante GPU 24 Go (RTX 4090 / GCP L4) :
casa3d run --zone twin_center_massira --quality standard --cookies cookies.txt --live

# 6. Explorer le boulevard dans le visualiseur Web Cinema (Spark 2.4 + Three.js r180 + Ciel Casablanca)
make viewer PORT=8080
```
