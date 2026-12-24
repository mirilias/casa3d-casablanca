# Casa3D v1.1.0 ONLINE-MAX — Pipeline 2026 de Reconstruction 3D 360° Hyper-Réaliste de Casablanca (Maarif & Anfa)

Pipeline modulaire open-source **100 % données en ligne** combinant **restauration vidéo temporelle post-SfM ByteDance SeedVR2 (ICLR 2026)**, **ancres photo fixes zéro-compression (Mapillary API v4 + Wikimedia Commons + KartaView API v2.0)**, **alignement multi-vidéos `hloc` (ALIKED + LightGlue + MegaLoc + pont aérien-sol RoMa v2) + COLMAP 4.2 `global_mapper`**, **Gaussian Splatting nouvelle génération (`gsplat` v1.6+ 3DGUT + MCMC + PPISP + Depth Anything 3 + Noyau Photométrique Solaire + Finition Haute-Fréquence LPIPS 512px & Sobel Edge, ou `nv-tlabs/3dgrut` v2.0.0 RT-Core)**, **raffinage génératif 360° NVIDIA Difix3D+ (`nvidia/difix_ref`) + NVIDIA Fixer V2 (Cosmos Predict2)**, et **viewer Web 360° immersif Spark 2.4 + WebXR VR + OGC 3D Tiles 1.1 + Unreal Engine 5.8**.

## Zones pré-configurées (prêtes à lancer)

| ID de zone | Boulevard / Secteur | Profil |
| :--- | :--- | :--- |
| `twin_center_massira` | **Carrefour Twin Center → Bd Al Massira Al Khadra** (Maarif) | **#1 ULTRA / ONLINE-MAX 4K 360°** — 16 sources 4K diurnes cohérentes post-rénovation (5 Hero Core solaire + 3 Drones + 8 Support géométrique) + Mapillary/Wikimedia/KartaView + SeedVR2 (`6.5M` splats en `ultra`, **`10M` splats / `60k` steps / `SeedVR2-7B` / `4×` Difix+Fixer** en `--quality max`) |
| `casa_anfa_cfc` | **Casa Anfa / CFC → Bd de l'Aéropostale & Anfa Park** | **#1 bis Futuriste / POC rapide** — Champion drones 4K HDR + avenues très larges (`4.0M` splats, `30k` steps, extensible en `--quality ultra` ou `--quality max`) |

## Architecture en 8 étapes (`00` → `03b` → `06`)

1. **`s00_osm_prior`** — Empreintes OpenStreetMap (Overpass API + multipolygones `relation["building"]` + repli hors-ligne Casablanca), maillage métrique (`massing_enu.obj`, RUB Y-up) et matrice Cesium 4×4 `ENU → ECEF` (helpers géoïde EGM2008 `+43.3 m`).
2. **`s01_video_ingest`** — Téléchargement **SDR 4K prioritaire** (`[dynamic_range=SDR]`) + détection **`ffprobe` HDR10/HLG** (`zscale`/`libplacebo` float32 → BT.709), support **`--cookies`**, déduplication feux rouges (MAD + optical flow), découpe coupes drone (`_shotNN`), et collecte multi-sources zéro-compression **Mapillary API v4 (`is_pano=false`) + Wikimedia Commons + KartaView API v2.0 (sans clé)** avec ancres `01_ingest/gps_priors_enu.txt`.
3. **`s02_dynamic_mask`** — 3 arbres de masques au format COLMAP `<frame>.jpg.png` via **Grounded-SAM 2** + **SegFormer ADE20K (ciel 0 px)** (`sfm_masks/`, `dynamic_masks/` + `<stem>_mask.png` 3DGRUT, `sky_masks/`).
4. **`s03_pose_align`** — **`hloc` (`ALIKED + LightGlue + MegaLoc top-K=40 + RoMa v2` pont rue↔drone)** + **COLMAP 4.2.1** (`single_view_calibrator` + `view_graph_calibrator` + `colmap global_mapper`), alignement vertical + recalage métrique **RANSAC Sim(3)** sur `sparse/0` **à partir des frames originales intactes** (zéro dérive géométrique).
5. **`s03b_seedvr2_restore`** *(NOUVEAU v1.1.0)* — Restauration vidéo temporelle post-SfM via **ByteDance SeedVR2 (ICLR 2026)** en venv isolé (`/opt/seedvr2_venv`, `--vae_encode_tiled --vae_decode_tiled --color_correction wavelet --batch_size 13 --temporal_overlap 3`). Laisse les photos HD fixes (`cam_stills_*`) 100 % intactes, verrouille les dimensions `(W, H)` exactes au pixel près (intrinsèques COLMAP préservés) et applique un **mix conservateur 72 % restauré / 28 % original** pour effacer la compression YouTube sans jamais sur-accentuer.
6. **`s04_train_3dgut`** — Entraîne automatiquement sur `03b_restored_images/images` (ou repli `01_ingest/images`) via **`gsplat@main`** (`--with_ut --with_eval3d`, MCMC, PPISP `--no-ppisp-use-controller`, Depth Anything 3, perte ciel `alpha → 0`, équilibrage aérien/sol Urban-GS ~33 % drone, coarse-to-fine 1080p→4K) enrichi par :
   - **Noyau Photométrique Solaire** : poids RGB `1.45×–1.5×` sur les 5 vidéos Hero automne 2026 + photos HD fixes, vs `0.35×` sur les vidéos d’autres saisons (qui supervisent à 100 % géométrie + profondeur DA3 sans baver de doubles ombres),
   - **Finition Haute-Fréquence (derniers 28 % des steps)** : perte perceptuelle **LPIPS native-4K sur patchs `512×512`** (`self.lpips.net` stateless, `< 0.8 Go` VRAM) + **perte de contours Sobel 3×3** plein cadre,
   - **Option RT-Core** (`--trainer 3dgrut` / `3dgrt`) : `nv-tlabs/3dgrut` v2.0.0 pour reflets vitrés Twin Center / Tour CFC.
7. **`s05_difix_refine`** — Raffinage génératif **corridor + balayages panoramiques 360° complets (`pano_360_sweep`, 8 caps × 45° sur 4 ancres)** : passes `1..N-1` via **NVIDIA Difix3D+** (`nvidia/difix_ref`, prompt `"remove degradation"`, ancré sur les frames restaurées SeedVR2), passe finale via **NVIDIA Fixer V2 (Cosmos Predict2)** quand le conteneur Docker/poids est présent (avec repli automatique propre sur `nvidia/difix_ref`), + distillation 3D avec perte Sobel.
8. **`s06_export_tiles`** — Pruning ENU Z-up → **Spark 2.4** (rotation exacte `Rx(-90°)` + Wigner-D SH → **SPZ v4**, **SOG v3**, **`.rad` LoD chunked**) + **Cesium OGC 3D Tiles 1.1** + **Unreal Engine 5.8** + **Viewer Web 360° Immersif** (mode **360° Piéton 1.75 m ZQSD/WASD/Flèches**, **Auto-Pan 360°**, **Net 360° `behindFoveate: 0.65`**, slider FOV, plein écran, capture PNG 4K, boussole temps réel et **WebXR VR**).

## Dimensionnement GPU Cloud (`standard` / `ultra` / `max`)

| Profil `--quality` | Résolution / Splats / Steps | Restauration & Raffinage | Pic VRAM | GPU Recommandés |
| :--- | :--- | :--- | :---: | :--- |
| **`max`** *(ONLINE-MAX)* | `3840 px` · **`10.0M` splats** · `60k` steps | `SeedVR2-7B` + LPIPS/Sobel + `4×` Difix/Cosmos Fixer (`128` + `32` vues 360°) | **~53 Go** | **GCP `g4-standard-48` (96 Go + RT)** (~4.6 h, ~9.7 € Flex) · **H100 80 Go** · **A100 80 Go** |
| **`ultra`** *(défaut Twin)* | `3840 px` · **`6.5M` splats** · `45k` steps | `SeedVR2-3B` + LPIPS/Sobel + `3×` Difix3D+/Fixer (`96` + `32` vues 360°) | **~37 Go** | **GCP `g4-standard-48` (96 Go)** · **L40S 48 Go** · **H100 / A100 80 Go** |
| **`standard`** | `1920 px` · `3.5M` splats · `30k` steps | `2×` Difix3D+ (`48` + `32` vues 360°) | **~17 Go** | **RTX 4090 (24 Go)** · **GCP `g2-standard-8` (L4 24 Go)** |

## Démarrage rapide

```bash
# 1. Lister les zones et estimer VRAM / RAM / disque / coût en mode ONLINE-MAX
make zones
make estimate ZONE=twin_center_massira GPU=gcp_g4 QUALITY=max
make estimate ZONE=twin_center_massira GPU=l40s QUALITY=ultra

# 2. Générer le maillage OSM 3D, tous les scripts GPU (00 -> 03b SeedVR2 -> 06) et manifests Spark 2.4 (CPU)
make plan-offline ZONE=twin_center_massira QUALITY=max

# 3. Lancer la suite de tests unitaires
make test

# 4. Provisionner une VM GPU GCP g4-standard-48 (96GB Blackwell + RT cores, hyperdisk-balanced 700GB)
bash deploy/gcp_gpu_vm.sh <GCP_PROJECT_ID> g4 europe-west4-b --flex

# 5. Sur la VM GPU : installer le stack 2026 (incluant /opt/seedvr2_venv et /opt/difix_venv) et lancer en LIVE
bash deploy/cloud_bootstrap.sh twin_center_massira
casa3d run --zone twin_center_massira --quality max --cookies cookies.txt --live

# Variante RT-Core (reflets vitrés Twin Center / Tour CFC via nv-tlabs/3dgrut v2.0.0) :
casa3d run --zone twin_center_massira --quality max --trainer 3dgrut --cookies cookies.txt --live

# 6. Explorer Casablanca en 360° immersif (Spark 2.4 + 360° Piéton ZQSD/WASD + Auto-Pan 360° + WebXR VR)
make viewer PORT=8080
```
