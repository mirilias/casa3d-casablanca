# Casa3D — Pipeline 2026 de Reconstruction 3D Hyper-Réaliste de Casablanca (Maarif & Anfa)

Pipeline modulaire open-source combinant **Gaussian Splatting nouvelle génération (gsplat v1.6 + NVIDIA 3DGUT + MCMC + PPISP)**, **masquage dynamique Grounded-SAM 2**, **alignement multi-vidéos GLOMAP / VGGT**, **raffinage génératif NVIDIA Difix3D+ / Fixer**, **ancrage géospatial OpenStreetMap / Sim(3)** et **streaming Web Spark 2.0 / OGC 3D Tiles 2.0 (SPZ)**.

## Zones pré-configurées (prêtes à lancer)

| ID de zone | Boulevard / Secteur | Profil |
| :--- | :--- | :--- |
| `twin_center_massira` | **Carrefour Twin Center → Bd Al Massira Al Khadra** (Maarif) | **#1 WoW Iconique** — Tours jumelles + forte densité *walking tours 4K HDR* + drones |
| `casa_anfa_cfc` | **Casa Anfa / CFC → Bd de l'Aéropostale & Anfa Park** | **#1 bis Futuriste / POC rapide** — Champion drones 4K HDR + avenues très larges |

## Architecture en 7 étapes (`00` → `06`)

1. **`s00_osm_prior`** — Télécharge les empreintes OpenStreetMap (Overpass API, avec repli hors-ligne sur les repères calibrés de Casablanca), extrude un maillage 3D métrique (`massing_enu.obj`) et calcule la matrice Cesium 4×4 `ENU → ECEF`.
2. **`s01_video_ingest`** — Génère et exécute le téléchargement ciblé par segments 4K (`yt-dlp` + `ffmpeg`), puis filtre automatiquement le flou de mouvement et la surexposition tout en séparant chaque vidéo par `camera_group`.
3. **`s02_dynamic_mask`** — Génère des masques binaires compatibles COLMAP via **Grounded-SAM 2** (`car`, `bus`, `motorcycle`, `pedestrian`, `windshield`, `sky`) + dilatation de sécurité + masquage automatique du capot sur les *driving tours*.
4. **`s03_pose_align`** — Aligne des caméras hétérogènes (piéton + voiture + vélo + drone) via **COLMAP + GLOMAP** (ou **VGGT-X** sur jonctions difficiles) et recalage métrique **Sim(3) Umeyama** sur les coordonnées réelles ENU de Casablanca.
5. **`s04_train_3dgut`** — Entraîne le modèle avec **`gsplat` (NVIDIA 3DGUT `--with_ut --with_eval3d` + MCMC + grille d'apparence / PPISP + supervision de profondeur)** pour gérer les optiques grand-angle YouTube, les reflets vitrés et les différences d'éclairage.
6. **`s05_difix_refine`** — Génère 48 trajectoires virtuelles perturbées (trottoirs, façades obliques, pont aérien-sol) et applique **NVIDIA Difix3D+ / Fixer** (diffusion en 1 étape) avant distillation 3D.
7. **`s06_export_tiles`** — Nettoie les *floaters*, compresse le `.ply` en **Niantic `.spz` (-90 %)**, produit un **`tileset.json` OGC 3D Tiles 2.0** géoréférencé, la recette **Unreal Engine 5**, et synchronise le visualiseur Web **Spark 2.0**.

## Démarrage rapide

```bash
# 1. Lister les zones et estimer le coût GPU Cloud (ex: RTX 4090 ~0.60€/h)
make zones
make estimate ZONE=twin_center_massira GPU=rtx4090

# 2. Générer le maillage OSM 3D, tous les scripts GPU et les manifests du viewer (CPU)
make plan ZONE=twin_center_massira
make plan ZONE=casa_anfa_cfc

# 3. Lancer la suite de tests unitaires
make test

# 4. Sur une machine GPU (RTX 4090 / A100 / H100) ou RunPod :
bash deploy/cloud_bootstrap.sh twin_center_massira
make live ZONE=twin_center_massira

# 5. Explorer le boulevard dans le visualiseur Web 3D (Spark 2.0 + OSM 3D)
make viewer PORT=8080
```
