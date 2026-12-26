# Casa3D × Chajarati — Guide Projet Blender 4.2 & Unreal Engine 5

## Contenu du pack livré (`blender_twin/output/`)
- **`Casablanca_TwinCenter_100m_Hero.blend`** *(111 Mo, 54 textures PBR 2K & enseignes HD intégrées)* : scène maître 1:1 en mètres (ENU plat `Z = 0`, 84 objets modulaires, 49 624 polygones, 7 caméras pré-calées, éclairage Jour + Golden Hour HDRI).
- **`ue5_export/`** :
  - `Casablanca_TwinCenter_100m_FULL.fbx` *(import en 1 clic dans UE5)*
  - `Casablanca_TwinCenter_100m_Hero.glb` *(glTF 2.0 PBR complet pour UE 5.4/5.5)*
  - **7 modules FBX séparés** (`01_Ground_Roads_Sidewalks.fbx` → `07_Street_Furniture_Props.fbx`) pour remplacer ou raffiner chaque catégorie indépendamment (ex. remplacer les palmiers par des assets *Fab / Quixel Megascans* ou les voitures par des véhicules *City Sample*).
  - `textures/` *(toutes les textures PBR 2K Diffuse/Roughness/Normal + enseignes 2K extraites)*.
- **`chajarati_trees_ue5.json` & `chajarati_trees_ue5.csv`** : table des **24 palmiers & fosses Chajarati** (`id`, `mesh_name`, `pit_mesh_name`, `species`, `x_enu_m`, `y_enu_m`, `lat`, `lon`, `height_m`, `trunk_cm`, `pit_size_m`, `status`, `zone`) prête à importer en `DataTable` Unreal Engine 5.

---

## Ouverture dans Blender 4.2+ (PC ou Mac)
1. Télécharger **Blender 4.2 LTS** (gratuit sur blender.org) et ouvrir `Casablanca_TwinCenter_100m_Hero.blend`.
2. Toutes les textures sont déjà empaquetées dans le `.blend`. Passer la vue 3D en mode **Rendered** (`Z → Rendered`) avec **Cycles**.
3. Utiliser l'Outliner (en haut à droite) pour isoler ou éditer chaque couche :
   - `01_Ground_Roads_Sidewalks` — chaussée, bordures granit, passages piétons bordeaux.
   - `02_TwinCenter_Complex` — Tour Ouest (115 m), Tour Est Kenzi (115 m), Podium & atrium.
   - `03_Hero_Buildings_North` — *Zara*, *Aldo*, *Planet Sport*, *LC Waikiki*, *Les Belles Résidences*, *Winxo*.
   - `04_Hero_Buildings_South` — *Venezia Ice*, *Intimissimi / Sidi Ali*, *Casablanca Center*, *MAC*.
   - `05_Context_City_Skyline` — 103 immeubles réels OpenStreetMap (horizon continu).
   - `06_Chajarati_Trees_Pits` — 24 palmiers `SM_Chajarati_Tree_001..024` + 24 fosses `SM_Chajarati_Pit_001..024`.
   - `07_Street_Furniture_Props` — lampadaires, feux, drapeau marocain, parasols, Petits Taxis rouges & berlines.

---

## Import & Hyper-Réalisme dans Unreal Engine 5 (5.4 / 5.5)
1. Créer un projet **UE5 → Architecture → Blank** (avec **Starter Content** désactivé, **Ray Tracing** activé si GPU RTX).
2. Glisser **`Casablanca_TwinCenter_100m_Hero.glb`** (recommandé en UE 5.4+ pour conserver tous les matériaux PBR) ou les **7 modules `.fbx`** dans le Content Browser :
   - Cocher **Build Nanite** sur les bâtiments, voirie et fosses (laisser Nanite décoché sur les palmes alpha-clip ou activer *Preserve Area*).
   - Laisser l'échelle à `1.0` (1 unité Blender = 1 m = 100 cm UE5).
3. **Lumière réelle de Casablanca :**
   - Activer le plugin **Sun Position Calculator** (`Lat = 33.5867`, `Lon = -7.6322`, UTC+1).
   - Vérifier que **Lumen Global Illumination** et **Lumen Reflections** sont actifs dans *Project Settings → Rendering* pour les reflets temps réel dans le verre des tours Twin Center et des vitrines.
4. **Upgrade photo-scanné gratuit via Fab (optionnel) :**
   - Remplacer les palmiers par des *Washingtonia robusta / Phoenix* haute densité de **Fab / Quixel** aux coordonnées exactes de `chajarati_trees_ue5.csv`.
   - Remplacer les voitures par des véhicules *City Sample* (gratuit sur Fab) en appliquant un matériau rouge brillant sur les Petits Taxis.
5. **Couche interactive Chajarati (Blueprints) :**
   - Créer une Struct `S_ChajaratiTree` correspondant aux colonnes de `chajarati_trees_ue5.csv`, puis importer le CSV en **DataTable `DT_ChajaratiTrees`**.
   - Créer un Blueprint `BP_TreeInspector` avec un `LineTraceByChannel` au clic souris : lorsqu'un acteur nommé `SM_Chajarati_Tree_*` ou `SM_Chajarati_Pit_*` est touché, lire la ligne correspondante dans `DT_ChajaratiTrees` et afficher un **UMG Widget** (fiche arbre, état sanitaire, bouton *Signaler intervention*).
