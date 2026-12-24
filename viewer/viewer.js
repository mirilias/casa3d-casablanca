/**
 * Casa3D Production Cinema Web Viewer — Three.js r180 + World Labs Spark 2.4
 * (.rad chunked paged LoD / .spz v4 / .sog / .ply) + Physical Casablanca Sky + Hybrid PBR Layers.
 *
 * Canonical viewer coordinate frame: Three.js RUB Y-up (X = East, Y = Up, Z = -North, meters).
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { Sky } from 'three/addons/objects/Sky.js';

let SparkRenderer = null;
let SplatMesh = null;
let dyno = null;
try {
  const sparkMod = await import('@sparkjsdev/spark');
  SparkRenderer = sparkMod.SparkRenderer;
  SplatMesh = sparkMod.SplatMesh;
  dyno = sparkMod.dyno || null;
} catch (err) {
  console.warn('Spark 2.4 module unavailable (offline mode?): OSM 3D massing & Sky still active.', err);
}

const host = document.getElementById('canvas-host');
const hudPanel = document.getElementById('hud-panel');
const restoreHudBtn = document.getElementById('restore-hud');
const zoneSelect = document.getElementById('zone-select');
const presetContainer = document.getElementById('preset-buttons');
const statusEl = document.getElementById('status-text');
const modeEl = document.getElementById('mode-text');
const compassEl = document.getElementById('compass-text');
const navHintEl = document.getElementById('nav-hint');
const dropzone = document.getElementById('dropzone');
const toggleOsmBtn = document.getElementById('toggle-osm');
const toggleWireBtn = document.getElementById('toggle-wire');
const toggleDofBtn = document.getElementById('toggle-dof');
const toggleAcesBtn = document.getElementById('toggle-aces');
const toggleHazeBtn = document.getElementById('toggle-haze');
const toggleHybridBtn = document.getElementById('toggle-hybrid');
const toggleFlipBtn = document.getElementById('toggle-flip');
const toggleAutoPanBtn = document.getElementById('toggle-autopan');
const toggleSharp360Btn = document.getElementById('toggle-sharp360');
const toggleFullscreenBtn = document.getElementById('toggle-fullscreen');
const toggleHudBtn = document.getElementById('toggle-hud');
const fovSlider = document.getElementById('fov-slider');
const fovValueEl = document.getElementById('fov-value');
const btnSnapshot = document.getElementById('btn-snapshot');
const btnVr = document.getElementById('btn-vr');

// Spark 2.4 performance best practice: antialias: false (MSAA hurts fill-rate on millions of splats)
const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
// Default NoToneMapping avoids double-tonemapping SDR-trained YouTube 3DGS splats; ACES toggleable in HUD
renderer.toneMapping = THREE.NoToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.xr.enabled = true;
host.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(54, window.innerWidth / window.innerHeight, 0.2, 4500);
camera.rotation.order = 'YXZ';
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.maxPolarAngle = Math.PI * 0.495;
controls.autoRotateSpeed = 1.15;

// Spark 2.4 REQUIREMENT: explicitly instantiate SparkRenderer and add it to the scene!
// Sharp 360° default raises behindFoveate + lodSplatScale so 360° spins stay instantaneously crisp.
let sharp360Enabled = true;
let sparkRenderer = null;
if (SparkRenderer) {
  sparkRenderer = new SparkRenderer({
    renderer,
    pagedExtSplats: true,
    lodSplatScale: 2.0,
    behindFoveate: 0.65,
    blurAmount: 0.25,
    focalDistance: 0.0,
    apertureAngle: 0.0,
  });
  scene.add(sparkRenderer);
}

// Physical Atlantic sky dome (Casablanca 33.586 deg N, -7.632 deg W)
const sky = new Sky();
sky.scale.setScalar(4500);
scene.add(sky);
const pmremGenerator = new THREE.PMREMGenerator(renderer);
let currentSkyEnvMap = null;
let currentSplatEnvMap = null;

// Lighting rig (for OSM massing & hybrid PBR asphalt / glass overlays)
const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x334155, 1.0);
const sunLight = new THREE.DirectionalLight(0xfff7ed, 2.0);
sunLight.position.set(180, 260, 120);
scene.add(hemiLight, sunLight);

// Metric compass grid (auto-hidden once real 3DGS splat loads)
const grid = new THREE.GridHelper(900, 90, 0x38bdf8, 0x1e293b);
grid.position.y = -0.05;
scene.add(grid);

// Viewer state
let currentOsmGroup = null;
let currentSplatMesh = null;
let currentHybridGroup = null;
let currentBlobUrl = null;
let currentManifest = null;
let currentMoodKey = 'day';
let navMode = 'orbit'; // 'orbit' | 'walk360'
let autoPan360 = false;
let wireframeEnabled = false;
let dofEnabled = false;
let acesEnabled = false;
let hazeEnabled = true;
let hybridPbrEnabled = false;
let flip180Enabled = false;
let hudHidden = false;
let animTargetPos = null;
let animTargetLook = null;

// 360° Walk / Free-Look state (full 0..360° yaw + -82°..+85° pitch, AZERTY ZQSD + QWERTY WASD + Arrows)
let walkYaw = 0.0;
let walkPitch = 0.0;
let isDragging360 = false;
let lastPointerX = 0;
let lastPointerY = 0;
const keysPressed = new Set();
const _clock = new THREE.Clock();
const _fwdVec = new THREE.Vector3();
const _rightVec = new THREE.Vector3();
const _lookEuler = new THREE.Euler(0, 0, 0, 'YXZ');

// Cancel camera preset flight immediately when the user grabs OrbitControls
controls.addEventListener('start', () => {
  animTargetPos = null;
  animTargetLook = null;
});

// Casablanca Atlantic atmospheric & lighting moods
const MOODS = {
  day: {
    elevationDeg: 46,
    azimuthDeg: 152,
    turbidity: 3.2,
    rayleigh: 1.35,
    mieCoefficient: 0.0045,
    mieDirectionalG: 0.82,
    fogColor: 0xcfe4f7,
    hazeRgb: new THREE.Vector3(0.78, 0.87, 0.96),
    hazeDensity: 0.00055,
    heightFalloff: 0.012,
    hazeStrength: 0.42,
    splatTint: new THREE.Color(1.0, 1.0, 1.0),
    sunColor: 0xfffaf0,
    sunIntensity: 2.1,
    hemiSky: 0xbae6fd,
    hemiGround: 0x334155,
    exposureNoTm: 1.0,
    exposureAces: 1.02,
  },
  golden: {
    elevationDeg: 6.5,
    azimuthDeg: 262,
    turbidity: 8.5,
    rayleigh: 2.8,
    mieCoefficient: 0.009,
    mieDirectionalG: 0.90,
    fogColor: 0xe8a878,
    hazeRgb: new THREE.Vector3(0.92, 0.67, 0.46),
    hazeDensity: 0.00105,
    heightFalloff: 0.014,
    hazeStrength: 0.52,
    splatTint: new THREE.Color(1.08, 0.94, 0.80),
    sunColor: 0xffa94d,
    sunIntensity: 2.5,
    hemiSky: 0xfde68a,
    hemiGround: 0x2c1b18,
    exposureNoTm: 1.0,
    exposureAces: 1.06,
  },
  night: {
    elevationDeg: -3.5,
    azimuthDeg: 275,
    turbidity: 1.6,
    rayleigh: 0.35,
    mieCoefficient: 0.002,
    mieDirectionalG: 0.72,
    fogColor: 0x0b1326,
    hazeRgb: new THREE.Vector3(0.06, 0.10, 0.21),
    hazeDensity: 0.00135,
    heightFalloff: 0.010,
    hazeStrength: 0.60,
    splatTint: new THREE.Color(0.60, 0.70, 0.92),
    sunColor: 0x60a5fa,
    sunIntensity: 0.65,
    hemiSky: 0x1e3a5f,
    hemiGround: 0x070b14,
    exposureNoTm: 0.96,
    exposureAces: 0.98,
  },
};

// Shared Spark 2.4 dyno uniforms for real-time coastal haze + mood grading on splats
const dynoState = {
  camPos: null,
  hazeColor: null,
  moodTint: null,
  hazeDensity: null,
  heightFalloff: null,
  hazeStrength: null,
  modifier: null,
};

function ensureDynoAtmosphereModifier() {
  if (dynoState.modifier) return dynoState.modifier;
  if (!dyno || !dyno.dynoBlock || !dyno.Dyno || !dyno.Gsplat || !dyno.dynoVec3 || !dyno.dynoFloat) {
    return null;
  }
  try {
    dynoState.camPos = dyno.dynoVec3(new THREE.Vector3());
    dynoState.hazeColor = dyno.dynoVec3(MOODS.day.hazeRgb.clone());
    dynoState.moodTint = dyno.dynoVec3(new THREE.Vector3(1, 1, 1));
    dynoState.hazeDensity = dyno.dynoFloat(MOODS.day.hazeDensity);
    dynoState.heightFalloff = dyno.dynoFloat(MOODS.day.heightFalloff);
    dynoState.hazeStrength = dyno.dynoFloat(MOODS.day.hazeStrength);

    dynoState.modifier = dyno.dynoBlock(
      { gsplat: dyno.Gsplat },
      { gsplat: dyno.Gsplat },
      ({ gsplat }) => {
        const block = new dyno.Dyno({
          inTypes: {
            gsplat: dyno.Gsplat,
            camPos: 'vec3',
            hazeColor: 'vec3',
            moodTint: 'vec3',
            hazeDensity: 'float',
            heightFalloff: 'float',
            hazeStrength: 'float',
          },
          outTypes: { gsplat: dyno.Gsplat },
          globals: () => [
            dyno.unindent(`
              void casaAtmosphereModifier(
                inout Gsplat s,
                vec3 camPos,
                vec3 hazeColor,
                vec3 moodTint,
                float hazeDensity,
                float heightFalloff,
                float hazeStrength
              ) {
                float dist = length(s.center - camPos);
                float hAtten = exp(-max(s.center.y, 0.0) * heightFalloff);
                float fogAmt = clamp((1.0 - exp(-dist * hazeDensity)) * hAtten * hazeStrength, 0.0, 0.65);
                vec3 graded = clamp(s.rgba.rgb * moodTint, 0.0, 1.5);
                s.rgba.rgb = mix(graded, hazeColor, fogAmt);
              }
            `),
          ],
          statements: ({ inputs, outputs }) =>
            dyno.unindentLines(`
              ${outputs.gsplat} = ${inputs.gsplat};
              casaAtmosphereModifier(
                ${outputs.gsplat},
                ${inputs.camPos},
                ${inputs.hazeColor},
                ${inputs.moodTint},
                ${inputs.hazeDensity},
                ${inputs.heightFalloff},
                ${inputs.hazeStrength}
              );
            `),
        });
        return block.apply({
          gsplat,
          camPos: dynoState.camPos,
          hazeColor: dynoState.hazeColor,
          moodTint: dynoState.moodTint,
          hazeDensity: dynoState.hazeDensity,
          heightFalloff: dynoState.heightFalloff,
          hazeStrength: dynoState.hazeStrength,
        });
      }
    );
    return dynoState.modifier;
  } catch (err) {
    console.warn('Spark dyno atmospheric modifier fallback to SplatMesh.recolor:', err);
    dynoState.modifier = null;
    return null;
  }
}

function enuToThree([east, north, up]) {
  return new THREE.Vector3(east, up, -north);
}

function wgs84ApproxToEnu(lat, lon, origin) {
  const latRad = THREE.MathUtils.degToRad(origin.lat);
  const east = (lon - origin.lon) * 111320.0 * Math.cos(latRad);
  const north = (lat - origin.lat) * 111320.0;
  return [east, north, 0.0];
}

function syncAtmosphereToSplat() {
  const m = MOODS[currentMoodKey] || MOODS.day;
  if (dynoState.modifier) {
    dynoState.hazeColor.value.copy(m.hazeRgb);
    dynoState.moodTint.value.set(m.splatTint.r, m.splatTint.g, m.splatTint.b);
    dynoState.hazeDensity.value = m.hazeDensity;
    dynoState.heightFalloff.value = m.heightFalloff;
    dynoState.hazeStrength.value = hazeEnabled ? m.hazeStrength : 0.0;
    if (currentSplatMesh) {
      // Keep base recolor neutral when dyno handles tint + haze
      currentSplatMesh.recolor.setRGB(1, 1, 1);
      if (typeof currentSplatMesh.updateVersion === 'function') {
        currentSplatMesh.updateVersion();
      }
    }
  } else if (currentSplatMesh) {
    currentSplatMesh.recolor.copy(m.splatTint);
  }
}

function updateSkyEnvMap() {
  const skyScene = new THREE.Scene();
  const skyClone = new Sky();
  skyClone.scale.setScalar(1000);
  const srcU = sky.material.uniforms;
  const dstU = skyClone.material.uniforms;
  dstU.turbidity.value = srcU.turbidity.value;
  dstU.rayleigh.value = srcU.rayleigh.value;
  dstU.mieCoefficient.value = srcU.mieCoefficient.value;
  dstU.mieDirectionalG.value = srcU.mieDirectionalG.value;
  dstU.sunPosition.value.copy(srcU.sunPosition.value);
  skyScene.add(skyClone);

  const prev = currentSkyEnvMap;
  currentSkyEnvMap = pmremGenerator.fromScene(skyScene, 0.04).texture;
  if (prev) prev.dispose();

  if (!currentSplatEnvMap) {
    applyEnvMapToHybrid(currentSkyEnvMap);
  }
}

function applyEnvMapToHybrid(envMap) {
  if (!currentHybridGroup || !envMap) return;
  currentHybridGroup.traverse((child) => {
    if (child.isMesh && child.material && 'envMap' in child.material) {
      child.material.envMap = envMap;
      child.material.needsUpdate = true;
    }
  });
}

async function refreshSplatEnvMap() {
  if (!sparkRenderer || !currentSplatMesh || typeof sparkRenderer.renderEnvMap !== 'function') {
    return;
  }
  try {
    const prev = currentSplatEnvMap;
    currentSplatEnvMap = await sparkRenderer.renderEnvMap({
      scene,
      worldCenter: new THREE.Vector3(0, 35, 0),
    });
    if (prev && prev !== currentSplatEnvMap) prev.dispose();
    applyEnvMapToHybrid(currentSplatEnvMap);
  } catch (err) {
    console.warn('Spark renderEnvMap skipped (fallback to sky PMREM):', err);
  }
}

function applyToneMapping() {
  const m = MOODS[currentMoodKey] || MOODS.day;
  if (acesEnabled) {
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = m.exposureAces;
  } else {
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.toneMappingExposure = m.exposureNoTm;
  }
}

function applyMood(moodKey) {
  currentMoodKey = MOODS[moodKey] ? moodKey : 'day';
  const m = MOODS[currentMoodKey];

  const phi = THREE.MathUtils.degToRad(90 - m.elevationDeg);
  const theta = THREE.MathUtils.degToRad(m.azimuthDeg);
  const sunVec = new THREE.Vector3().setFromSphericalCoords(1, phi, theta);

  const u = sky.material.uniforms;
  u.turbidity.value = m.turbidity;
  u.rayleigh.value = m.rayleigh;
  u.mieCoefficient.value = m.mieCoefficient;
  u.mieDirectionalG.value = m.mieDirectionalG;
  u.sunPosition.value.copy(sunVec);

  scene.background = currentMoodKey === 'night' ? new THREE.Color(0x060a16) : null;
  scene.fog = hazeEnabled ? new THREE.FogExp2(m.fogColor, m.hazeDensity) : null;

  sunLight.color.setHex(m.sunColor);
  sunLight.intensity = m.sunIntensity;
  sunLight.position.copy(sunVec).multiplyScalar(320);
  hemiLight.color.setHex(m.hemiSky);
  hemiLight.groundColor.setHex(m.hemiGround);

  applyToneMapping();
  updateSkyEnvMap();
  syncAtmosphereToSplat();
}

function createAsphaltMicroRoughnessTexture() {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(size, size);
  let seed = 1337;
  for (let i = 0; i < img.data.length; i += 4) {
    seed = (seed * 16807) % 2147483647;
    const grain = 155 + (seed % 85);
    img.data[i] = grain;
    img.data[i + 1] = grain;
    img.data[i + 2] = grain;
    img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(36, 36);
  return tex;
}

function disposeHybridGroup() {
  if (!currentHybridGroup) return;
  scene.remove(currentHybridGroup);
  currentHybridGroup.traverse((child) => {
    if (child.isMesh) {
      child.geometry?.dispose();
      if (child.material) {
        child.material.roughnessMap?.dispose();
        child.material.dispose();
      }
    }
  });
  currentHybridGroup = null;
}

function buildHybridPbrOverlays(manifest) {
  disposeHybridGroup();
  const group = new THREE.Group();
  group.name = 'casa_hybrid_pbr_overlays';

  // 1. Subtle PBR micro-roughness road specular plane along the corridor (enhances masked-car asphalt)
  const lengthM = Math.max(manifest.corridor_length_m || 450, 250);
  const widthM = Math.max(manifest.corridor_width_m || 90, 45);
  const roughTex = createAsphaltMicroRoughnessTexture();
  const roadGeo = new THREE.PlaneGeometry(lengthM * 1.15, widthM * 0.9);
  const roadMat = new THREE.MeshStandardMaterial({
    color: 0x1e2430,
    roughness: 0.42,
    roughnessMap: roughTex,
    metalness: 0.12,
    envMap: currentSplatEnvMap || currentSkyEnvMap,
    envMapIntensity: 0.85,
    transparent: true,
    opacity: 0.16,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
  });
  const roadMesh = new THREE.Mesh(roadGeo, roadMat);
  roadMesh.rotation.x = -Math.PI / 2;
  // Align roughly along Bd Al Massira NE-SW corridor bearing (~44 deg)
  roadMesh.rotation.z = THREE.MathUtils.degToRad(44);
  roadMesh.position.set(0, 0.04, 0);
  group.add(roadMesh);

  // 2. Subtle Fresnel curtain-wall glass reflection shells on hero skyscrapers (Twin Center / Tour CFC)
  const origin = manifest.origin_wgs84;
  (manifest.landmarks || []).forEach((lm) => {
    if (lm.category !== 'skyscraper' || !origin) return;
    const [e, n] = wgs84ApproxToEnu(lm.lat, lm.lon, origin);
    const w = (lm.footprint_m?.[0] || 28) + 0.35;
    const d = (lm.footprint_m?.[1] || 28) + 0.35;
    const h = lm.height_m || 115;
    const glassGeo = new THREE.BoxGeometry(w, h, d);
    const glassMat = new THREE.MeshPhysicalMaterial({
      color: 0xdbeafe,
      metalness: 0.18,
      roughness: 0.06,
      clearcoat: 1.0,
      clearcoatRoughness: 0.05,
      reflectivity: 1.0,
      envMap: currentSplatEnvMap || currentSkyEnvMap,
      envMapIntensity: 1.35,
      transparent: true,
      opacity: 0.18,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
    });
    const shell = new THREE.Mesh(glassGeo, glassMat);
    shell.position.set(e, h * 0.5, -n);
    group.add(shell);
  });

  group.visible = hybridPbrEnabled;
  currentHybridGroup = group;
  scene.add(currentHybridGroup);
}

function disposeCurrentSplat() {
  if (currentSplatMesh) {
    scene.remove(currentSplatMesh);
    if (typeof currentSplatMesh.dispose === 'function') {
      currentSplatMesh.dispose();
    }
    currentSplatMesh = null;
  }
  if (currentBlobUrl) {
    URL.revokeObjectURL(currentBlobUrl);
    currentBlobUrl = null;
  }
  if (currentSplatEnvMap) {
    currentSplatEnvMap.dispose();
    currentSplatEnvMap = null;
    applyEnvMapToHybrid(currentSkyEnvMap);
  }
}

function setOsmAndGridVisibility(visible) {
  if (currentOsmGroup) currentOsmGroup.visible = visible;
  grid.visible = visible;
  if (toggleOsmBtn) toggleOsmBtn.classList.toggle('active', visible);
}

function setFov(deg) {
  const clamped = THREE.MathUtils.clamp(Number(deg) || 54, 32, 82);
  camera.fov = clamped;
  camera.updateProjectionMatrix();
  if (fovSlider) fovSlider.value = String(Math.round(clamped));
  if (fovValueEl) fovValueEl.textContent = `${Math.round(clamped)}°`;
}

function applySharp360Setting() {
  const lodScale = sharp360Enabled ? 2.0 : 1.5;
  const behindFov = sharp360Enabled ? 0.65 : 0.20;
  if (sparkRenderer) {
    sparkRenderer.lodSplatScale = lodScale;
    sparkRenderer.behindFoveate = behindFov;
  }
  if (currentSplatMesh) {
    if ('lodScale' in currentSplatMesh) currentSplatMesh.lodScale = lodScale;
    if ('behindFoveate' in currentSplatMesh) currentSplatMesh.behindFoveate = behindFov;
  }
}

function setNavMode(mode) {
  const next = mode === 'walk360' ? 'walk360' : 'orbit';
  if (next === navMode) return;
  navMode = next;
  animTargetPos = null;
  animTargetLook = null;

  document.querySelectorAll('[data-nav]').forEach((b) => {
    b.classList.toggle('active', b.dataset.nav === navMode);
  });

  if (navMode === 'walk360') {
    controls.enabled = false;
    controls.autoRotate = false;
    // Sync current camera look direction into YXZ yaw/pitch with zero visual jump
    _lookEuler.setFromQuaternion(camera.quaternion, 'YXZ');
    walkYaw = _lookEuler.y;
    walkPitch = THREE.MathUtils.clamp(_lookEuler.x, THREE.MathUtils.degToRad(-82), THREE.MathUtils.degToRad(85));
    // Drop to eye-level street walk (1.75m) if currently high in orbit
    if (camera.position.y > 12.0) {
      camera.position.y = 1.75;
    }
    if (navHintEl) {
      navHintEl.textContent = '360° Pieton actif: glisser pour regarder a 360° (+85° tours), ZQSD/WASD/Fleches marcher, E/A monter/descendre, Shift courir.';
    }
    statusEl.textContent = 'Mode 360° Pieton (1.75m)';
  } else {
    isDragging360 = false;
    camera.getWorldDirection(_fwdVec);
    controls.target.copy(camera.position).addScaledVector(_fwdVec, 28.0);
    controls.enabled = true;
    controls.autoRotate = autoPan360;
    if (navHintEl) {
      navHintEl.textContent = 'Orbite: clic gauche tourner, droit deplacer, molette zoom. Mode 360° Pieton: glisser 360° + ZQSD/WASD/Fleches (Shift accelerer).';
    }
    statusEl.textContent = 'Mode Orbite 3D';
  }
}

function setHudHidden(hidden) {
  hudHidden = Boolean(hidden);
  if (hudPanel) hudPanel.classList.toggle('hidden', hudHidden);
  if (restoreHudBtn) restoreHudBtn.classList.toggle('visible', hudHidden);
}

function updateCompassTelemetry() {
  if (!compassEl) return;
  camera.getWorldDirection(_fwdVec);
  // In Three.js RUB (+X = East, +Y = Up, -Z = North), compass azimuth clockwise from North = atan2(x, -z)
  let deg = Math.round(THREE.MathUtils.radToDeg(Math.atan2(_fwdVec.x, -_fwdVec.z)));
  if (deg < 0) deg += 360;
  const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO'];
  const card = dirs[Math.round(deg / 45) % 8];
  const alt = Math.max(0, camera.position.y).toFixed(1);
  compassEl.textContent = `Cap ${String(deg).padStart(3, '0')}° ${card} · Alt ${alt}m · FOV ${Math.round(camera.fov)}°`;
}

function flyToPreset(preset) {
  const pos = enuToThree(preset.position_enu);
  const tgt = enuToThree(preset.target_enu);
  if (navMode === 'walk360') {
    camera.position.copy(pos);
    camera.lookAt(tgt);
    _lookEuler.setFromQuaternion(camera.quaternion, 'YXZ');
    walkYaw = _lookEuler.y;
    walkPitch = THREE.MathUtils.clamp(_lookEuler.x, THREE.MathUtils.degToRad(-82), THREE.MathUtils.degToRad(85));
  } else {
    animTargetPos = pos;
    animTargetLook = tgt;
  }
  setFov(preset.fov || 54);
}

function mountSplatMesh({ url, label, paged = false }) {
  if (!SplatMesh || !sparkRenderer) return false;
  disposeCurrentSplat();

  const modifier = ensureDynoAtmosphereModifier();
  const lodScale = sharp360Enabled ? 2.0 : 1.5;
  const behindFov = sharp360Enabled ? 0.65 : 0.20;
  const options = paged
    ? {
        url,
        paged: true,
        lodScale,
        behindFoveate: behindFov,
      }
    : {
        url,
        extSplats: true,
        lod: true,
        lodScale,
        behindFoveate: behindFov,
      };

  if (modifier) {
    options.worldModifiers = [modifier];
  }

  options.onLoad = async () => {
    statusEl.textContent = `Splat pret: ${label}`;
    setOsmAndGridVisibility(false);
    syncAtmosphereToSplat();
    applySharp360Setting();
    await refreshSplatEnvMap();
  };

  currentSplatMesh = new SplatMesh(options);
  if (flip180Enabled) {
    currentSplatMesh.quaternion.set(1, 0, 0, 0);
  }
  scene.add(currentSplatMesh);
  syncAtmosphereToSplat();

  modeEl.textContent = `Spark 2.4 3DGS (${label})`;
  statusEl.textContent = `Streaming ${label}...`;
  return true;
}

async function tryLoadSplat(url, label, { paged = false } = {}) {
  if (!url || !SplatMesh || !sparkRenderer) return false;
  try {
    const head = await fetch(url, { method: 'HEAD' });
    if (!head.ok) return false;
    return mountSplatMesh({ url, label, paged });
  } catch {
    return false;
  }
}

async function loadZone(zoneId) {
  statusEl.textContent = `Chargement ${zoneId}...`;
  if (currentOsmGroup) {
    scene.remove(currentOsmGroup);
    currentOsmGroup = null;
  }
  disposeCurrentSplat();
  setOsmAndGridVisibility(true);

  let manifest;
  try {
    const resp = await fetch(`./assets/${zoneId}/scene_manifest.json`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    manifest = await resp.json();
    currentManifest = manifest;
  } catch {
    statusEl.textContent = `Executez 'make plan ZONE=${zoneId}' d'abord`;
    return;
  }

  // Camera presets
  presetContainer.innerHTML = '';
  (manifest.camera_presets || []).forEach((preset, idx) => {
    const btn = document.createElement('button');
    btn.textContent = preset.name;
    btn.addEventListener('click', () => flyToPreset(preset));
    presetContainer.appendChild(btn);
    if (idx === 0) flyToPreset(preset);
  });

  buildHybridPbrOverlays(manifest);

  // Load metric OSM 3D building prior OBJ (RUB Y-up)
  const loader = new OBJLoader();
  loader.load(
    manifest.osm_massing_obj_url,
    (obj) => {
      obj.traverse((child) => {
        if (child.isMesh) {
          child.material = new THREE.MeshStandardMaterial({
            color: 0x38bdf8,
            roughness: 0.45,
            metalness: 0.25,
            transparent: true,
            opacity: 0.68,
            wireframe: wireframeEnabled,
          });
        }
      });
      currentOsmGroup = obj;
      currentOsmGroup.visible = !currentSplatMesh;
      scene.add(currentOsmGroup);
      if (!currentSplatMesh) {
        statusEl.textContent = `${manifest.name} pret`;
      }
    },
    undefined,
    () => {
      statusEl.textContent = 'Maillage OSM introuvable (executez make osm)';
    }
  );

  // Priority loading order: chunked .rad LoD (paged) -> .spz v4 -> .sog -> fallback _clean.ply
  const candidates = [
    { url: manifest.rad_lod_url, label: 'RAD LoD Paged', paged: true },
    { url: manifest.spz_url || manifest.splat_url, label: 'SPZ v4', paged: false },
    { url: manifest.sog_url, label: 'SOG v3', paged: false },
    { url: manifest.fallback_ply_url, label: 'PLY RUB', paged: false },
  ];

  for (const c of candidates) {
    if (await tryLoadSplat(c.url, c.label, { paged: c.paged })) {
      return;
    }
  }
  modeEl.textContent = 'OSM 3D Prior (en attente du .rad / .spz GPU)';
}

// 360° Free-Look mouse & touch drag handlers (active in walk360 mode)
renderer.domElement.addEventListener('pointerdown', (e) => {
  if (navMode !== 'walk360') return;
  isDragging360 = true;
  lastPointerX = e.clientX;
  lastPointerY = e.clientY;
  renderer.domElement.setPointerCapture?.(e.pointerId);
});

renderer.domElement.addEventListener('pointermove', (e) => {
  if (navMode !== 'walk360' || !isDragging360) return;
  const dx = e.clientX - lastPointerX;
  const dy = e.clientY - lastPointerY;
  lastPointerX = e.clientX;
  lastPointerY = e.clientY;
  const sens = 0.0032;
  walkYaw -= dx * sens;
  walkPitch = THREE.MathUtils.clamp(
    walkPitch - dy * sens,
    THREE.MathUtils.degToRad(-82),
    THREE.MathUtils.degToRad(85)
  );
});

const stopDrag360 = () => {
  isDragging360 = false;
};
renderer.domElement.addEventListener('pointerup', stopDrag360);
renderer.domElement.addEventListener('pointercancel', stopDrag360);

renderer.domElement.addEventListener(
  'wheel',
  (e) => {
    if (navMode !== 'walk360') return;
    e.preventDefault();
    setFov(camera.fov + Math.sign(e.deltaY) * 2.5);
  },
  { passive: false }
);

// Keyboard support: AZERTY (ZQSD) + QWERTY (WASD) + Arrows + H (hide HUD) + F (fullscreen)
window.addEventListener('keydown', (e) => {
  if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  const k = e.key.toLowerCase();
  if (k === 'h') {
    setHudHidden(!hudHidden);
    return;
  }
  keysPressed.add(k);
});
window.addEventListener('keyup', (e) => {
  keysPressed.delete(e.key.toLowerCase());
});

// UI event bindings
zoneSelect.addEventListener('change', (e) => loadZone(e.target.value));

document.querySelectorAll('[data-nav]').forEach((btn) => {
  btn.addEventListener('click', () => setNavMode(btn.dataset.nav));
});

if (toggleAutoPanBtn) {
  toggleAutoPanBtn.addEventListener('click', (e) => {
    autoPan360 = !autoPan360;
    e.currentTarget.classList.toggle('active', autoPan360);
    controls.autoRotate = navMode === 'orbit' && autoPan360;
  });
}

if (toggleSharp360Btn) {
  toggleSharp360Btn.addEventListener('click', (e) => {
    sharp360Enabled = !sharp360Enabled;
    e.currentTarget.classList.toggle('active', sharp360Enabled);
    applySharp360Setting();
  });
}

if (toggleFullscreenBtn) {
  toggleFullscreenBtn.addEventListener('click', async () => {
    try {
      if (!document.fullscreenElement) {
        await document.documentElement.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch (err) {
      console.warn('Fullscreen unavailable:', err);
    }
  });
}

if (toggleHudBtn) {
  toggleHudBtn.addEventListener('click', () => setHudHidden(true));
}
if (restoreHudBtn) {
  restoreHudBtn.addEventListener('click', () => setHudHidden(false));
}

if (fovSlider) {
  fovSlider.addEventListener('input', (e) => setFov(e.target.value));
}

if (btnSnapshot) {
  btnSnapshot.addEventListener('click', () => {
    renderer.render(scene, camera);
    const link = document.createElement('a');
    link.download = `casa3d_${zoneSelect.value}_360.png`;
    link.href = renderer.domElement.toDataURL('image/png');
    link.click();
    statusEl.textContent = 'Capture PNG exportee';
  });
}

// WebXR immersive-vr auto-detection for VR headsets (Quest 3 / PCVR / Vision Pro)
if (btnVr && navigator.xr && typeof navigator.xr.isSessionSupported === 'function') {
  navigator.xr.isSessionSupported('immersive-vr').then((supported) => {
    if (!supported) return;
    btnVr.disabled = false;
    btnVr.title = 'Lancer l immersion 360° WebXR VR';
    let currentXrSession = null;
    btnVr.addEventListener('click', async () => {
      if (currentXrSession) {
        await currentXrSession.end();
        return;
      }
      try {
        const session = await navigator.xr.requestSession('immersive-vr', {
          optionalFeatures: ['local-floor', 'bounded-floor'],
        });
        currentXrSession = session;
        btnVr.classList.add('active');
        btnVr.textContent = 'Quitter VR';
        session.addEventListener('end', () => {
          currentXrSession = null;
          btnVr.classList.remove('active');
          btnVr.textContent = 'VR / WebXR';
        });
        await renderer.xr.setSession(session);
      } catch (err) {
        console.warn('WebXR session start failed:', err);
      }
    });
  }).catch(() => {});
}

document.querySelectorAll('[data-mood]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-mood]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    applyMood(btn.dataset.mood);
  });
});

toggleDofBtn.addEventListener('click', (e) => {
  dofEnabled = !dofEnabled;
  e.currentTarget.classList.toggle('active', dofEnabled);
  if (sparkRenderer && !dofEnabled) {
    sparkRenderer.apertureAngle = 0.0;
    sparkRenderer.focalDistance = 0.0;
  }
});

toggleAcesBtn.addEventListener('click', (e) => {
  acesEnabled = !acesEnabled;
  e.currentTarget.classList.toggle('active', acesEnabled);
  applyToneMapping();
});

toggleHazeBtn.addEventListener('click', (e) => {
  hazeEnabled = !hazeEnabled;
  e.currentTarget.classList.toggle('active', hazeEnabled);
  applyMood(currentMoodKey);
});

toggleHybridBtn.addEventListener('click', (e) => {
  hybridPbrEnabled = !hybridPbrEnabled;
  e.currentTarget.classList.toggle('active', hybridPbrEnabled);
  if (currentHybridGroup) currentHybridGroup.visible = hybridPbrEnabled;
});

toggleOsmBtn.addEventListener('click', () => {
  const next = currentOsmGroup ? !currentOsmGroup.visible : !grid.visible;
  setOsmAndGridVisibility(next);
});

toggleWireBtn.addEventListener('click', (e) => {
  wireframeEnabled = !wireframeEnabled;
  e.currentTarget.classList.toggle('active', wireframeEnabled);
  if (currentOsmGroup) {
    currentOsmGroup.traverse((c) => {
      if (c.isMesh && c.material) c.material.wireframe = wireframeEnabled;
    });
  }
});

toggleFlipBtn.addEventListener('click', (e) => {
  flip180Enabled = !flip180Enabled;
  e.currentTarget.classList.toggle('active', flip180Enabled);
  if (currentSplatMesh) {
    if (flip180Enabled) {
      currentSplatMesh.quaternion.set(1, 0, 0, 0);
    } else {
      currentSplatMesh.quaternion.identity();
    }
  }
});

// Drag & Drop local .rad / .spz / .sog / .ply support with proper blob lifecycle
['dragenter', 'dragover'].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  })
);
['dragleave', 'drop'].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
  })
);
dropzone.addEventListener('drop', (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  if (!SplatMesh || !sparkRenderer) {
    statusEl.textContent = 'Spark 2.4 indisponible hors-ligne';
    return;
  }
  const lower = file.name.toLowerCase();
  const isRad = lower.endsWith('.rad');
  const blobUrl = URL.createObjectURL(file);
  mountSplatMesh({ url: blobUrl, label: file.name, paged: isRad });
  currentBlobUrl = blobUrl;
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

applyMood('day');
loadZone(zoneSelect.value);

function stepWalk360(dt) {
  if (autoPan360 && !isDragging360) {
    walkYaw -= 0.22 * dt;
  }
  camera.rotation.set(walkPitch, walkYaw, 0, 'YXZ');

  const speed = (keysPressed.has('shift') ? 22.0 : 6.5) * dt;
  camera.getWorldDirection(_fwdVec);
  _fwdVec.y = 0;
  if (_fwdVec.lengthSq() > 1e-6) _fwdVec.normalize();
  _rightVec.crossVectors(_fwdVec, camera.up).normalize();

  if (keysPressed.has('w') || keysPressed.has('z') || keysPressed.has('arrowup')) {
    camera.position.addScaledVector(_fwdVec, speed);
  }
  if (keysPressed.has('s') || keysPressed.has('arrowdown')) {
    camera.position.addScaledVector(_fwdVec, -speed);
  }
  if (keysPressed.has('d') || keysPressed.has('arrowright')) {
    camera.position.addScaledVector(_rightVec, speed);
  }
  if (keysPressed.has('a') || keysPressed.has('q') || keysPressed.has('arrowleft')) {
    camera.position.addScaledVector(_rightVec, -speed);
  }
  if (keysPressed.has('e') || keysPressed.has(' ')) {
    camera.position.y += speed * 0.7;
  }
  if (keysPressed.has('c')) {
    camera.position.y = Math.max(1.2, camera.position.y - speed * 0.7);
  }
}

function animate() {
  const dt = Math.min(_clock.getDelta(), 0.1);

  if (navMode === 'walk360') {
    stepWalk360(dt);
  } else {
    if (animTargetPos && animTargetLook) {
      camera.position.lerp(animTargetPos, 0.065);
      controls.target.lerp(animTargetLook, 0.065);
      if (camera.position.distanceTo(animTargetPos) < 0.35) {
        animTargetPos = null;
        animTargetLook = null;
      }
    }
    controls.update();
  }

  if (dynoState.camPos) {
    dynoState.camPos.value.copy(camera.position);
  }

  if (sparkRenderer && dofEnabled) {
    const focusDist = navMode === 'walk360'
      ? 18.0
      : Math.max(1.5, camera.position.distanceTo(controls.target));
    sparkRenderer.focalDistance = focusDist;
    sparkRenderer.apertureAngle = 0.0045;
  }

  updateCompassTelemetry();
  renderer.render(scene, camera);
}
renderer.setAnimationLoop(animate);
