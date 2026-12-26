/**
 * Casa3D × Chajarati Digital Twin Web Viewer
 * Three.js r180 LOD3 Architectural PBR Twin + Interactive 3D Trees & Tree Pits
 * + Optional World Labs Spark 2.4 (.rad / .spz v3 / .sog / .ply) 3DGS Layer.
 *
 * Canonical viewer coordinate frame: Three.js RUB Y-up (X = East, Y = Up, Z = -North, meters).
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { createCasablancaHybridTwin } from './casablanca_twin.js';

let SparkRenderer = null;
let SplatMesh = null;
let dyno = null;
try {
  const sparkMod = await import('@sparkjsdev/spark');
  SparkRenderer = sparkMod.SparkRenderer;
  SplatMesh = sparkMod.SplatMesh;
  dyno = sparkMod.dyno || null;
} catch (err) {
  console.warn('Spark 2.4 module unavailable (offline mode?): Hybrid LOD3 Twin still active.', err);
}

// ============================================================
// DOM References
// ============================================================
const host = document.getElementById('canvas-host');
const overlayLayer = document.getElementById('overlay-layer');
const loadingCurtain = document.getElementById('loading-curtain');
const loaderFill = document.getElementById('loader-fill');
const loaderStatus = document.getElementById('loader-status');
const hudPanel = document.getElementById('hud-panel');
const restoreHudBtn = document.getElementById('restore-hud');
const zoneSelect = document.getElementById('zone-select');
const presetContainer = document.getElementById('preset-buttons');
const statusEl = document.getElementById('status-text');
const modeEl = document.getElementById('mode-text');
const compassEl = document.getElementById('compass-text');
const splatBadgeEl = document.getElementById('splat-badge');
const navHintEl = document.getElementById('nav-hint');
const dropzone = document.getElementById('dropzone');
const toastEl = document.getElementById('toast');

const toggleSettingsBtn = document.getElementById('toggle-settings');
const toggleChajaratiBtn = document.getElementById('toggle-chajarati');
const toggleRulerBtn = document.getElementById('toggle-ruler');
const toggleTourBtn = document.getElementById('toggle-tour');
const chajaratiBar = document.getElementById('chajarati-bar');
const treeCard = document.getElementById('tree-card');
const tcClose = document.getElementById('tc-close');
const tcZoomPitBtn = document.getElementById('tc-zoom-pit-btn');
const tcReportBtn = document.getElementById('tc-report-btn');

const toggleOsmBtn = document.getElementById('toggle-osm');
const toggleWireBtn = document.getElementById('toggle-wire');
const toggleDofBtn = document.getElementById('toggle-dof');
const toggleAcesBtn = document.getElementById('toggle-aces');
const toggleHazeBtn = document.getElementById('toggle-haze');
const toggleHybridBtn = document.getElementById('toggle-hybrid');
const toggleSplatV1Btn = document.getElementById('toggle-splat-v1');
const toggleFlipBtn = document.getElementById('toggle-flip');
const toggleAutoPanBtn = document.getElementById('toggle-autopan');
const toggleSharp360Btn = document.getElementById('toggle-sharp360');
const toggleFullscreenBtn = document.getElementById('toggle-fullscreen');
const toggleHudBtn = document.getElementById('toggle-hud');
const fovSlider = document.getElementById('fov-slider');
const fovValueEl = document.getElementById('fov-value');
const toggleQualityBtn = document.getElementById('toggle-quality');
const btnSnapshot = document.getElementById('btn-snapshot');
const btnVr = document.getElementById('btn-vr');

// ============================================================
// Renderer, GPU Detection & Scene Setup
// ============================================================
// Keep antialias: false per Spark 2.4 contract; crispness comes from Retina pixelRatio up to 2x!
const renderer = new THREE.WebGLRenderer({
  antialias: false,
  powerPreference: 'high-performance',
  preserveDrawingBuffer: true,
});
const glCtx = renderer.getContext();
const dbgExt = glCtx ? glCtx.getExtension('WEBGL_debug_renderer_info') : null;
const gpuRendererStr = dbgExt ? String(glCtx.getParameter(dbgExt.UNMASKED_RENDERER_WEBGL) || '') : '';
const isSoftwareWebGL = /swiftshader|llvmpipe|software|mesa offscreen/i.test(gpuRendererStr);

const urlParams = new URLSearchParams(window.location.search);
const requestedSplatMode = urlParams.get('mode') === 'splat';
const qualityParam = urlParams.get('quality');
let activeQualityTier = qualityParam === 'ultra'
  ? 'ultra'
  : (qualityParam === 'fast' ? 'fast' : (isSoftwareWebGL ? 'fast' : 'ultra'));

let renderBurstFrames = 5;
let lastRenderTimeMs = 0;
let lastCamSig = '';
function requestRenderBurst(frames = 4) {
  renderBurstFrames = Math.max(renderBurstFrames, isSoftwareWebGL ? Math.min(frames, 4) : frames);
}

renderer.setPixelRatio(isSoftwareWebGL ? 1.0 : Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
// ACESFilmicToneMapping for crisp LOD3 architectural PBR; switches to NoToneMapping when 3DGS splat is active
let acesEnabled = !requestedSplatMode;
renderer.toneMapping = acesEnabled ? THREE.ACESFilmicToneMapping : THREE.NoToneMapping;
renderer.toneMappingExposure = acesEnabled ? 1.08 : 1.0;
renderer.xr.enabled = true;
host.appendChild(renderer.domElement);

renderer.domElement.addEventListener('webglcontextlost', (e) => {
  e.preventDefault();
  statusEl.textContent = 'Contexte WebGL réinitialisé';
});

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.2, 4500);
camera.rotation.order = 'YXZ';

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = !isSoftwareWebGL;
controls.dampingFactor = 0.065;
controls.maxPolarAngle = Math.PI * 0.78;
controls.minDistance = 1.2;
controls.maxDistance = 420.0;
controls.autoRotateSpeed = 0.85;
controls.addEventListener('change', () => requestRenderBurst(3));

// Spark 2.4 Renderer (ready on demand if user toggles Nuage 3DGS V1 or drags a local .spz/.rad/.ply!)
let sharp360Enabled = true;
let sparkRenderer = null;
if (SparkRenderer) {
  sparkRenderer = new SparkRenderer({
    renderer,
    pagedExtSplats: false,
    lodSplatScale: 1.0,
    behindFoveate: 0.65,
    blurAmount: 0.16,
    focalDistance: 0.0,
    apertureAngle: 0.0,
  });
  scene.add(sparkRenderer);
}

// ============================================================
// Casablanca Atlantic Sky Dome Shader + PMREM Glass Reflections
// ============================================================
const skyUniforms = {
  uZenith: { value: new THREE.Color('#1a5bb8') },
  uMidSky: { value: new THREE.Color('#5da6eb') },
  uHorizon: { value: new THREE.Color('#d9eefc') },
  uGround: { value: new THREE.Color('#343c48') },
  uSunDir: { value: new THREE.Vector3(-0.48, 0.68, -0.55).normalize() },
  uSunColor: { value: new THREE.Color('#fff5dc') },
  uCloudOpacity: { value: 0.28 },
  uTime: { value: 0.0 },
};

const skyDome = new THREE.Mesh(
  new THREE.SphereGeometry(2200, 40, 28),
  new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: skyUniforms,
    vertexShader: /* glsl */ `
      varying vec3 vWorldDir;
      void main() {
        vWorldDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uZenith;
      uniform vec3 uMidSky;
      uniform vec3 uHorizon;
      uniform vec3 uGround;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform float uCloudOpacity;
      uniform float uTime;
      varying vec3 vWorldDir;

      float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }
      float noise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
          mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
          f.y
        );
      }
      float fbm(vec2 p) {
        float v = 0.0, amp = 0.5;
        for (int i = 0; i < 4; i++) { v += amp * noise(p); p *= 2.04; amp *= 0.5; }
        return v;
      }

      void main() {
        vec3 dir = normalize(vWorldDir);
        float h = dir.y;
        vec3 col;
        if (h >= 0.0) {
          col = mix(uHorizon, uMidSky, smoothstep(0.0, 0.28, h));
          col = mix(col, uZenith, smoothstep(0.22, 0.88, h));
          if (uCloudOpacity > 0.01 && h > 0.03) {
            vec2 uv = dir.xz / (h + 0.18) * 1.15 + vec2(uTime * 0.003, uTime * 0.0012);
            float c = fbm(uv * 1.55);
            float mask = smoothstep(0.49, 0.80, c) * smoothstep(0.03, 0.24, h) * (1.0 - smoothstep(0.65, 0.96, h));
            col = mix(col, mix(vec3(0.98, 0.99, 1.0), uSunColor, 0.2), mask * uCloudOpacity);
          }
          float sunAmt = max(dot(dir, normalize(uSunDir)), 0.0);
          col += uSunColor * (pow(sunAmt, 14.0) * 0.20 + pow(sunAmt, 180.0) * 0.60);
        } else {
          col = mix(uHorizon * 0.72, uGround, smoothstep(0.0, -0.35, h));
        }
        gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
      }
    `,
  })
);
scene.add(skyDome);

// Physical Sun Light with Crisp Shadows + Hemisphere Atlantic Sky Fill
const hemiLight = new THREE.HemisphereLight(0xd9ecff, 0x5c5548, 0.88);
scene.add(hemiLight);

const sunLight = new THREE.DirectionalLight(0xfff5e4, 2.35);
sunLight.position.set(-140, 195, -110);
sunLight.castShadow = true;
const shadowRes = isSoftwareWebGL ? 1024 : 2048;
sunLight.shadow.mapSize.set(shadowRes, shadowRes);
sunLight.shadow.camera.near = 20;
sunLight.shadow.camera.far = 650;
sunLight.shadow.camera.left = -220;
sunLight.shadow.camera.right = 220;
sunLight.shadow.camera.top = 240;
sunLight.shadow.camera.bottom = -240;
sunLight.shadow.bias = -0.00045;
sunLight.shadow.normalBias = 0.04;
scene.add(sunLight);

const rimLight = new THREE.DirectionalLight(0x9ecbff, 0.45);
rimLight.position.set(120, 90, 140);
scene.add(rimLight);

// Subtle procedural PMREM environment reflection for glass curtain walls & copper louvers
const pmremGen = new THREE.PMREMGenerator(renderer);
let envRenderTarget = null;
function rebuildSkyEnvironment() {
  try {
    const envScene = new THREE.Scene();
    const envSphere = new THREE.Mesh(
      new THREE.SphereGeometry(50, 16, 12),
      skyDome.material
    );
    envScene.add(envSphere);
    if (envRenderTarget) envRenderTarget.dispose();
    envRenderTarget = pmremGen.fromScene(envScene, 0.04);
    scene.environment = envRenderTarget.texture;
    envSphere.geometry.dispose();
  } catch {
    // non-fatal on minimal contexts
  }
}

// Reference Grid (hidden by default; shown when OSM prior toggled)
const grid = new THREE.GridHelper(600, 60, 0x38bdf8, 0x1e293b);
grid.position.y = 0.04;
grid.visible = false;
scene.add(grid);

// ============================================================
// Viewer State
// ============================================================
let currentManifest = null;
let hybridTwin = null;
let currentPhotoMesh = null;
let photoMeshMaterials = [];
let hybridEnabled = !requestedSplatMode;
let splatV1Enabled = requestedSplatMode;
let currentSplatMesh = null;
let currentBlobUrl = null;
let currentOsmGroup = null;
let wireframeEnabled = false;
let flip180Enabled = false;
let dofEnabled = false;
let hazeEnabled = true;
let currentMoodKey = 'day';
let navMode = 'orbit';
let autoPan360 = false;
let guidedTourActive = false;
let guidedTourClock = 0.0;
let zenMode = false;
let settingsOpen = false;
let chajaratiPinsVisible = false;
let chajaratiFilter = 'all';
let selectedTreeId = null;
let rulerEnabled = false;
let rulerPoints = [];
const rulerGroup = new THREE.Group();
scene.add(rulerGroup);
let rulerLabelEl = null;

let animTargetPos = null;
let animTargetLook = null;
let isDragging360 = false;
let lastPointerX = 0;
let lastPointerY = 0;
let walkYaw = 0;
let walkPitch = 0;
const keysPressed = new Set();

const _clock = new THREE.Clock();
const _fwdVec = new THREE.Vector3();
const _rightVec = new THREE.Vector3();
const _lookEuler = new THREE.Euler(0, 0, 0, 'YXZ');
const _projVec = new THREE.Vector3();
const _treeWorldVec = new THREE.Vector3();
const raycaster = new THREE.Raycaster();
const groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.18);
const treePinElements = new Map();

let toastTimer = null;
let loaderTimer = null;
let loadWatchdogTimer = null;

function showToast(msg) {
  if (!toastEl) return;
  toastEl.textContent = msg;
  toastEl.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove('visible'), 3000);
}

// ============================================================
// Mood & Atmosphere System (Jour / Golden Hour / Nuit)
// ============================================================
const MOODS = {
  day: {
    zenith: '#1a5bb8', midSky: '#5da6eb', horizon: '#d9eefc', ground: '#343c48',
    sunDir: new THREE.Vector3(-0.48, 0.68, -0.55).normalize(),
    sunColor: '#fff6de', cloudOpacity: 0.28,
    sunLightColor: 0xfff5e4, sunIntensity: 2.35, hemiSky: 0xd9ecff, hemiGround: 0x5c5548, hemiIntensity: 0.92,
    fogColor: 0xcfe4f8, fogDensity: 0.00105,
    splatTint: [1.0, 1.0, 1.0], exposure: 1.08,
  },
  golden: {
    zenith: '#213a6e', midSky: '#b55f4a', horizon: '#f9ba72', ground: '#2a2220',
    sunDir: new THREE.Vector3(-0.82, 0.22, -0.52).normalize(),
    sunColor: '#ffad54', cloudOpacity: 0.34,
    sunLightColor: 0xffb366, sunIntensity: 2.15, hemiSky: 0xffd0a0, hemiGround: 0x423026, hemiIntensity: 0.72,
    fogColor: 0xe6ad78, fogDensity: 0.00145,
    splatTint: [1.08, 0.95, 0.84], exposure: 1.05,
  },
  night: {
    zenith: '#060c1c', midSky: '#0f1e3b', horizon: '#1e3457', ground: '#080c16',
    sunDir: new THREE.Vector3(0.35, 0.42, 0.84).normalize(),
    sunColor: '#90b4e8', cloudOpacity: 0.14,
    sunLightColor: 0x6f94d6, sunIntensity: 0.52, hemiSky: 0x263f6e, hemiGround: 0x161922, hemiIntensity: 0.55,
    fogColor: 0x111f38, fogDensity: 0.0018,
    splatTint: [0.46, 0.54, 0.72], exposure: 0.98,
  },
};

const dynoState = { tint: null, fogColor: null, hazeStrength: null, camPos: null, modifier: null };
function ensureDynoAtmosphereModifier() {
  if (!dyno) return null;
  if (dynoState.modifier) return dynoState.modifier;
  try {
    dynoState.tint = dyno.dynoVec3(new THREE.Vector3(1, 1, 1));
    dynoState.fogColor = dyno.dynoVec3(new THREE.Vector3(0.81, 0.89, 0.97));
    dynoState.hazeStrength = dyno.dynoFloat(0.0);
    dynoState.camPos = dyno.dynoVec3(new THREE.Vector3());
    dynoState.modifier = dyno.dynoBlock(
      { gsplat: dyno.Gsplat },
      { gsplat: dyno.Gsplat },
      ({ gsplat }) => {
        const split = dyno.splitGsplat(gsplat);
        const tinted = dyno.mul(split.rgb, dynoState.tint);
        const dist = dyno.length(dyno.sub(split.center, dynoState.camPos));
        const haze = dyno.clamp(dyno.mul(dist, dynoState.hazeStrength), dyno.dynoFloat(0.0), dyno.dynoFloat(0.55));
        const rgb = dyno.mix(tinted, dynoState.fogColor, haze);
        return { gsplat: dyno.combineGsplat({ gsplat, rgb }) };
      }
    );
    return dynoState.modifier;
  } catch {
    return null;
  }
}

function applyToneMapping() {
  const m = MOODS[currentMoodKey] || MOODS.day;
  if (acesEnabled) {
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = m.exposure;
  } else {
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.toneMappingExposure = 1.0;
  }
}

function syncAtmosphereToSplat() {
  const m = MOODS[currentMoodKey] || MOODS.day;
  if (dynoState.tint) dynoState.tint.value.set(...m.splatTint);
  if (dynoState.fogColor) dynoState.fogColor.value.setHex(m.fogColor);
  if (dynoState.hazeStrength) dynoState.hazeStrength.value = hazeEnabled ? 0.0012 : 0.0;
  if (currentSplatMesh && typeof currentSplatMesh.updateVersion === 'function') {
    currentSplatMesh.updateVersion();
  }
}

function syncAtmosphereToPhotoMesh() {
  const m = MOODS[currentMoodKey] || MOODS.day;
  const [tr, tg, tb] = m.splatTint || [1, 1, 1];
  const diffScale = currentMoodKey === 'night' ? 0.22 : (currentMoodKey === 'golden' ? 0.28 : 0.24);
  const emIntensity = currentMoodKey === 'night' ? 0.38 : (currentMoodKey === 'golden' ? 0.72 : 0.78);
  for (const mat of photoMeshMaterials) {
    mat.color.setRGB(tr * diffScale, tg * diffScale, tb * diffScale);
    if (mat.emissive) {
      mat.emissive.setRGB(tr, tg, tb);
      mat.emissiveIntensity = emIntensity;
    }
  }
}

function applyMood(moodKey) {
  currentMoodKey = MOODS[moodKey] ? moodKey : 'day';
  const m = MOODS[currentMoodKey];

  skyUniforms.uZenith.value.set(m.zenith);
  skyUniforms.uMidSky.value.set(m.midSky);
  skyUniforms.uHorizon.value.set(m.horizon);
  skyUniforms.uGround.value.set(m.ground);
  skyUniforms.uSunDir.value.copy(m.sunDir);
  skyUniforms.uSunColor.value.set(m.sunColor);
  skyUniforms.uCloudOpacity.value = m.cloudOpacity;

  sunLight.color.setHex(m.sunLightColor);
  sunLight.intensity = m.sunIntensity;
  sunLight.position.copy(m.sunDir).multiplyScalar(280);
  hemiLight.color.setHex(m.hemiSky);
  hemiLight.groundColor.setHex(m.hemiGround);
  hemiLight.intensity = m.hemiIntensity;

  scene.fog = hazeEnabled ? new THREE.FogExp2(m.fogColor, m.fogDensity) : null;
  if (hybridTwin) hybridTwin.setMoodLighting(currentMoodKey);

  rebuildSkyEnvironment();
  applyToneMapping();
  syncAtmosphereToSplat();
  syncAtmosphereToPhotoMesh();
  requestRenderBurst(5);
}

// ============================================================
// Camera, Portrait FOV & Navigation Modes
// ============================================================
let baseFovDeg = 50;
function applyResponsiveFov(deg = baseFovDeg) {
  baseFovDeg = THREE.MathUtils.clamp(Number(deg) || 50, 32, 82);
  const aspect = window.innerWidth / Math.max(1, window.innerHeight);
  // Automatically widen vertical FOV gently on narrow portrait smartphones so the full boulevard fits cleanly
  const portraitBoost = aspect < 0.85 ? THREE.MathUtils.clamp((0.85 - aspect) * 28, 0, 14) : 0;
  camera.fov = THREE.MathUtils.clamp(baseFovDeg + portraitBoost, 32, 82);
  camera.updateProjectionMatrix();
  if (fovSlider) fovSlider.value = String(Math.round(baseFovDeg));
  if (fovValueEl) fovValueEl.textContent = `${Math.round(baseFovDeg)}°`;
}

function presetToThree(preset) {
  if (preset.position_rub && preset.target_rub) {
    return {
      pos: new THREE.Vector3(...preset.position_rub),
      tgt: new THREE.Vector3(...preset.target_rub),
    };
  }
  const [pe, pn, pu] = preset.position_enu;
  const [te, tn, tu] = preset.target_enu;
  return { pos: new THREE.Vector3(pe, pu, -pn), tgt: new THREE.Vector3(te, tu, -tn) };
}

function highlightActivePreset(presetId) {
  presetContainer.querySelectorAll('button').forEach((b) => {
    b.classList.toggle('active', b.dataset.presetId === presetId);
  });
}

function flyToPreset(preset, { immediate = false } = {}) {
  const { pos, tgt } = presetToThree(preset);
  if (guidedTourActive) setGuidedTour(false);
  highlightActivePreset(preset.id);

  if (navMode === 'walk360' || immediate || isSoftwareWebGL) {
    camera.position.copy(pos);
    controls.target.copy(tgt);
    camera.lookAt(tgt);
    controls.update();
    _lookEuler.setFromQuaternion(camera.quaternion, 'YXZ');
    walkYaw = _lookEuler.y;
    walkPitch = THREE.MathUtils.clamp(_lookEuler.x, THREE.MathUtils.degToRad(-82), THREE.MathUtils.degToRad(85));
    animTargetPos = null;
    animTargetLook = null;
  } else {
    animTargetPos = pos;
    animTargetLook = tgt;
  }
  applyResponsiveFov(preset.fov || 50);

  // If user clicks "Zoom Fosse 3D", automatically highlight the focused Chajarati tree fiche!
  if (preset.id === 'pit_closeup' && currentManifest?.chajarati_trees?.length) {
    const targetId = preset.focus_tree_id || 'CAS-MAA-014';
    const t = currentManifest.chajarati_trees.find((tr) => tr.id === targetId) || currentManifest.chajarati_trees[0];
    if (t) openTreeCard(t, { moveCamera: false });
  }
  requestRenderBurst(4);
}

function applySharp360Setting() {
  const lodScale = sharp360Enabled ? 1.0 : 1.6;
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
  if (guidedTourActive) setGuidedTour(false);

  document.querySelectorAll('[data-nav]').forEach((b) => {
    b.classList.toggle('active', b.dataset.nav === navMode);
  });

  if (navMode === 'walk360') {
    controls.enabled = false;
    controls.autoRotate = false;
    _lookEuler.setFromQuaternion(camera.quaternion, 'YXZ');
    walkYaw = _lookEuler.y;
    walkPitch = THREE.MathUtils.clamp(_lookEuler.x, THREE.MathUtils.degToRad(-82), THREE.MathUtils.degToRad(85));
    if (camera.position.y > 14.0) camera.position.y = 2.2;
    if (navHintEl) navHintEl.textContent = '360° Piéton : glisser pour regarder, ZQSD/WASD/Flèches pour marcher, E/C hauteur.';
    showToast('Mode 360° Piéton actif — glissez pour regarder autour de vous');
  } else {
    isDragging360 = false;
    camera.getWorldDirection(_fwdVec);
    controls.target.copy(camera.position).addScaledVector(_fwdVec, 28.0);
    controls.enabled = true;
    controls.autoRotate = autoPan360;
    if (navHintEl) navHintEl.textContent = 'Touchez directement un palmier ou sa fosse en 3D pour ouvrir sa fiche Chajarati.';
  }
  requestRenderBurst(4);
}

function setGuidedTour(active) {
  guidedTourActive = Boolean(active);
  if (toggleTourBtn) {
    toggleTourBtn.classList.toggle('active', guidedTourActive);
    toggleTourBtn.textContent = guidedTourActive ? '⏸ Stop Visite' : '▶ Visite Auto';
  }
  if (guidedTourActive) {
    if (navMode === 'walk360') setNavMode('orbit');
    guidedTourClock = 0.0;
    animTargetPos = null;
    animTargetLook = null;
    showToast('Visite guidée Mairie activée — touchez l’écran pour reprendre la main');
  }
}

function setZenMode(hidden) {
  zenMode = Boolean(hidden);
  document.body.classList.toggle('zen-ui', zenMode);
  if (zenMode && hudPanel) hudPanel.classList.add('hidden');
  if (restoreHudBtn) restoreHudBtn.classList.toggle('visible', zenMode);
}

function setSettingsOpen(open) {
  settingsOpen = Boolean(open);
  if (hudPanel) hudPanel.classList.toggle('hidden', !settingsOpen);
  if (toggleSettingsBtn) toggleSettingsBtn.classList.toggle('active', settingsOpen);
}

function updateCompassTelemetry() {
  if (!compassEl) return;
  camera.getWorldDirection(_fwdVec);
  let deg = Math.round(THREE.MathUtils.radToDeg(Math.atan2(_fwdVec.x, -_fwdVec.z)));
  if (deg < 0) deg += 360;
  const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO'];
  const card = dirs[Math.round(deg / 45) % 8];
  const alt = Math.max(0, camera.position.y).toFixed(1);
  compassEl.textContent = `Cap ${String(deg).padStart(3, '0')}° ${card} · Alt ${alt}m · FOV ${Math.round(camera.fov)}°`;
}

// ============================================================
// Chajarati 3D Interactive Trees & Tree Pits Layer
// ============================================================
function clearTreePins() {
  treePinElements.forEach((el) => el.remove());
  treePinElements.clear();
}

function openTreeCard(tree, { moveCamera = true } = {}) {
  selectedTreeId = tree.id;
  treePinElements.forEach((el, id) => el.classList.toggle('selected', id === tree.id));
  document.getElementById('tc-id').textContent = tree.id;
  document.getElementById('tc-common').textContent = tree.common_name;
  document.getElementById('tc-species').textContent = tree.species;
  const stEl = document.getElementById('tc-status');
  stEl.className = `status-chip ${tree.status}`;
  stEl.textContent = `● ${tree.status_label}`;
  document.getElementById('tc-height').textContent = `${tree.height_m.toFixed(1)} m · Ø ${tree.trunk_cm} cm`;
  const pitSz = Number(tree.pit_size_m || 1.85).toFixed(2).replace('.', ',');
  document.getElementById('tc-pit').textContent = `${pitSz} m · ${tree.pit_type || 'Grille fonte'}`;
  const moist = tree.soil_moisture_pct != null ? ` · ${tree.soil_moisture_pct} % hum.` : '';
  document.getElementById('tc-grate').textContent = `${tree.grate_status || 'Intacte'}${moist}`;
  document.getElementById('tc-irrigation').textContent = `${tree.irrigation} · ${tree.last_pruning}`;
  document.getElementById('tc-zone').textContent = `Secteur : ${tree.zone}`;
  treeCard.classList.add('visible');

  if (moveCamera) {
    const [tx, , tz] = tree.position_rub;
    const towardCenter = tx >= 0 ? -9.5 : 9.5;
    const camTarget = new THREE.Vector3(tx + towardCenter, 4.4, tz + 14.0);
    const lookTarget = new THREE.Vector3(tx, Math.min(5.2, tree.height_m * 0.45), tz);
    if (guidedTourActive) setGuidedTour(false);
    if (isSoftwareWebGL) {
      camera.position.copy(camTarget);
      controls.target.copy(lookTarget);
      camera.lookAt(lookTarget);
      controls.update();
      animTargetPos = null;
      animTargetLook = null;
    } else {
      animTargetPos = camTarget;
      animTargetLook = lookTarget;
    }
    requestRenderBurst(4);
  }
}

function zoomToSelectedTreePit() {
  if (!selectedTreeId || !currentManifest?.chajarati_trees) return;
  const tree = currentManifest.chajarati_trees.find((t) => t.id === selectedTreeId);
  if (!tree) return;
  const [tx, , tz] = tree.position_rub;
  const sideShift = tx >= 0 ? -2.9 : 2.9;
  const camTarget = new THREE.Vector3(tx + sideShift, 1.95, tz + 3.2);
  const lookTarget = new THREE.Vector3(tx, 0.42, tz);
  if (guidedTourActive) setGuidedTour(false);
  if (navMode === 'walk360') setNavMode('orbit');
  if (isSoftwareWebGL) {
    camera.position.copy(camTarget);
    controls.target.copy(lookTarget);
    camera.lookAt(lookTarget);
    controls.update();
    animTargetPos = null;
    animTargetLook = null;
  } else {
    animTargetPos = camTarget;
    animTargetLook = lookTarget;
  }
  applyResponsiveFov(46);
  showToast(`Inspection rapprochée fosse ${tree.id} (${tree.pit_type || 'Grille fonte'})`);
  requestRenderBurst(4);
}

function closeTreeCard() {
  selectedTreeId = null;
  treePinElements.forEach((el) => el.classList.remove('selected'));
  treeCard.classList.remove('visible');
}

function buildTreePins(manifest) {
  clearTreePins();
  const trees = manifest?.chajarati_trees || [];
  const allBtn = chajaratiBar?.querySelector('[data-tree-filter="all"]');
  if (allBtn) allBtn.textContent = `Tous (${trees.length})`;

  trees.forEach((tree) => {
    const btn = document.createElement('button');
    btn.className = 'tree-pin';
    btn.dataset.status = tree.status;
    btn.title = `${tree.common_name} (${tree.height_m} m) — ${tree.status_label}`;
    btn.innerHTML = `<span class="dot"></span><span>${tree.id}</span>`;
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      openTreeCard(tree);
    });
    btn.style.display = 'none';
    overlayLayer.appendChild(btn);
    treePinElements.set(tree.id, btn);
  });
}

function updateTreePinsProjection() {
  if (!chajaratiPinsVisible || !currentManifest?.chajarati_trees) {
    treePinElements.forEach((el) => { el.style.display = 'none'; });
    return;
  }
  const w = window.innerWidth;
  const h = window.innerHeight;
  currentManifest.chajarati_trees.forEach((tree) => {
    const el = treePinElements.get(tree.id);
    if (!el) return;
    if (chajaratiFilter !== 'all' && tree.status !== chajaratiFilter) {
      el.style.display = 'none';
      return;
    }
    const [tx, , tz] = tree.position_rub;
    _treeWorldVec.set(tx, Math.min(7.5, tree.height_m * 0.62), tz);
    const dist = camera.position.distanceTo(_treeWorldVec);
    const isSelected = selectedTreeId === tree.id;
    if (!isSelected && dist > 230.0) {
      el.style.display = 'none';
      return;
    }
    _projVec.copy(_treeWorldVec).project(camera);
    if (_projVec.z > 1.0 || _projVec.x < -1.08 || _projVec.x > 1.08 || _projVec.y < -1.08 || _projVec.y > 1.08) {
      el.style.display = 'none';
      return;
    }
    const sx = (_projVec.x * 0.5 + 0.5) * w;
    const sy = (-_projVec.y * 0.5 + 0.5) * h;
    el.classList.toggle('compact', !isSelected && dist > 88.0);
    el.style.display = 'inline-flex';
    el.style.left = `${sx.toFixed(1)}px`;
    el.style.top = `${sy.toFixed(1)}px`;
  });
}

// ============================================================
// 3D Metric Distance Ruler
// ============================================================
function clearRuler() {
  rulerPoints = [];
  while (rulerGroup.children.length > 0) {
    const child = rulerGroup.children.pop();
    child.geometry?.dispose();
    child.material?.dispose();
  }
  if (rulerLabelEl) {
    rulerLabelEl.remove();
    rulerLabelEl = null;
  }
}

function addRulerPoint(pt) {
  if (rulerPoints.length >= 2) clearRuler();
  rulerPoints.push(pt.clone());
  const sphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.28, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
  );
  sphere.position.copy(pt);
  rulerGroup.add(sphere);

  if (rulerPoints.length === 2) {
    const lineGeo = new THREE.BufferGeometry().setFromPoints(rulerPoints);
    rulerGroup.add(new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: 0x38bdf8 })));
    const dist = rulerPoints[0].distanceTo(rulerPoints[1]);
    rulerLabelEl = document.createElement('div');
    rulerLabelEl.className = 'ruler-label';
    rulerLabelEl.textContent = `${dist.toFixed(1).replace('.', ',')} m`;
    overlayLayer.appendChild(rulerLabelEl);
    showToast(`Distance mesurée : ${dist.toFixed(1).replace('.', ',')} m`);
  } else {
    showToast('Point 1 posé — touchez un 2e point pour mesurer');
  }
  requestRenderBurst(4);
}

function updateRulerLabelProjection() {
  if (!rulerLabelEl || rulerPoints.length < 2) return;
  _projVec.copy(rulerPoints[0]).add(rulerPoints[1]).multiplyScalar(0.5);
  _projVec.y += 1.0;
  _projVec.project(camera);
  if (_projVec.z > 1.0) {
    rulerLabelEl.style.display = 'none';
    return;
  }
  rulerLabelEl.style.display = 'block';
  rulerLabelEl.style.left = `${((_projVec.x * 0.5 + 0.5) * window.innerWidth).toFixed(1)}px`;
  rulerLabelEl.style.top = `${((-_projVec.y * 0.5 + 0.5) * window.innerHeight).toFixed(1)}px`;
}

// ============================================================
// Splat V1 Optional Loader & Zone Boot
// ============================================================
function disposeCurrentSplat() {
  clearTimeout(loadWatchdogTimer);
  if (currentSplatMesh) {
    scene.remove(currentSplatMesh);
    if (typeof currentSplatMesh.dispose === 'function') currentSplatMesh.dispose();
    currentSplatMesh = null;
  }
  if (currentBlobUrl) {
    URL.revokeObjectURL(currentBlobUrl);
    currentBlobUrl = null;
  }
}

function setOsmAndGridVisibility(visible) {
  if (currentOsmGroup) currentOsmGroup.visible = visible;
  grid.visible = visible;
  if (toggleOsmBtn) toggleOsmBtn.classList.toggle('active', visible);
}

function startLoadingProgress(label, sizeHint = '') {
  if (!loadingCurtain) return;
  loadingCurtain.classList.remove('hidden');
  if (loaderStatus) loaderStatus.textContent = sizeHint ? `Streaming ${label} (${sizeHint})…` : `${label}…`;
  let pct = 18;
  if (loaderFill) loaderFill.style.width = `${pct}%`;
  clearInterval(loaderTimer);
  loaderTimer = setInterval(() => {
    pct = Math.min(92, pct + (94 - pct) * 0.16);
    if (loaderFill) loaderFill.style.width = `${pct.toFixed(0)}%`;
  }, 200);
}

function finishLoadingProgress() {
  clearInterval(loaderTimer);
  if (loaderFill) loaderFill.style.width = '100%';
  setTimeout(() => {
    if (loadingCurtain) loadingCurtain.classList.add('hidden');
  }, 180);
}

function disposeCurrentPhotoMesh() {
  if (!currentPhotoMesh) return;
  scene.remove(currentPhotoMesh);
  currentPhotoMesh.traverse((obj) => {
    if (obj.isMesh) {
      obj.geometry?.dispose();
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of mats) {
        if (!m) continue;
        m.map?.dispose();
        m.emissiveMap?.dispose();
        m.dispose();
      }
    }
  });
  currentPhotoMesh = null;
  photoMeshMaterials = [];
}

function updateModeBadges() {
  const isPhotoTwin = currentManifest?.render_mode === 'solid_photo_twin' && Boolean(currentPhotoMesh);
  if (toggleHybridBtn) toggleHybridBtn.classList.toggle('active', hybridEnabled);
  if (toggleSplatV1Btn) toggleSplatV1Btn.classList.toggle('active', splatV1Enabled);
  if (toggleAcesBtn) toggleAcesBtn.classList.toggle('active', acesEnabled);
  if (splatBadgeEl) {
    if (splatV1Enabled) {
      splatBadgeEl.textContent = hybridEnabled ? 'Hybride + 3DGS V1' : '3DGS V1 · 2,91 M';
    } else if (isPhotoTwin) {
      const nTrees = currentManifest?.chajarati_trees?.length || 0;
      splatBadgeEl.textContent = `Photo-Twin 4K Solide · ${nTrees} arbres 3D`;
    } else {
      splatBadgeEl.textContent = 'Jumeau LOD3 · 20 fosses 3D';
    }
  }
  if (modeEl) {
    modeEl.textContent = splatV1Enabled
      ? 'Spark 2.4 (3DGS V1)'
      : (isPhotoTwin ? 'Maillage Solide 4×4K Photo' : 'Hybride LOD3 PBR');
  }
}

function loadPhotoTwinGlb(url, label = 'Photo-Twin 4K Solide') {
  return new Promise((resolve) => {
    disposeCurrentPhotoMesh();
    startLoadingProgress(label, '4×4K GLB');
    const loader = new GLTFLoader();
    const maxAniso = Math.min(16, renderer.capabilities.getMaxAnisotropy?.() || 8);

    loader.load(
      url,
      (gltf) => {
        const root = gltf.scene;
        root.name = 'casablanca_solid_photo_twin_glb';
        photoMeshMaterials = [];
        root.traverse((obj) => {
          if (!obj.isMesh) return;
          const srcMat = obj.material;
          const tex = srcMat?.map || null;
          if (tex) {
            tex.colorSpace = THREE.SRGBColorSpace;
            tex.anisotropy = maxAniso;
            tex.needsUpdate = true;
          }
          // Photo-true baked daylight shader: ~78% true 4K photo albedo + ~24% subtle 3D directional shading & shadows
          const photoMat = new THREE.MeshStandardMaterial({
            map: tex,
            color: new THREE.Color(0.24, 0.24, 0.24),
            emissiveMap: tex,
            emissive: new THREE.Color(0xffffff),
            emissiveIntensity: 0.78,
            roughness: 0.90,
            metalness: 0.02,
            side: THREE.DoubleSide,
          });
          obj.material = photoMat;
          obj.receiveShadow = true;
          obj.castShadow = false;
          photoMeshMaterials.push(photoMat);
        });
        currentPhotoMesh = root;
        currentPhotoMesh.visible = hybridEnabled;
        scene.add(currentPhotoMesh);
        syncAtmosphereToPhotoMesh();
        statusEl.textContent = `Prêt (${label})`;
        updateModeBadges();
        requestRenderBurst(6);
        finishLoadingProgress();
        resolve(true);
      },
      (xhr) => {
        if (xhr && xhr.total > 0 && loaderFill) {
          const pct = Math.min(96, Math.round((xhr.loaded / xhr.total) * 92));
          loaderFill.style.width = `${pct}%`;
          if (loaderStatus) {
            const mbLoaded = (xhr.loaded / (1024 * 1024)).toFixed(1);
            const mbTot = (xhr.total / (1024 * 1024)).toFixed(1);
            loaderStatus.textContent = `Chargement maillage photo 4K (${mbLoaded} / ${mbTot} Mo)…`;
          }
        }
      },
      (err) => {
        console.error('GLTFLoader solid photo-twin failed:', err);
        statusEl.textContent = 'Erreur chargement GLB';
        finishLoadingProgress();
        resolve(false);
      }
    );
  });
}

function mountSplatMesh({ url, label, paged = false, splatScale = 1.0, sizeHint = '', fallback = null }) {
  if (!SplatMesh || !sparkRenderer) return false;
  disposeCurrentSplat();
  startLoadingProgress(label, sizeHint);

  const modifier = ensureDynoAtmosphereModifier();
  const lodScale = sharp360Enabled ? 1.0 : 1.6;
  const behindFov = sharp360Enabled ? 0.65 : 0.20;
  const options = paged
    ? { url, paged: true, lodScale, behindFoveate: behindFov }
    : { url, extSplats: false, lod: false };
  if (modifier) options.worldModifiers = [modifier];

  let settled = false;
  const triggerFallback = (reason) => {
    if (settled) return;
    settled = true;
    clearTimeout(loadWatchdogTimer);
    if (fallback && fallback.url && fallback.url !== url) {
      mountSplatMesh({ ...fallback, splatScale, fallback: null });
    } else {
      statusEl.textContent = `Prêt (Hybride LOD3)`;
      finishLoadingProgress();
    }
  };

  options.onLoad = () => {
    if (settled) return;
    settled = true;
    clearTimeout(loadWatchdogTimer);
    statusEl.textContent = `Prêt (${label})`;
    syncAtmosphereToSplat();
    applySharp360Setting();
    requestRenderBurst(4);
    finishLoadingProgress();
  };

  try {
    currentSplatMesh = new SplatMesh(options);
    if (currentSplatMesh.initialized && typeof currentSplatMesh.initialized.catch === 'function') {
      currentSplatMesh.initialized.catch((err) => triggerFallback(err?.message || 'réseau'));
    }
  } catch (err) {
    triggerFallback(err?.message || 'init');
    return false;
  }

  loadWatchdogTimer = setTimeout(() => {
    if (!settled) triggerFallback('délai réseau');
  }, 45000);

  if (splatScale && Math.abs(splatScale - 1.0) > 1e-3) currentSplatMesh.scale.setScalar(splatScale);
  if (flip180Enabled) currentSplatMesh.quaternion.set(1, 0, 0, 0);
  scene.add(currentSplatMesh);
  syncAtmosphereToSplat();
  requestRenderBurst(3);
  return true;
}

async function mountManifestSplat(manifest) {
  const splatScale = Number(manifest.splat_scale || 1.0);
  const fastEntry = manifest.fast_spz_url
    ? { url: manifest.fast_spz_url, label: 'SPZ v3 Fluide', paged: false, isFast: true, sizeHint: '29,4 Mo' }
    : null;
  const ultraEntry = (manifest.spz_url || manifest.splat_url)
    ? { url: manifest.spz_url || manifest.splat_url, label: 'SPZ v3 Ultra', paged: false, isFast: false, sizeHint: '72,5 Mo' }
    : null;
  const candidates = activeQualityTier === 'fast'
    ? [
        { url: manifest.rad_lod_url, label: 'RAD LoD', paged: true, isFast: false, sizeHint: 'LoD' },
        fastEntry,
        ultraEntry,
      ]
    : [
        { url: manifest.rad_lod_url, label: 'RAD LoD', paged: true, isFast: false, sizeHint: 'LoD' },
        ultraEntry,
        fastEntry,
      ];

  for (const c of candidates) {
    if (!c || !c.url) continue;
    try {
      const head = await fetch(c.url, { method: 'HEAD' });
      if (!head.ok) continue;
      const fallback = (!c.isFast && fastEntry && fastEntry.url !== c.url) ? fastEntry : null;
      return mountSplatMesh({ url: c.url, label: c.label, paged: c.paged, splatScale, sizeHint: c.sizeHint, fallback });
    } catch {
      // try next candidate
    }
  }
  return false;
}

async function loadZone(zoneId) {
  statusEl.textContent = `Chargement ${zoneId}…`;
  if (currentOsmGroup) {
    scene.remove(currentOsmGroup);
    currentOsmGroup = null;
  }
  if (hybridTwin) {
    scene.remove(hybridTwin.root);
    hybridTwin.dispose();
    hybridTwin = null;
  }
  disposeCurrentPhotoMesh();
  disposeCurrentSplat();
  closeTreeCard();
  clearRuler();

  let manifest = null;
  for (const file of ['scene_manifest_live.json', 'scene_manifest.json']) {
    try {
      const resp = await fetch(`./assets/${zoneId}/${file}`, { cache: 'no-store' });
      if (resp.ok) {
        manifest = await resp.json();
        break;
      }
    } catch {
      // fallback
    }
  }
  if (!manifest) {
    statusEl.textContent = `Manifeste introuvable (${zoneId})`;
    finishLoadingProgress();
    return;
  }
  currentManifest = manifest;

  // Populate bottom Visite Mairie preset buttons
  presetContainer.innerHTML = '';
  (manifest.camera_presets || []).forEach((preset, idx) => {
    const btn = document.createElement('button');
    btn.dataset.presetId = preset.id;
    btn.textContent = preset.name;
    btn.title = preset.subtitle || preset.name;
    btn.addEventListener('click', () => flyToPreset(preset));
    presetContainer.appendChild(btn);
    if (idx === 0) flyToPreset(preset, { immediate: true });
  });

  const isPhotoTwin = manifest.render_mode === 'solid_photo_twin' && Boolean(manifest.glb_url);

  // In solid_photo_twin mode: mount ONLY the real-position Chajarati 3D trees & tree pits (NO procedural buildings!)
  hybridTwin = createCasablancaHybridTwin(manifest, { treesOnly: isPhotoTwin });
  hybridTwin.root.visible = hybridEnabled;
  hybridTwin.setMoodLighting(currentMoodKey);
  hybridTwin.setChajaratiRingsVisible(true);
  scene.add(hybridTwin.root);

  buildTreePins(manifest);
  updateModeBadges();

  // Optional OSM massing prior OBJ loaded quietly in background
  if (manifest.osm_massing_obj_url) {
    new OBJLoader().load(
      manifest.osm_massing_obj_url,
      (obj) => {
        obj.traverse((c) => {
          if (c.isMesh) {
            c.material = new THREE.MeshStandardMaterial({
              color: 0x38bdf8, roughness: 0.45, metalness: 0.25,
              transparent: true, opacity: 0.5, wireframe: wireframeEnabled,
            });
          }
        });
        currentOsmGroup = obj;
        currentOsmGroup.visible = false;
        scene.add(currentOsmGroup);
      },
      undefined,
      () => {}
    );
  }

  if (isPhotoTwin && !splatV1Enabled) {
    acesEnabled = false;
    applyToneMapping();
    await loadPhotoTwinGlb(manifest.glb_url, 'Pilote 100 m Photo-Twin 4K');
  } else if (splatV1Enabled) {
    await mountManifestSplat(manifest);
  } else {
    statusEl.textContent = 'Prêt (Hybride LOD3)';
    requestRenderBurst(5);
    finishLoadingProgress();
  }
}

// ============================================================
// Pointer, Direct 3D Tree/Pit Picking, Ruler & Keyboard Events
// ============================================================
let pointerDownPos = { x: 0, y: 0 };
renderer.domElement.addEventListener('pointerdown', (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
  if (guidedTourActive) setGuidedTour(false);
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
  walkYaw -= dx * 0.0032;
  walkPitch = THREE.MathUtils.clamp(walkPitch - dy * 0.0032, THREE.MathUtils.degToRad(-82), THREE.MathUtils.degToRad(85));
  requestRenderBurst(2);
});

renderer.domElement.addEventListener('pointerup', (e) => {
  isDragging360 = false;
  const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  if (moved > 6) return; // Ignore orbit drags

  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(
    ((e.clientX - rect.left) / rect.width) * 2 - 1,
    -((e.clientY - rect.top) / rect.height) * 2 + 1
  );
  raycaster.setFromCamera(ndc, camera);

  // 1. 3D Distance Ruler takes priority when active (raycasts solid photo-mesh first, then ground plane!)
  if (rulerEnabled) {
    if (currentPhotoMesh && currentPhotoMesh.visible) {
      const mHits = raycaster.intersectObject(currentPhotoMesh, true);
      if (mHits.length > 0) {
        addRulerPoint(mHits[0].point);
        return;
      }
    }
    const hit = new THREE.Vector3();
    if (raycaster.ray.intersectPlane(groundPlane, hit)) addRulerPoint(hit);
    return;
  }

  // 2. Direct 3D Click/Tap on any Palm Tree, Ficus, OR Granite Tree Pit!
  if (hybridTwin && hybridEnabled && currentManifest?.chajarati_trees) {
    const hits = raycaster.intersectObjects(hybridTwin.treesGroup.children, true);
    if (hits.length > 0) {
      const treeId = hits[0].object?.userData?.treeId;
      if (treeId) {
        const tree = currentManifest.chajarati_trees.find((t) => t.id === treeId);
        if (tree) openTreeCard(tree);
      }
    }
  }
});
renderer.domElement.addEventListener('pointercancel', () => { isDragging360 = false; });

renderer.domElement.addEventListener(
  'wheel',
  (e) => {
    if (navMode !== 'walk360') return;
    e.preventDefault();
    applyResponsiveFov(baseFovDeg + Math.sign(e.deltaY) * 2.5);
    requestRenderBurst(2);
  },
  { passive: false }
);

window.addEventListener('keydown', (e) => {
  if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  const k = e.key.toLowerCase();
  if (k === 'h') { setZenMode(!zenMode); return; }
  if (k === 'escape') {
    if (treeCard.classList.contains('visible')) closeTreeCard();
    else if (settingsOpen) setSettingsOpen(false);
    else if (rulerEnabled) toggleRulerBtn.click();
    return;
  }
  keysPressed.add(k);
});
window.addEventListener('keyup', (e) => keysPressed.delete(e.key.toLowerCase()));

// ============================================================
// UI Controls Wiring
// ============================================================
zoneSelect.addEventListener('change', () => loadZone(zoneSelect.value));
toggleSettingsBtn.addEventListener('click', () => setSettingsOpen(!settingsOpen));
toggleHudBtn.addEventListener('click', () => setZenMode(true));
restoreHudBtn.addEventListener('click', () => setZenMode(false));

toggleChajaratiBtn.addEventListener('click', () => {
  chajaratiPinsVisible = !chajaratiPinsVisible;
  toggleChajaratiBtn.classList.toggle('active-emerald', chajaratiPinsVisible);
  chajaratiBar.classList.toggle('visible', chajaratiPinsVisible);
  if (hybridTwin) hybridTwin.setChajaratiRingsVisible(true);
  if (chajaratiPinsVisible) {
    showToast('Pastilles Chajarati affichées — touchez un arbre ou sa fosse en 3D');
  }
  requestRenderBurst(3);
});

chajaratiBar.querySelectorAll('[data-tree-filter]').forEach((pill) => {
  pill.addEventListener('click', () => {
    chajaratiFilter = pill.dataset.treeFilter;
    chajaratiBar.querySelectorAll('[data-tree-filter]').forEach((p) => p.classList.remove('active'));
    pill.classList.add('active');
    requestRenderBurst(2);
  });
});

tcClose.addEventListener('click', closeTreeCard);
if (tcZoomPitBtn) tcZoomPitBtn.addEventListener('click', zoomToSelectedTreePit);
tcReportBtn.addEventListener('click', () => {
  if (!selectedTreeId) return;
  showToast(`Ticket d'intervention Chajarati créé pour ${selectedTreeId} ✓`);
});

toggleRulerBtn.addEventListener('click', () => {
  rulerEnabled = !rulerEnabled;
  toggleRulerBtn.classList.toggle('active', rulerEnabled);
  if (!rulerEnabled) clearRuler();
  else showToast('Règle 3D active — touchez 2 points sur une façade ou au sol pour mesurer');
});

toggleTourBtn.addEventListener('click', () => setGuidedTour(!guidedTourActive));
document.querySelectorAll('[data-nav]').forEach((btn) => {
  btn.addEventListener('click', () => setNavMode(btn.dataset.nav));
});

toggleAutoPanBtn.addEventListener('click', (e) => {
  autoPan360 = !autoPan360;
  e.currentTarget.classList.toggle('active', autoPan360);
  if (navMode === 'orbit') controls.autoRotate = autoPan360;
});

toggleSharp360Btn.addEventListener('click', (e) => {
  sharp360Enabled = !sharp360Enabled;
  e.currentTarget.classList.toggle('active', sharp360Enabled);
  applySharp360Setting();
});

fovSlider.addEventListener('input', () => {
  applyResponsiveFov(Number(fovSlider.value));
  requestRenderBurst(2);
});

toggleFullscreenBtn.addEventListener('click', async () => {
  try {
    if (!document.fullscreenElement) await document.documentElement.requestFullscreen();
    else await document.exitFullscreen();
  } catch {}
});

if (toggleHybridBtn) {
  toggleHybridBtn.addEventListener('click', () => {
    hybridEnabled = !hybridEnabled;
    if (hybridTwin) hybridTwin.root.visible = hybridEnabled;
    if (currentPhotoMesh) currentPhotoMesh.visible = hybridEnabled;
    updateModeBadges();
    requestRenderBurst(4);
  });
}

if (toggleSplatV1Btn) {
  toggleSplatV1Btn.addEventListener('click', async () => {
    splatV1Enabled = !splatV1Enabled;
    if (splatV1Enabled && currentManifest) {
      acesEnabled = false;
      applyToneMapping();
      await mountManifestSplat(currentManifest);
    } else {
      disposeCurrentSplat();
      const isPhotoTwin = currentManifest?.render_mode === 'solid_photo_twin' && Boolean(currentPhotoMesh);
      acesEnabled = !isPhotoTwin;
      applyToneMapping();
      statusEl.textContent = isPhotoTwin ? 'Prêt (Photo-Twin 4K Solide)' : 'Prêt (Hybride LOD3)';
    }
    updateModeBadges();
    requestRenderBurst(4);
  });
}

if (toggleQualityBtn) {
  toggleQualityBtn.addEventListener('click', async () => {
    activeQualityTier = activeQualityTier === 'fast' ? 'ultra' : 'fast';
    toggleQualityBtn.textContent = activeQualityTier === 'fast' ? '3DGS : Fluide' : '3DGS : Ultra';
    if (splatV1Enabled && currentManifest) {
      await mountManifestSplat(currentManifest);
    } else {
      showToast(`Qualité 3DGS V1 réglée sur ${activeQualityTier === 'fast' ? 'Fluide (29 Mo)' : 'Ultra (72 Mo)'}`);
    }
  });
}

if (btnSnapshot) {
  btnSnapshot.addEventListener('click', () => {
    renderer.render(scene, camera);
    const link = document.createElement('a');
    link.download = `casablanca_3d_${zoneSelect.value}.png`;
    link.href = renderer.domElement.toDataURL('image/png');
    link.click();
    showToast('Capture PNG haute définition téléchargée');
  });
}

// WebXR immersive-vr auto-detection
if (btnVr && navigator.xr && typeof navigator.xr.isSessionSupported === 'function') {
  navigator.xr.isSessionSupported('immersive-vr').then((supported) => {
    if (!supported) return;
    btnVr.disabled = false;
    let currentXrSession = null;
    btnVr.addEventListener('click', async () => {
      if (currentXrSession) { await currentXrSession.end(); return; }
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
  requestRenderBurst(3);
});

toggleAcesBtn.addEventListener('click', (e) => {
  acesEnabled = !acesEnabled;
  e.currentTarget.classList.toggle('active', acesEnabled);
  applyToneMapping();
  requestRenderBurst(3);
});

toggleHazeBtn.addEventListener('click', (e) => {
  hazeEnabled = !hazeEnabled;
  e.currentTarget.classList.toggle('active', hazeEnabled);
  applyMood(currentMoodKey);
});

toggleOsmBtn.addEventListener('click', () => {
  const next = currentOsmGroup ? !currentOsmGroup.visible : !grid.visible;
  setOsmAndGridVisibility(next);
  requestRenderBurst(3);
});

toggleWireBtn.addEventListener('click', (e) => {
  wireframeEnabled = !wireframeEnabled;
  e.currentTarget.classList.toggle('active', wireframeEnabled);
  if (currentOsmGroup) {
    currentOsmGroup.traverse((c) => { if (c.isMesh && c.material) c.material.wireframe = wireframeEnabled; });
  }
  for (const mat of photoMeshMaterials) mat.wireframe = wireframeEnabled;
  requestRenderBurst(3);
});

toggleFlipBtn.addEventListener('click', (e) => {
  flip180Enabled = !flip180Enabled;
  e.currentTarget.classList.toggle('active', flip180Enabled);
  if (currentSplatMesh) {
    if (flip180Enabled) currentSplatMesh.quaternion.set(1, 0, 0, 0);
    else currentSplatMesh.quaternion.identity();
  }
  requestRenderBurst(4);
});

// Drag & Drop local .glb / .rad / .spz / .sog / .ply support
['dragenter', 'dragover'].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add('dragover'); })
);
['dragleave', 'drop'].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove('dragover'); })
);
dropzone.addEventListener('drop', async (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  const lower = file.name.toLowerCase();
  const blobUrl = URL.createObjectURL(file);
  if (lower.endsWith('.glb') || lower.endsWith('.gltf')) {
    await loadPhotoTwinGlb(blobUrl, file.name);
    currentBlobUrl = blobUrl;
    return;
  }
  if (!SplatMesh || !sparkRenderer) return;
  splatV1Enabled = true;
  mountSplatMesh({ url: blobUrl, label: file.name, paged: lower.endsWith('.rad'), splatScale: 1.0 });
  currentBlobUrl = blobUrl;
  updateModeBadges();
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  renderer.setSize(window.innerWidth, window.innerHeight);
  applyResponsiveFov(baseFovDeg);
  requestRenderBurst(4);
});

// Initialize
toggleChajaratiBtn.classList.remove('active-emerald');
applyMood('day');
loadZone(zoneSelect.value);

// ============================================================
// Main Render Loop
// ============================================================
function stepWalk360(dt) {
  if (autoPan360 && !isDragging360) walkYaw -= 0.20 * dt;
  camera.rotation.set(walkPitch, walkYaw, 0, 'YXZ');
  const speed = (keysPressed.has('shift') ? 24.0 : 8.0) * dt;
  camera.getWorldDirection(_fwdVec);
  _fwdVec.y = 0;
  if (_fwdVec.lengthSq() > 1e-6) _fwdVec.normalize();
  _rightVec.crossVectors(_fwdVec, camera.up).normalize();

  if (keysPressed.has('w') || keysPressed.has('z') || keysPressed.has('arrowup')) camera.position.addScaledVector(_fwdVec, speed);
  if (keysPressed.has('s') || keysPressed.has('arrowdown')) camera.position.addScaledVector(_fwdVec, -speed);
  if (keysPressed.has('d') || keysPressed.has('arrowright')) camera.position.addScaledVector(_rightVec, speed);
  if (keysPressed.has('a') || keysPressed.has('q') || keysPressed.has('arrowleft')) camera.position.addScaledVector(_rightVec, -speed);
  if (keysPressed.has('e') || keysPressed.has(' ')) camera.position.y += speed * 0.7;
  if (keysPressed.has('c')) camera.position.y = Math.max(1.2, camera.position.y - speed * 0.7);
}

function stepGuidedTour(dt) {
  const presets = currentManifest?.camera_presets || [];
  if (presets.length < 2) return;
  const segDur = 7.0;
  guidedTourClock += dt;
  const totalDur = segDur * presets.length;
  const t = guidedTourClock % totalDur;
  const idx = Math.floor(t / segDur);
  const nextIdx = (idx + 1) % presets.length;
  const u = (t - idx * segDur) / segDur;
  const ease = u * u * (3.0 - 2.0 * u);
  const a = presetToThree(presets[idx]);
  const b = presetToThree(presets[nextIdx]);
  camera.position.lerpVectors(a.pos, b.pos, ease);
  controls.target.lerpVectors(a.tgt, b.tgt, ease);
  highlightActivePreset(presets[u < 0.5 ? idx : nextIdx].id);
  controls.update();
}

function animate() {
  const dt = Math.min(_clock.getDelta(), 0.1);
  skyUniforms.uTime.value += dt;
  if (hybridTwin && hybridEnabled && !isSoftwareWebGL) {
    hybridTwin.updateWind(skyUniforms.uTime.value);
  }

  if (navMode === 'walk360') {
    stepWalk360(dt);
  } else if (guidedTourActive) {
    stepGuidedTour(dt);
  } else {
    if (animTargetPos && animTargetLook) {
      const lerpAlpha = isSoftwareWebGL ? 0.5 : 0.085;
      camera.position.lerp(animTargetPos, lerpAlpha);
      controls.target.lerp(animTargetLook, lerpAlpha);
      if (camera.position.distanceTo(animTargetPos) < 0.25) {
        camera.position.copy(animTargetPos);
        controls.target.copy(animTargetLook);
        animTargetPos = null;
        animTargetLook = null;
        requestRenderBurst(3);
      }
    }
    controls.update();
  }

  if (dynoState.camPos) dynoState.camPos.value.copy(camera.position);
  if (sparkRenderer && dofEnabled) {
    sparkRenderer.focalDistance = navMode === 'walk360' ? 22.0 : Math.max(2.0, camera.position.distanceTo(controls.target));
    sparkRenderer.apertureAngle = 0.004;
  }

  updateTreePinsProjection();
  updateRulerLabelProjection();
  updateCompassTelemetry();

  const nowMs = performance.now();
  const camSig = `${camera.position.x.toFixed(2)},${camera.position.y.toFixed(2)},${camera.position.z.toFixed(2)}|${camera.quaternion.x.toFixed(4)},${camera.quaternion.y.toFixed(4)},${camera.quaternion.z.toFixed(4)},${camera.quaternion.w.toFixed(4)}|${camera.fov.toFixed(1)}`;
  if (camSig !== lastCamSig) {
    lastCamSig = camSig;
    renderBurstFrames = Math.max(renderBurstFrames, isSoftwareWebGL ? 2 : 3);
  }

  if (!isSoftwareWebGL) {
    renderer.render(scene, camera);
    lastRenderTimeMs = nowMs;
  } else {
    const activeAnim = guidedTourActive || autoPan360 || Boolean(animTargetPos);
    if ((renderBurstFrames > 0 || activeAnim) && (nowMs - lastRenderTimeMs >= 180)) {
      renderer.render(scene, camera);
      lastRenderTimeMs = performance.now();
      if (renderBurstFrames > 0) renderBurstFrames -= 1;
    }
  }
}
renderer.setAnimationLoop(animate);
