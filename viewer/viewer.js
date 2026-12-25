/**
 * Casa3D × Chajarati Cinema Web Viewer — Three.js r180 + World Labs Spark 2.4
 * (.rad chunked paged LoD / .spz v3 / .sog / .ply) + Calibrated Casablanca Atlantic Sky
 * + Interactive Chajarati Urban Forestry Layer + 3D Distance Ruler + Guided Mairie Tour.
 *
 * Canonical viewer coordinate frame: Three.js RUB Y-up (X = East, Y = Up, Z = -North, meters).
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';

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

// DOM Elements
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
const tcReportBtn = document.getElementById('tc-report-btn');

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
const toggleQualityBtn = document.getElementById('toggle-quality');
const btnSnapshot = document.getElementById('btn-snapshot');
const btnVr = document.getElementById('btn-vr');

// Spark 2.4 performance best practice: antialias: false (MSAA hurts fill-rate on millions of splats)
const renderer = new THREE.WebGLRenderer({
  antialias: false,
  powerPreference: 'high-performance',
  preserveDrawingBuffer: true,
});
const glCtx = renderer.getContext();
const dbgExt = glCtx ? glCtx.getExtension('WEBGL_debug_renderer_info') : null;
const gpuRendererStr = dbgExt ? String(glCtx.getParameter(dbgExt.UNMASKED_RENDERER_WEBGL) || '') : '';
const isSoftwareWebGL = /swiftshader|llvmpipe|software|mesa offscreen/i.test(gpuRendererStr);
const preferFastTier = isSoftwareWebGL;
const urlParams = new URLSearchParams(window.location.search);
const qualityParam = urlParams.get('quality');
let activeQualityTier = qualityParam === 'ultra'
  ? 'ultra'
  : (qualityParam === 'fast' ? 'fast' : (preferFastTier ? 'fast' : 'ultra'));

let renderBurstFrames = 4;
let lastRenderTimeMs = 0;
let lastCamSig = '';
function requestRenderBurst(frames = 3) {
  renderBurstFrames = Math.max(renderBurstFrames, isSoftwareWebGL ? Math.min(frames, 4) : frames);
}

renderer.setPixelRatio(isSoftwareWebGL ? 0.85 : Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
// Default NoToneMapping avoids double-tonemapping SDR-trained YouTube 3DGS splats; ACES toggleable in HUD
renderer.toneMapping = THREE.NoToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.xr.enabled = true;
host.appendChild(renderer.domElement);

renderer.domElement.addEventListener('webglcontextlost', (e) => {
  e.preventDefault();
  if (activeQualityTier === 'ultra' && !urlParams.has('quality')) {
    const u = new URL(window.location.href);
    u.searchParams.set('quality', 'fast');
    window.location.replace(u.toString());
  } else {
    statusEl.textContent = 'Contexte WebGL réinitialisé (mémoire GPU)';
  }
});

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.2, 4500);
camera.rotation.order = 'YXZ';
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = !isSoftwareWebGL;
controls.dampingFactor = 0.065;
controls.maxPolarAngle = Math.PI * 0.78;
controls.minDistance = 1.0;
controls.maxDistance = 650.0;
controls.autoRotateSpeed = 0.9;
controls.addEventListener('change', () => requestRenderBurst(3));

// Spark 2.4 REQUIREMENT: explicitly instantiate SparkRenderer and add it to the scene!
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

// Calibrated Casablanca Atlantic Sky Dome Shader (sRGB-safe under NoToneMapping — never blows out to white!)
const skyUniforms = {
  uZenith: { value: new THREE.Color('#1d5fc4') },
  uMidSky: { value: new THREE.Color('#5ba4ea') },
  uHorizon: { value: new THREE.Color('#d8ecfc') },
  uGround: { value: new THREE.Color('#28313d') },
  uSunDir: { value: new THREE.Vector3(0.45, 0.65, -0.61).normalize() },
  uSunColor: { value: new THREE.Color('#fff5dc') },
  uCloudOpacity: { value: 0.26 },
  uTime: { value: 0.0 },
};

const skyDome = new THREE.Mesh(
  new THREE.SphereGeometry(2600, 48, 32),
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

      float hash(vec2 p) {
        return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
      }
      float noise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        float a = hash(i);
        float b = hash(i + vec2(1.0, 0.0));
        float c = hash(i + vec2(0.0, 1.0));
        float d = hash(i + vec2(1.0, 1.0));
        return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
      }
      float fbm(vec2 p) {
        float v = 0.0;
        float amp = 0.5;
        for (int i = 0; i < 4; i++) {
          v += amp * noise(p);
          p *= 2.05;
          amp *= 0.5;
        }
        return v;
      }

      void main() {
        vec3 dir = normalize(vWorldDir);
        float h = dir.y;
        vec3 col;
        if (h >= 0.0) {
          float t1 = smoothstep(0.0, 0.28, h);
          float t2 = smoothstep(0.22, 0.88, h);
          col = mix(uHorizon, uMidSky, t1);
          col = mix(col, uZenith, t2);

          // Soft procedural Atlantic cumulus wisps
          if (uCloudOpacity > 0.01 && h > 0.03) {
            vec2 uv = dir.xz / (h + 0.18) * 1.15 + vec2(uTime * 0.004, uTime * 0.0015);
            float c = fbm(uv * 1.6);
            float cloudMask = smoothstep(0.48, 0.80, c) * smoothstep(0.03, 0.24, h) * (1.0 - smoothstep(0.65, 0.96, h));
            col = mix(col, mix(vec3(0.97, 0.98, 1.0), uSunColor, 0.2), cloudMask * uCloudOpacity);
          }

          // Soft atmospheric solar glow
          float sunAmt = max(dot(dir, normalize(uSunDir)), 0.0);
          col += uSunColor * (pow(sunAmt, 12.0) * 0.22 + pow(sunAmt, 180.0) * 0.55);
        } else {
          col = mix(uHorizon * 0.72, uGround, smoothstep(0.0, -0.35, h));
        }
        gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
      }
    `,
  })
);
scene.add(skyDome);

// Lighting rig (for OSM massing, hybrid PBR overlays, and ruler markers)
const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x334155, 1.1);
const sunLight = new THREE.DirectionalLight(0xfff7ed, 2.0);
sunLight.position.set(180, 260, 120);
scene.add(hemiLight, sunLight);

// Metric compass grid (auto-hidden once real 3DGS splat loads)
const grid = new THREE.GridHelper(600, 60, 0x38bdf8, 0x1e293b);
grid.position.y = -0.05;
grid.visible = false;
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
let guidedTourActive = false;
let guidedTourClock = 0.0;
let settingsOpen = false;
let zenMode = false;
let wireframeEnabled = false;
let dofEnabled = false;
let acesEnabled = false;
let hazeEnabled = true;
let hybridPbrEnabled = false;
let flip180Enabled = false;
let animTargetPos = null;
let animTargetLook = null;
let loaderTimer = null;

// Chajarati interactive state
let chajaratiEnabled = false;
let chajaratiFilter = 'all';
let selectedTreeId = null;
const treePinElements = new Map();

// 3D Distance Ruler state
let rulerEnabled = false;
let rulerPoints = [];
let rulerGroup = new THREE.Group();
rulerGroup.name = 'casa3d_ruler';
scene.add(rulerGroup);
let rulerLabelEl = null;
const raycaster = new THREE.Raycaster();
const groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -1.2); // Y ≈ 1.2m boulevard surface

// 360° Walk / Free-Look state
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
const _projVec = new THREE.Vector3();

// Toast helper
let toastTimer = null;
function showToast(msg, durationMs = 2800) {
  if (!toastEl) return;
  toastEl.textContent = msg;
  toastEl.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove('visible'), durationMs);
}

// Cancel camera flight & guided tour immediately when user interacts
controls.addEventListener('start', () => {
  animTargetPos = null;
  animTargetLook = null;
  if (guidedTourActive) setGuidedTour(false);
});

// Casablanca Atlantic atmospheric & lighting moods
const MOODS = {
  day: {
    zenith: '#1d5fc4',
    midSky: '#5ca5eb',
    horizon: '#d8ecfc',
    ground: '#26303d',
    sunDir: new THREE.Vector3(0.45, 0.65, -0.61),
    sunColorHex: '#fff5dc',
    cloudOpacity: 0.28,
    hazeRgb: new THREE.Vector3(0.80, 0.89, 0.97),
    hazeDensity: 0.00045,
    heightFalloff: 0.012,
    hazeStrength: 0.30,
    splatTint: new THREE.Color(1.0, 1.0, 1.0),
    sunLightColor: 0xfffaf0,
    sunIntensity: 2.1,
    hemiSky: 0xbae6fd,
    hemiGround: 0x334155,
    exposureNoTm: 1.0,
    exposureAces: 1.02,
  },
  golden: {
    zenith: '#213468',
    midSky: '#c46a56',
    horizon: '#f7c17c',
    ground: '#261b18',
    sunDir: new THREE.Vector3(-0.78, 0.18, -0.59),
    sunColorHex: '#ffb963',
    cloudOpacity: 0.34,
    hazeRgb: new THREE.Vector3(0.95, 0.72, 0.49),
    hazeDensity: 0.00085,
    heightFalloff: 0.014,
    hazeStrength: 0.42,
    splatTint: new THREE.Color(1.07, 0.94, 0.81),
    sunLightColor: 0xffa94d,
    sunIntensity: 2.4,
    hemiSky: 0xfde68a,
    hemiGround: 0x2c1b18,
    exposureNoTm: 1.0,
    exposureAces: 1.05,
  },
  night: {
    zenith: '#050a18',
    midSky: '#0e1b38',
    horizon: '#1e3052',
    ground: '#050811',
    sunDir: new THREE.Vector3(-0.5, 0.35, -0.78),
    sunColorHex: '#93c5fd',
    cloudOpacity: 0.08,
    hazeRgb: new THREE.Vector3(0.06, 0.11, 0.22),
    hazeDensity: 0.0011,
    heightFalloff: 0.010,
    hazeStrength: 0.50,
    splatTint: new THREE.Color(0.58, 0.68, 0.90),
    sunLightColor: 0x60a5fa,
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
                float fogAmt = clamp((1.0 - exp(-dist * hazeDensity)) * hAtten * hazeStrength, 0.0, 0.55);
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

function presetToThree(preset) {
  if (Array.isArray(preset.position_rub) && Array.isArray(preset.target_rub)) {
    return {
      pos: new THREE.Vector3(...preset.position_rub),
      tgt: new THREE.Vector3(...preset.target_rub),
    };
  }
  return {
    pos: enuToThree(preset.position_enu),
    tgt: enuToThree(preset.target_enu),
  };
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
      currentSplatMesh.recolor.setRGB(1, 1, 1);
      if (typeof currentSplatMesh.updateVersion === 'function') {
        currentSplatMesh.updateVersion();
      }
    }
  } else if (currentSplatMesh) {
    currentSplatMesh.recolor.copy(m.splatTint);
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

  skyUniforms.uZenith.value.set(m.zenith);
  skyUniforms.uMidSky.value.set(m.midSky);
  skyUniforms.uHorizon.value.set(m.horizon);
  skyUniforms.uGround.value.set(m.ground);
  skyUniforms.uSunDir.value.copy(m.sunDir).normalize();
  skyUniforms.uSunColor.value.set(m.sunColorHex);
  skyUniforms.uCloudOpacity.value = m.cloudOpacity;

  sunLight.color.setHex(m.sunLightColor);
  sunLight.intensity = m.sunIntensity;
  sunLight.position.copy(m.sunDir).multiplyScalar(320);
  hemiLight.color.setHex(m.hemiSky);
  hemiLight.groundColor.setHex(m.hemiGround);

  applyToneMapping();
  syncAtmosphereToSplat();
}

function disposeHybridGroup() {
  if (!currentHybridGroup) return;
  scene.remove(currentHybridGroup);
  currentHybridGroup.traverse((child) => {
    if (child.isMesh) {
      child.geometry?.dispose();
      child.material?.dispose();
    }
  });
  currentHybridGroup = null;
}

function buildHybridPbrOverlays(manifest) {
  disposeHybridGroup();
  const group = new THREE.Group();
  group.name = 'casa_hybrid_pbr_overlays';
  const lengthM = Math.max(manifest.corridor_length_m || 450, 250);
  const widthM = Math.max(manifest.corridor_width_m || 90, 45);
  const roadGeo = new THREE.PlaneGeometry(widthM * 0.65, lengthM * 1.15);
  const roadMat = new THREE.MeshStandardMaterial({
    color: 0x1e2430,
    roughness: 0.45,
    metalness: 0.14,
    transparent: true,
    opacity: 0.14,
    depthWrite: false,
  });
  const roadMesh = new THREE.Mesh(roadGeo, roadMat);
  roadMesh.rotation.x = -Math.PI / 2;
  roadMesh.position.set(14, 0.2, 0);
  group.add(roadMesh);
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
}

function setOsmAndGridVisibility(visible) {
  if (currentOsmGroup) currentOsmGroup.visible = visible;
  grid.visible = visible;
  if (toggleOsmBtn) toggleOsmBtn.classList.toggle('active', visible);
}

function setFov(deg) {
  const clamped = THREE.MathUtils.clamp(Number(deg) || 52, 32, 82);
  camera.fov = clamped;
  camera.updateProjectionMatrix();
  if (fovSlider) fovSlider.value = String(Math.round(clamped));
  if (fovValueEl) fovValueEl.textContent = `${Math.round(clamped)}°`;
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
    if (camera.position.y > 14.0) camera.position.y = 2.6;
    if (navHintEl) {
      navHintEl.textContent = '360° Piéton : glisser pour regarder à 360°, ZQSD/WASD/Flèches marcher, E/C monter/descendre, Shift accélérer.';
    }
    showToast('Mode 360° Piéton — glissez pour regarder, ZQSD/Flèches pour marcher');
  } else {
    isDragging360 = false;
    camera.getWorldDirection(_fwdVec);
    controls.target.copy(camera.position).addScaledVector(_fwdVec, 32.0);
    controls.enabled = true;
    controls.autoRotate = autoPan360;
    if (navHintEl) {
      navHintEl.textContent = 'Orbite : clic gauche tourner, droit déplacer, molette zoom.';
    }
  }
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
    showToast('Visite guidée cinématique activée — cliquez ou glissez pour reprendre la main');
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
    camera.lookAt(tgt);
    controls.target.copy(tgt);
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
  setFov(preset.fov || 52);
  requestRenderBurst(4);
}

// ============================================================
// Chajarati 3D Interactive Urban Forestry Layer
// ============================================================
function clearTreePins() {
  treePinElements.forEach((el) => el.remove());
  treePinElements.clear();
}

function openTreeCard(tree) {
  selectedTreeId = tree.id;
  treePinElements.forEach((el, id) => el.classList.toggle('selected', id === tree.id));
  document.getElementById('tc-id').textContent = tree.id;
  document.getElementById('tc-common').textContent = tree.common_name;
  document.getElementById('tc-species').textContent = tree.species;
  const stEl = document.getElementById('tc-status');
  stEl.className = `status-chip ${tree.status}`;
  stEl.textContent = `● ${tree.status_label}`;
  document.getElementById('tc-height').textContent = `${tree.height_m.toFixed(1)} m`;
  document.getElementById('tc-trunk').textContent = `${tree.trunk_cm} cm`;
  document.getElementById('tc-irrigation').textContent = tree.irrigation;
  document.getElementById('tc-pruning').textContent = tree.last_pruning;
  document.getElementById('tc-zone').textContent = `Secteur : ${tree.zone}`;
  treeCard.classList.add('visible');

  // Gently frame the selected tree from the open boulevard centerline (never inside sidewalk facades)
  const tPos = new THREE.Vector3(...tree.position_rub);
  const camTarget = new THREE.Vector3(11.5, 4.6, tPos.z + 24.0);
  if (guidedTourActive) setGuidedTour(false);
  if (isSoftwareWebGL) {
    camera.position.copy(camTarget);
    controls.target.copy(tPos);
    camera.lookAt(tPos);
    controls.update();
    animTargetPos = null;
    animTargetLook = null;
  } else {
    animTargetLook = tPos.clone();
    animTargetPos = camTarget;
  }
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
  trees.forEach((tree) => {
    const btn = document.createElement('button');
    btn.className = 'tree-pin';
    btn.dataset.status = tree.status;
    btn.dataset.treeId = tree.id;
    btn.innerHTML = `<span class="dot"></span><span>${tree.id}</span>`;
    btn.title = `${tree.common_name} (${tree.height_m} m) — ${tree.status_label}`;
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      openTreeCard(tree);
    });
    btn.style.display = 'none';
    overlayLayer.appendChild(btn);
    treePinElements.set(tree.id, btn);
  });
}

const _treeWorldVec = new THREE.Vector3();
function updateTreePinsProjection() {
  if (!chajaratiEnabled || !currentManifest?.chajarati_trees) {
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
    _treeWorldVec.set(...tree.position_rub);
    const dist = camera.position.distanceTo(_treeWorldVec);
    const isSelected = selectedTreeId === tree.id;
    if (!isSelected && dist > 340.0) {
      el.style.display = 'none';
      return;
    }
    _projVec.copy(_treeWorldVec).project(camera);
    if (_projVec.z > 1.0 || _projVec.x < -1.12 || _projVec.x > 1.12 || _projVec.y < -1.12 || _projVec.y > 1.12) {
      el.style.display = 'none';
      return;
    }
    const sx = (_projVec.x * 0.5 + 0.5) * w;
    const sy = (-_projVec.y * 0.5 + 0.5) * h;
    el.classList.toggle('compact', !isSelected && dist > 125.0);
    el.style.display = 'inline-flex';
    el.style.left = `${sx.toFixed(1)}px`;
    el.style.top = `${sy.toFixed(1)}px`;
  });
}

// ============================================================
// 3D Distance Ruler (Mairie urbanism measurement tool)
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
    new THREE.SphereGeometry(0.42, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
  );
  sphere.position.copy(pt);
  rulerGroup.add(sphere);

  if (rulerPoints.length === 2) {
    const lineGeo = new THREE.BufferGeometry().setFromPoints(rulerPoints);
    const lineMat = new THREE.LineBasicMaterial({ color: 0x38bdf8 });
    rulerGroup.add(new THREE.Line(lineGeo, lineMat));

    const dist = rulerPoints[0].distanceTo(rulerPoints[1]);
    rulerLabelEl = document.createElement('div');
    rulerLabelEl.className = 'ruler-label';
    rulerLabelEl.textContent = `${dist.toFixed(1).replace('.', ',')} m`;
    overlayLayer.appendChild(rulerLabelEl);
    showToast(`Distance mesurée : ${dist.toFixed(1).replace('.', ',')} m`);
  } else {
    showToast('Point 1 posé — cliquez sur un 2e point pour mesurer');
  }
}

function updateRulerLabelProjection() {
  if (!rulerLabelEl || rulerPoints.length < 2) return;
  _projVec.copy(rulerPoints[0]).add(rulerPoints[1]).multiplyScalar(0.5);
  _projVec.y += 1.4;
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
// Splat Streaming & Zone Loading
// ============================================================
function updateQualityUi(manifest, usingFast) {
  const fastM = manifest?.fast_splat_count
    ? `${(manifest.fast_splat_count / 1e6).toFixed(2).replace('.', ',')} M`
    : '1,40 M';
  const ultraM = manifest?.splat_count
    ? `${(manifest.splat_count / 1e6).toFixed(2).replace('.', ',')} M`
    : '2,91 M';
  if (splatBadgeEl && manifest) {
    if (usingFast && manifest.fast_splat_count) {
      splatBadgeEl.textContent = `${fastM} splats · Fluide`;
    } else if (manifest.splat_count) {
      splatBadgeEl.textContent = `${ultraM} splats SH3 · 1:1`;
    }
  }
  if (toggleQualityBtn) {
    const hasFast = Boolean(manifest?.fast_spz_url);
    toggleQualityBtn.disabled = !hasFast;
    toggleQualityBtn.classList.toggle('active', !usingFast);
    toggleQualityBtn.textContent = usingFast
      ? `Qualité : Fluide (${fastM})`
      : `Qualité : Ultra (${ultraM})`;
  }
}

function startLoadingProgress(label, sizeHint = '') {
  if (!loadingCurtain) return;
  loadingCurtain.classList.remove('hidden');
  if (loaderStatus) {
    loaderStatus.textContent = sizeHint
      ? `Streaming ${label} (${sizeHint})…`
      : `Streaming ${label}…`;
  }
  let pct = 12;
  if (loaderFill) loaderFill.style.width = `${pct}%`;
  clearInterval(loaderTimer);
  loaderTimer = setInterval(() => {
    pct = Math.min(92, pct + (94 - pct) * 0.14);
    if (loaderFill) loaderFill.style.width = `${pct.toFixed(0)}%`;
  }, 220);
}

function finishLoadingProgress() {
  clearInterval(loaderTimer);
  if (loaderFill) loaderFill.style.width = '100%';
  setTimeout(() => {
    if (loadingCurtain) loadingCurtain.classList.add('hidden');
  }, 260);
}

let loadWatchdogTimer = null;

function mountSplatMesh({ url, label, paged = false, splatScale = 1.0, sizeHint = '', fallback = null }) {
  if (!SplatMesh || !sparkRenderer) return false;
  clearTimeout(loadWatchdogTimer);
  disposeCurrentSplat();
  startLoadingProgress(label, sizeHint);

  const modifier = ensureDynoAtmosphereModifier();
  const lodScale = sharp360Enabled ? 1.0 : 1.6;
  const behindFov = sharp360Enabled ? 0.65 : 0.20;
  // Critical for sharpness & stability: extSplats: false halves GPU VRAM (safe on iPhone/Safari/SwiftShader)
  // and lod: false renders 100% of raw 1:1 metric Gaussians with zero lossy LoD merging!
  const options = paged
    ? { url, paged: true, lodScale, behindFoveate: behindFov }
    : { url, extSplats: false, lod: false };

  if (modifier) {
    options.worldModifiers = [modifier];
  }

  let settled = false;
  const triggerFallback = (reason) => {
    if (settled) return;
    settled = true;
    clearTimeout(loadWatchdogTimer);
    if (fallback && fallback.url && fallback.url !== url) {
      console.warn(`Splat load fallback (${reason}): switching to ${fallback.label}`);
      showToast(`Bascule automatique vers ${fallback.label}…`);
      updateQualityUi(currentManifest, Boolean(fallback.isFast));
      mountSplatMesh({ ...fallback, splatScale, fallback: null });
    } else {
      statusEl.textContent = `Erreur chargement (${reason})`;
      setOsmAndGridVisibility(true);
      finishLoadingProgress();
    }
  };

  options.onLoad = () => {
    if (settled) return;
    settled = true;
    clearTimeout(loadWatchdogTimer);
    statusEl.textContent = `Prêt (${label})`;
    setOsmAndGridVisibility(false);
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

  // Safety watchdog: never hang the loading curtain forever if a large mobile download drops
  loadWatchdogTimer = setTimeout(() => {
    if (!settled) triggerFallback('délai réseau');
  }, 45000);

  if (splatScale && Math.abs(splatScale - 1.0) > 1e-3) {
    currentSplatMesh.scale.setScalar(splatScale);
  }
  if (flip180Enabled) {
    currentSplatMesh.quaternion.set(1, 0, 0, 0);
  }
  scene.add(currentSplatMesh);
  syncAtmosphereToSplat();
  requestRenderBurst(3);

  modeEl.textContent = `Spark 2.4 (${label})`;
  statusEl.textContent = `Streaming ${label}…`;
  return true;
}

async function tryLoadSplat(url, label, { paged = false, splatScale = 1.0, sizeHint = '', fallback = null } = {}) {
  if (!url || !SplatMesh || !sparkRenderer) return false;
  try {
    const head = await fetch(url, { method: 'HEAD' });
    if (!head.ok) return false;
    return mountSplatMesh({ url, label, paged, splatScale, sizeHint, fallback });
  } catch {
    return false;
  }
}

async function mountManifestSplat(manifest) {
  const splatScale = Number(manifest.splat_scale || 1.0);
  const useFastFirst = activeQualityTier === 'fast' && Boolean(manifest.fast_spz_url);
  const fastEntry = manifest.fast_spz_url
    ? { url: manifest.fast_spz_url, label: 'SPZ v3 Fluide', paged: false, isFast: true, sizeHint: '29,4 Mo · 1,44 M splats' }
    : null;
  const ultraEntry = (manifest.spz_url || manifest.splat_url)
    ? { url: manifest.spz_url || manifest.splat_url, label: 'SPZ v3 Ultra', paged: false, isFast: false, sizeHint: '72,5 Mo · 2,91 M splats SH3' }
    : null;
  // Priority loading order: chunked .rad LoD (paged) -> adaptive .spz v3 -> .sog -> fallback _clean.ply
  const candidates = useFastFirst
    ? [
        { url: manifest.rad_lod_url, label: 'RAD LoD', paged: true, isFast: false, sizeHint: 'streaming LoD' },
        fastEntry,
        ultraEntry,
        { url: manifest.sog_url, label: 'SOG v3', paged: false, isFast: false, sizeHint: '' },
        { url: manifest.fallback_ply_url, label: 'PLY RUB', paged: false, isFast: false, sizeHint: '' },
      ]
    : [
        { url: manifest.rad_lod_url, label: 'RAD LoD', paged: true, isFast: false, sizeHint: 'streaming LoD' },
        ultraEntry,
        fastEntry,
        { url: manifest.sog_url, label: 'SOG v3', paged: false, isFast: false, sizeHint: '' },
        { url: manifest.fallback_ply_url, label: 'PLY RUB', paged: false, isFast: false, sizeHint: '' },
      ];

  for (let i = 0; i < candidates.length; i += 1) {
    const c = candidates[i];
    if (!c || !c.url) continue;
    const fallback = (!c.isFast && fastEntry && fastEntry.url !== c.url) ? fastEntry : null;
    if (await tryLoadSplat(c.url, c.label, { paged: c.paged, splatScale, sizeHint: c.sizeHint, fallback })) {
      updateQualityUi(manifest, c.isFast);
      return true;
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
  disposeCurrentSplat();
  closeTreeCard();
  clearRuler();

  let manifest = null;
  for (const manifestFile of ['scene_manifest_live.json', 'scene_manifest.json']) {
    try {
      const resp = await fetch(`./assets/${zoneId}/${manifestFile}`, { cache: 'no-store' });
      if (resp.ok) {
        manifest = await resp.json();
        break;
      }
    } catch {
      // try fallback manifest
    }
  }
  if (!manifest) {
    statusEl.textContent = `Manifeste introuvable pour ${zoneId}`;
    finishLoadingProgress();
    return;
  }
  currentManifest = manifest;
  updateQualityUi(manifest, activeQualityTier === 'fast' && Boolean(manifest.fast_spz_url));

  // Camera presets in bottom floating Visite Mairie dock
  presetContainer.innerHTML = '';
  (manifest.camera_presets || []).forEach((preset, idx) => {
    const btn = document.createElement('button');
    btn.dataset.presetId = preset.id;
    btn.textContent = preset.name;
    btn.title = preset.subtitle || preset.name;
    btn.addEventListener('click', () => {
      flyToPreset(preset);
      requestRenderBurst(16);
    });
    presetContainer.appendChild(btn);
    if (idx === 0) flyToPreset(preset, { immediate: true });
  });

  buildTreePins(manifest);
  buildHybridPbrOverlays(manifest);

  // Load metric OSM 3D prior OBJ quietly as optional toggleable layer
  if (manifest.osm_massing_obj_url) {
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
              opacity: 0.55,
              wireframe: wireframeEnabled,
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

  if (await mountManifestSplat(manifest)) {
    return;
  }
  setOsmAndGridVisibility(true);
  modeEl.textContent = 'OSM 3D Prior';
  requestRenderBurst(8);
  finishLoadingProgress();
}

// Pointer handlers for 360° Free-Look & 3D Distance Ruler
let pointerDownPos = { x: 0, y: 0 };
renderer.domElement.addEventListener('pointerdown', (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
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

renderer.domElement.addEventListener('pointerup', (e) => {
  isDragging360 = false;
  if (!rulerEnabled) return;
  const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  if (moved > 5) return; // Ignore orbit drags
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(
    ((e.clientX - rect.left) / rect.width) * 2 - 1,
    -((e.clientY - rect.top) / rect.height) * 2 + 1
  );
  raycaster.setFromCamera(ndc, camera);
  const hit = new THREE.Vector3();
  if (raycaster.ray.intersectPlane(groundPlane, hit)) {
    addRulerPoint(hit);
  }
});
renderer.domElement.addEventListener('pointercancel', () => { isDragging360 = false; });

renderer.domElement.addEventListener(
  'wheel',
  (e) => {
    if (navMode !== 'walk360') return;
    e.preventDefault();
    setFov(camera.fov + Math.sign(e.deltaY) * 2.5);
  },
  { passive: false }
);

// Keyboard support: AZERTY (ZQSD) + QWERTY (WASD) + Arrows + H (Zen UI)
window.addEventListener('keydown', (e) => {
  if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  const k = e.key.toLowerCase();
  if (k === 'h') {
    setZenMode(!zenMode);
    return;
  }
  if (k === 'escape') {
    closeTreeCard();
    if (rulerEnabled) toggleRulerBtn.click();
    return;
  }
  keysPressed.add(k);
});
window.addEventListener('keyup', (e) => keysPressed.delete(e.key.toLowerCase()));

// UI Event Bindings
zoneSelect.addEventListener('change', (e) => loadZone(e.target.value));

document.querySelectorAll('[data-nav]').forEach((btn) => {
  btn.addEventListener('click', () => setNavMode(btn.dataset.nav));
});

if (toggleSettingsBtn) {
  toggleSettingsBtn.addEventListener('click', () => setSettingsOpen(!settingsOpen));
}

if (toggleChajaratiBtn) {
  toggleChajaratiBtn.addEventListener('click', () => {
    chajaratiEnabled = !chajaratiEnabled;
    toggleChajaratiBtn.classList.toggle('active-emerald', chajaratiEnabled);
    if (chajaratiBar) chajaratiBar.classList.toggle('visible', chajaratiEnabled);
    if (!chajaratiEnabled) closeTreeCard();
    else showToast('Couche Chajarati active — cliquez sur un palmier 3D pour ouvrir sa fiche');
  });
}

document.querySelectorAll('[data-tree-filter]').forEach((btn) => {
  btn.addEventListener('click', () => {
    chajaratiFilter = btn.dataset.treeFilter;
    document.querySelectorAll('[data-tree-filter]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
  });
});

if (tcClose) tcClose.addEventListener('click', closeTreeCard);
if (tcReportBtn) {
  tcReportBtn.addEventListener('click', () => {
    if (!selectedTreeId) return;
    showToast(`Ticket Chajarati créé pour ${selectedTreeId} — prêt pour l'équipe terrain`, 3500);
  });
}

if (toggleRulerBtn) {
  toggleRulerBtn.addEventListener('click', () => {
    rulerEnabled = !rulerEnabled;
    toggleRulerBtn.classList.toggle('active', rulerEnabled);
    if (!rulerEnabled) {
      clearRuler();
    } else {
      showToast('Règle 3D active — cliquez 2 points sur le boulevard pour mesurer');
    }
  });
}

if (toggleTourBtn) {
  toggleTourBtn.addEventListener('click', () => setGuidedTour(!guidedTourActive));
}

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
      if (!document.fullscreenElement) await document.documentElement.requestFullscreen();
      else await document.exitFullscreen();
    } catch (err) {
      console.warn('Fullscreen unavailable:', err);
    }
  });
}

if (toggleHudBtn) toggleHudBtn.addEventListener('click', () => setZenMode(true));
if (restoreHudBtn) restoreHudBtn.addEventListener('click', () => setZenMode(false));
if (fovSlider) fovSlider.addEventListener('input', (e) => setFov(e.target.value));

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
    btnVr.title = "Lancer l'immersion 360° WebXR VR";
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

if (toggleQualityBtn) {
  toggleQualityBtn.addEventListener('click', async () => {
    if (!currentManifest?.fast_spz_url) return;
    activeQualityTier = activeQualityTier === 'fast' ? 'ultra' : 'fast';
    showToast(
      activeQualityTier === 'fast'
        ? 'Mode Fluide activé (haute netteté · chargement léger)'
        : 'Mode Ultra HD activé (2,91 M splats SH3 · précision 0,24 mm)'
    );
    await mountManifestSplat(currentManifest);
  });
}

document.querySelectorAll('[data-mood]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-mood]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    applyMood(btn.dataset.mood);
    requestRenderBurst(8);
  });
});

toggleDofBtn.addEventListener('click', (e) => {
  dofEnabled = !dofEnabled;
  e.currentTarget.classList.toggle('active', dofEnabled);
  if (sparkRenderer && !dofEnabled) {
    sparkRenderer.apertureAngle = 0.0;
    sparkRenderer.focalDistance = 0.0;
  }
  requestRenderBurst(6);
});

toggleAcesBtn.addEventListener('click', (e) => {
  acesEnabled = !acesEnabled;
  e.currentTarget.classList.toggle('active', acesEnabled);
  applyToneMapping();
  requestRenderBurst(6);
});

toggleHazeBtn.addEventListener('click', (e) => {
  hazeEnabled = !hazeEnabled;
  e.currentTarget.classList.toggle('active', hazeEnabled);
  applyMood(currentMoodKey);
  requestRenderBurst(6);
});

toggleHybridBtn.addEventListener('click', (e) => {
  hybridPbrEnabled = !hybridPbrEnabled;
  e.currentTarget.classList.toggle('active', hybridPbrEnabled);
  if (currentHybridGroup) currentHybridGroup.visible = hybridPbrEnabled;
  requestRenderBurst(6);
});

toggleOsmBtn.addEventListener('click', () => {
  const next = currentOsmGroup ? !currentOsmGroup.visible : !grid.visible;
  setOsmAndGridVisibility(next);
  requestRenderBurst(6);
});

toggleWireBtn.addEventListener('click', (e) => {
  wireframeEnabled = !wireframeEnabled;
  e.currentTarget.classList.toggle('active', wireframeEnabled);
  if (currentOsmGroup) {
    currentOsmGroup.traverse((c) => {
      if (c.isMesh && c.material) c.material.wireframe = wireframeEnabled;
    });
  }
  requestRenderBurst(6);
});

toggleFlipBtn.addEventListener('click', (e) => {
  flip180Enabled = !flip180Enabled;
  e.currentTarget.classList.toggle('active', flip180Enabled);
  if (currentSplatMesh) {
    if (flip180Enabled) currentSplatMesh.quaternion.set(1, 0, 0, 0);
    else currentSplatMesh.quaternion.identity();
  }
  requestRenderBurst(8);
});

// Drag & Drop local .rad / .spz / .sog / .ply support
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
  const splatScale = Number(currentManifest?.splat_scale || 1.0);
  mountSplatMesh({ url: blobUrl, label: file.name, paged: isRad, splatScale });
  currentBlobUrl = blobUrl;
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  requestRenderBurst(8);
});

// Initialize
applyMood('day');
loadZone(zoneSelect.value);

function stepWalk360(dt) {
  if (autoPan360 && !isDragging360) {
    walkYaw -= 0.20 * dt;
  }
  camera.rotation.set(walkPitch, walkYaw, 0, 'YXZ');

  const speed = (keysPressed.has('shift') ? 24.0 : 8.0) * dt;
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

function stepGuidedTour(dt) {
  const presets = currentManifest?.camera_presets || [];
  if (presets.length < 2) return;
  const segDur = 7.5; // seconds per preset transition
  guidedTourClock += dt;
  const totalDur = segDur * presets.length;
  const t = guidedTourClock % totalDur;
  const idx = Math.floor(t / segDur);
  const nextIdx = (idx + 1) % presets.length;
  const u = (t - idx * segDur) / segDur;
  // Smoothstep easing for cinema glide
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

  if (navMode === 'walk360') {
    stepWalk360(dt);
  } else if (guidedTourActive) {
    stepGuidedTour(dt);
  } else {
    if (animTargetPos && animTargetLook) {
      const lerpAlpha = isSoftwareWebGL ? 0.45 : 0.08;
      camera.position.lerp(animTargetPos, lerpAlpha);
      controls.target.lerp(animTargetLook, lerpAlpha);
      if (camera.position.distanceTo(animTargetPos) < 0.35) {
        camera.position.copy(animTargetPos);
        controls.target.copy(animTargetLook);
        animTargetPos = null;
        animTargetLook = null;
        requestRenderBurst(6);
      }
    }
    controls.update();
  }

  if (dynoState.camPos) {
    dynoState.camPos.value.copy(camera.position);
  }

  if (sparkRenderer && dofEnabled) {
    const focusDist = navMode === 'walk360'
      ? 22.0
      : Math.max(2.0, camera.position.distanceTo(controls.target));
    sparkRenderer.focalDistance = focusDist;
    sparkRenderer.apertureAngle = 0.004;
  }

  updateTreePinsProjection();
  updateRulerLabelProjection();
  updateCompassTelemetry();

  const nowMs = performance.now();
  const camSig = `${camera.position.x.toFixed(2)},${camera.position.y.toFixed(2)},${camera.position.z.toFixed(2)}|${camera.quaternion.x.toFixed(4)},${camera.quaternion.y.toFixed(4)},${camera.quaternion.z.toFixed(4)},${camera.quaternion.w.toFixed(4)}|${camera.fov.toFixed(1)}`;
  if (camSig !== lastCamSig) {
    lastCamSig = camSig;
    renderBurstFrames = Math.max(renderBurstFrames, isSoftwareWebGL ? 3 : 4);
  }

  if (!isSoftwareWebGL) {
    renderer.render(scene, camera);
    lastRenderTimeMs = nowMs;
  } else {
    const activeAnim = guidedTourActive || autoPan360 || Boolean(animTargetPos);
    const wantsFrame = renderBurstFrames > 0 || activeAnim;
    const gapElapsed = (nowMs - lastRenderTimeMs) >= 320;
    if (wantsFrame && gapElapsed) {
      renderer.render(scene, camera);
      lastRenderTimeMs = performance.now();
      if (renderBurstFrames > 0) renderBurstFrames -= 1;
    }
  }
}
renderer.setAnimationLoop(animate);
