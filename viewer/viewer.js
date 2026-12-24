/**
 * Casa3D Production Web Viewer — Three.js + World Labs Spark 2.0 (SPZ/PLY LoD Streaming) + OSM 3D Prior.
 * Coordinates: ENU meters converted to Three.js Y-up (X = East, Y = Up, Z = -North).
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';

let SplatMesh = null;
try {
  const spark = await import('@sparkjsdev/spark');
  SplatMesh = spark.SplatMesh;
} catch (err) {
  console.warn('Spark 2.0 module unavailable (offline mode?): OSM 3D massing still active.', err);
}

const host = document.getElementById('canvas-host');
const zoneSelect = document.getElementById('zone-select');
const presetContainer = document.getElementById('preset-buttons');
const statusEl = document.getElementById('status-text');
const modeEl = document.getElementById('mode-text');
const dropzone = document.getElementById('dropzone');

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
host.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.2, 4000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.maxPolarAngle = Math.PI * 0.495;

// Lighting rig
const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.9);
const sunLight = new THREE.DirectionalLight(0xfff7ed, 1.8);
sunLight.position.set(180, 260, 120);
scene.add(hemiLight, sunLight);

// Ground grid & metric compass plane
const grid = new THREE.GridHelper(900, 90, 0x38bdf8, 0x1e293b);
grid.position.y = -0.05;
scene.add(grid);

let currentOsmGroup = null;
let currentSplatMesh = null;
let wireframeEnabled = false;
let animTargetPos = null;
let animTargetLook = null;

function enuToThree([east, north, up]) {
  return new THREE.Vector3(east, up, -north);
}

function applyMood(mood) {
  const moods = {
    day: { bg: 0x0e1a2b, fog: 0x0e1a2b, sun: 0xfffbeb, sunInt: 1.9, hemi: 0xbae6fd, sunPos: [180, 280, 120] },
    golden: { bg: 0x1c1317, fog: 0x2a1816, sun: 0xffa94d, sunInt: 2.3, hemi: 0xfde68a, sunPos: [-260, 65, 110] },
    night: { bg: 0x050811, fog: 0x050811, sun: 0x60a5fa, sunInt: 0.75, hemi: 0x1e293b, sunPos: [80, 190, -140] },
  };
  const m = moods[mood] || moods.day;
  scene.background = new THREE.Color(m.bg);
  scene.fog = new THREE.FogExp2(m.fog, 0.00085);
  sunLight.color.setHex(m.sun);
  sunLight.intensity = m.sunInt;
  sunLight.position.set(...m.sunPos);
  hemiLight.color.setHex(m.hemi);
}

function flyToPreset(preset) {
  animTargetPos = enuToThree(preset.position_enu);
  animTargetLook = enuToThree(preset.target_enu);
  camera.fov = preset.fov || 50;
  camera.updateProjectionMatrix();
}

async function tryLoadSplat(url, label) {
  if (!SplatMesh) return false;
  try {
    const head = await fetch(url, { method: 'HEAD' });
    if (!head.ok) return false;
    if (currentSplatMesh) {
      scene.remove(currentSplatMesh);
      currentSplatMesh = null;
    }
    currentSplatMesh = new SplatMesh({ url });
    scene.add(currentSplatMesh);
    modeEl.textContent = `Spark 2.0 3DGS (${label})`;
    statusEl.textContent = `Splat charge: ${label}`;
    return true;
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
  if (currentSplatMesh) {
    scene.remove(currentSplatMesh);
    currentSplatMesh = null;
  }

  let manifest;
  try {
    const resp = await fetch(`./assets/${zoneId}/scene_manifest.json`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    manifest = await resp.json();
  } catch (err) {
    statusEl.textContent = `Executez 'make plan ZONE=${zoneId}' d'abord`;
    return;
  }

  // Build camera preset buttons
  presetContainer.innerHTML = '';
  (manifest.camera_presets || []).forEach((preset, idx) => {
    const btn = document.createElement('button');
    btn.textContent = preset.name;
    btn.addEventListener('click', () => flyToPreset(preset));
    presetContainer.appendChild(btn);
    if (idx === 0) flyToPreset(preset);
  });

  // Load metric OSM 3D building prior OBJ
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
            opacity: 0.72,
            wireframe: wireframeEnabled,
          });
        }
      });
      currentOsmGroup = obj;
      scene.add(currentOsmGroup);
      statusEl.textContent = `${manifest.name} pret`;
    },
    undefined,
    () => {
      statusEl.textContent = 'Maillage OSM introuvable (executez make osm)';
    }
  );

  // Attempt to load trained SPZ or PLY Gaussian Splatting file automatically
  const loadedSpz = await tryLoadSplat(manifest.splat_url, 'SPZ');
  if (!loadedSpz) {
    const loadedPly = await tryLoadSplat(manifest.fallback_ply_url, 'PLY');
    if (!loadedPly) {
      modeEl.textContent = 'OSM 3D Prior (en attente du .spz GPU)';
    }
  }
}

// UI event bindings
zoneSelect.addEventListener('change', (e) => loadZone(e.target.value));
document.querySelectorAll('[data-mood]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-mood]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    applyMood(btn.dataset.mood);
  });
});

document.getElementById('toggle-osm').addEventListener('click', (e) => {
  if (!currentOsmGroup) return;
  currentOsmGroup.visible = !currentOsmGroup.visible;
  e.currentTarget.classList.toggle('active', currentOsmGroup.visible);
});

document.getElementById('toggle-wire').addEventListener('click', (e) => {
  wireframeEnabled = !wireframeEnabled;
  e.currentTarget.classList.toggle('active', wireframeEnabled);
  if (currentOsmGroup) {
    currentOsmGroup.traverse((c) => {
      if (c.isMesh && c.material) c.material.wireframe = wireframeEnabled;
    });
  }
});

// Drag & Drop local .spz / .ply support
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
dropzone.addEventListener('drop', async (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  const blobUrl = URL.createObjectURL(file);
  if (!SplatMesh) {
    statusEl.textContent = 'Spark 2.0 indisponible hors-ligne';
    return;
  }
  if (currentSplatMesh) scene.remove(currentSplatMesh);
  currentSplatMesh = new SplatMesh({ url: blobUrl });
  scene.add(currentSplatMesh);
  modeEl.textContent = `Spark 2.0 3DGS (${file.name})`;
  statusEl.textContent = `Splat local charge: ${file.name}`;
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

applyMood('day');
loadZone(zoneSelect.value);

function animate() {
  requestAnimationFrame(animate);
  if (animTargetPos && animTargetLook) {
    camera.position.lerp(animTargetPos, 0.065);
    controls.target.lerp(animTargetLook, 0.065);
    if (camera.position.distanceTo(animTargetPos) < 0.35) {
      animTargetPos = null;
      animTargetLook = null;
    }
  }
  controls.update();
  renderer.render(scene, camera);
}
animate();
