/**
 * Casa3D × Chajarati — Jumeau Numérique Hybride LOD3 PBR (Cinema Architectural Edition)
 * Tronçon : Carrefour Twin Center (Zerktouni × Massira) → ONOMO Hotel / Bd Al Massira Al Khadra
 *
 * Canonical Three.js RUB Y-up metric coordinates (1 unit = 1 meter):
 *   X = East / West across the 37m boulevard
 *   Y = Elevation above boulevard asphalt (m)
 *   Z = Boulevard Al Massira Al Khadra axis (-186m Twin Center ... +180m ONOMO / Zen Hotel)
 */
import * as THREE from 'three';

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeCanvasTex(width, height, drawFn, { repeat = [1, 1], srgb = true, aniso = 8, clamp = false } = {}) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  drawFn(ctx, width, height);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = clamp ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
  tex.wrapT = clamp ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
  tex.repeat.set(repeat[0], repeat[1]);
  tex.anisotropy = aniso;
  tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

// ============================================================
// High-Resolution Procedural PBR Textures
// ============================================================
function createAsphaltTexture() {
  return makeCanvasTex(
    1024,
    1024,
    (ctx, w, h) => {
      const rand = mulberry32(101);
      ctx.fillStyle = '#333842';
      ctx.fillRect(0, 0, w, h);

      for (let i = 0; i < 48000; i++) {
        const x = rand() * w;
        const y = rand() * h;
        const lum = 40 + Math.floor(rand() * 34);
        ctx.fillStyle = `rgb(${lum},${lum + 2},${lum + 6})`;
        ctx.fillRect(x, y, 1.8, 1.8);
      }

      // Subtle tire wear tracks across all 6 lanes
      ctx.fillStyle = 'rgba(14, 18, 24, 0.22)';
      [0.14, 0.28, 0.42, 0.58, 0.72, 0.86].forEach((u) => {
        ctx.fillRect(u * w - 28, 0, 56, h);
      });

      // Crisp dashed white lane dividers
      ctx.fillStyle = 'rgba(241, 245, 249, 0.90)';
      for (const lx of [w * 0.17, w * 0.33, w * 0.67, w * 0.83]) {
        for (let y = 16; y < h; y += 128) {
          ctx.fillRect(lx - 4, y, 8, 66);
        }
      }
      // Solid white edge lines
      ctx.fillStyle = 'rgba(241, 245, 249, 0.78)';
      ctx.fillRect(10, 0, 8, h);
      ctx.fillRect(w - 18, 0, 8, h);
    },
    { repeat: [1, 14], srgb: true }
  );
}

function createSidewalkTexture() {
  return makeCanvasTex(
    512,
    512,
    (ctx, w, h) => {
      const rand = mulberry32(202);
      ctx.fillStyle = '#cfc9be';
      ctx.fillRect(0, 0, w, h);
      const cols = 8;
      const rows = 8;
      const cw = w / cols;
      const ch = h / rows;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const shift = (r % 2) * (cw * 0.5);
          const x = (c * cw + shift) % w;
          const y = r * ch;
          const v = 198 + Math.floor((rand() - 0.5) * 20);
          ctx.fillStyle = `rgb(${v + 5},${v + 1},${v - 7})`;
          ctx.fillRect(x + 1.5, y + 1.5, cw - 3, ch - 3);
        }
      }
      ctx.strokeStyle = 'rgba(105, 98, 88, 0.40)';
      ctx.lineWidth = 2;
      for (let r = 0; r <= rows; r++) {
        ctx.beginPath(); ctx.moveTo(0, r * ch); ctx.lineTo(w, r * ch); ctx.stroke();
      }
      for (let i = 0; i < 7000; i++) {
        const l = 150 + Math.floor(rand() * 82);
        ctx.fillStyle = `rgba(${l},${l - 4},${l - 10},0.34)`;
        ctx.fillRect(rand() * w, rand() * h, 2, 2);
      }
    },
    { repeat: [2.4, 96], srgb: true }
  );
}

// High-resolution Botanical Serrated Palm Frond Alpha-Cutout Texture (SpeedTree-style leaflets!)
function createPalmFrondTexture(style = 'healthy') {
  return makeCanvasTex(
    512,
    512,
    (ctx, w, h) => {
      ctx.clearRect(0, 0, w, h);
      const cx = w * 0.5;
      const isDry = style === 'dry';
      const isStressed = style === 'stressed';
      const isFan = style === 'fan';

      if (isFan) {
        // Washingtonia robusta serrated radiating fan palm blade
        const hubY = h * 0.66;
        // Petiole stalk from bottom to fan hub
        ctx.strokeStyle = '#5c7a36';
        ctx.lineWidth = 14;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(cx, h * 0.98);
        ctx.lineTo(cx, hubY);
        ctx.stroke();

        // 28 sharp radiating palm fingers
        const fingers = 28;
        for (let i = 0; i < fingers; i++) {
          const u = i / (fingers - 1);
          const ang = -Math.PI * 0.92 + u * Math.PI * 0.84; // -165° to -15°
          const distFromTop = Math.abs(u - 0.5) * 2.0;
          const len = (1.0 - distFromTop * 0.34) * (h * 0.58);
          const tipX = cx + Math.cos(ang) * len;
          const tipY = hubY + Math.sin(ang) * len;
          const nx = -Math.sin(ang);
          const ny = Math.cos(ang);
          const baseW = 13;

          const grad = ctx.createLinearGradient(cx, hubY, tipX, tipY);
          if (isDry) {
            grad.addColorStop(0, '#8d6e3f');
            grad.addColorStop(0.7, '#a8844c');
            grad.addColorStop(1, '#c4a168');
          } else if (isStressed) {
            grad.addColorStop(0, '#4d6b28');
            grad.addColorStop(0.65, '#6b8532');
            grad.addColorStop(1, '#9ba045');
          } else {
            grad.addColorStop(0, '#2a5c24');
            grad.addColorStop(0.55, '#3d7d34');
            grad.addColorStop(1, '#5fa349');
          }
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.moveTo(cx + nx * baseW, hubY + ny * baseW);
          ctx.lineTo(tipX, tipY);
          ctx.lineTo(cx - nx * baseW, hubY - ny * baseW);
          ctx.closePath();
          ctx.fill();

          // Sunlit central rib highlight
          ctx.strokeStyle = isDry ? 'rgba(215,190,140,0.45)' : 'rgba(165,220,120,0.42)';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(cx, hubY);
          ctx.lineTo(tipX * 0.92 + cx * 0.08, tipY * 0.92 + hubY * 0.08);
          ctx.stroke();
        }
      } else {
        // Phoenix canariensis feathery pinnate palm frond (44 individual leaflets!)
        ctx.strokeStyle = isDry ? '#8c6d3e' : '#52782e';
        ctx.lineWidth = 10;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(cx, h * 0.99);
        ctx.lineTo(cx, h * 0.04);
        ctx.stroke();

        const pairs = 26;
        for (let i = 0; i < pairs; i++) {
          const t = i / (pairs - 1); // 0 bottom -> 1 tip
          const y = h * (0.90 - t * 0.84);
          const env = Math.sin(Math.pow(t, 0.72) * Math.PI);
          const leafLen = 28 + env * 208;
          const leafW = 7 + env * 6;
          for (const side of [-1, 1]) {
            const tipX = cx + side * leafLen;
            const tipY = y - 28 - env * 22;
            const grad = ctx.createLinearGradient(cx, y, tipX, tipY);
            if (isDry) {
              grad.addColorStop(0, '#856537');
              grad.addColorStop(1, '#baa068');
            } else if (isStressed) {
              grad.addColorStop(0, '#466424');
              grad.addColorStop(1, '#8c963c');
            } else {
              grad.addColorStop(0, '#22521e');
              grad.addColorStop(0.55, '#37762e');
              grad.addColorStop(1, '#5da346');
            }
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.moveTo(cx, y - leafW * 0.55);
            ctx.quadraticCurveTo(cx + side * leafLen * 0.55, y - 22 - leafW * 0.7, tipX, tipY);
            ctx.quadraticCurveTo(cx + side * leafLen * 0.52, y - 10 + leafW * 0.55, cx, y + leafW * 0.55);
            ctx.closePath();
            ctx.fill();
          }
        }
      }
    },
    { repeat: [1, 1], srgb: true, clamp: true }
  );
}

function createTwinGlassTexture(emissiveOnly = false) {
  return makeCanvasTex(
    1024,
    1024,
    (ctx, w, h) => {
      const rand = mulberry32(303);
      ctx.fillStyle = emissiveOnly ? '#000000' : '#1b2d39';
      ctx.fillRect(0, 0, w, h);

      const floors = 14;
      const cols = 6;
      const fh = h / floors;
      const cw = w / cols;

      for (let f = 0; f < floors; f++) {
        const fy = f * fh;
        const isSpandrel = f % 4 === 0;
        for (let c = 0; c < cols; c++) {
          const cx = c * cw;
          const lit = rand() < 0.38;
          if (emissiveOnly) {
            if (lit && !isSpandrel) {
              ctx.fillStyle = rand() < 0.68 ? '#ffdf9e' : '#cbe6ff';
              ctx.fillRect(cx + 8, fy + 10, cw - 16, fh - 20);
            }
          } else if (isSpandrel) {
            ctx.fillStyle = '#d6d2c8';
            ctx.fillRect(cx + 2, fy + 2, cw - 4, fh - 4);
            ctx.fillStyle = 'rgba(30,40,50,0.14)';
            ctx.fillRect(cx + 2, fy + fh - 10, cw - 4, 8);
          } else {
            const tint = Math.floor(rand() * 18);
            const grad = ctx.createLinearGradient(cx, fy, cx + cw * 0.4, fy + fh);
            grad.addColorStop(0, `rgb(${76 + tint}, ${124 + tint}, ${144 + tint})`);
            grad.addColorStop(0.55, `rgb(${38 + tint}, ${74 + tint}, ${94 + tint})`);
            grad.addColorStop(1, `rgb(${24 + tint}, ${48 + tint}, ${64 + tint})`);
            ctx.fillStyle = grad;
            ctx.fillRect(cx + 6, fy + 7, cw - 12, fh - 14);

            // Subtle interior blinds / floor depth line
            ctx.fillStyle = 'rgba(255, 255, 255, 0.08)';
            ctx.fillRect(cx + 10, fy + 11, cw - 20, fh * 0.25);

            // Crisp silver-white Bofill aluminum mullions
            ctx.strokeStyle = '#d9d6ce';
            ctx.lineWidth = 6;
            ctx.strokeRect(cx + 3, fy + 3.5, cw - 6, fh - 7);
          }
        }
      }
    },
    { repeat: [1, 2], srgb: true }
  );
}

function createCasablancaBuildingTexture(seed, style, emissiveOnly = false) {
  return makeCanvasTex(
    1024,
    1024,
    (ctx, w, h) => {
      const rand = mulberry32(seed);
      const wallPalette = ['#f2eee6', '#e9e3d7', '#e3ddd1', '#f4f2ec', '#263a4b', '#eae5da'];
      const isGlassOffice = style % 6 === 4;
      ctx.fillStyle = emissiveOnly ? '#000000' : wallPalette[style % wallPalette.length];
      ctx.fillRect(0, 0, w, h);

      // Subtle architectural plaster grain
      if (!emissiveOnly && !isGlassOffice) {
        for (let i = 0; i < 6000; i++) {
          ctx.fillStyle = rand() > 0.5 ? 'rgba(255,255,255,0.08)' : 'rgba(90,82,70,0.06)';
          ctx.fillRect(rand() * w, rand() * h, 4, 4);
        }
      }

      const floors = 7;
      const cols = 6;
      const fh = h / floors;
      const cw = w / cols;

      for (let f = 0; f < floors; f++) {
        const fy = f * fh;
        const isGround = f === floors - 1;

        if (!emissiveOnly && !isGround) {
          ctx.fillStyle = isGlassOffice ? '#c2cedb' : '#d2cbc0';
          ctx.fillRect(0, fy, w, 10);
          ctx.fillStyle = 'rgba(25, 30, 38, 0.20)';
          ctx.fillRect(0, fy + 10, w, 8);
        }

        for (let c = 0; c < cols; c++) {
          const cx = c * cw;
          const lit = isGround ? rand() < 0.80 : rand() < 0.34;
          if (emissiveOnly) {
            if (lit) {
              ctx.fillStyle = isGround ? '#ffe4ad' : (rand() < 0.72 ? '#ffd994' : '#d4ecff');
              ctx.fillRect(cx + (isGround ? 8 : 16), fy + (isGround ? 20 : 24), cw - (isGround ? 16 : 32), fh - (isGround ? 28 : 52));
            }
          } else if (isGround) {
            const shopGrad = ctx.createLinearGradient(cx, fy, cx, fy + fh);
            shopGrad.addColorStop(0, '#1c2632');
            shopGrad.addColorStop(0.45, '#334657');
            shopGrad.addColorStop(1, '#18202a');
            ctx.fillStyle = shopGrad;
            ctx.fillRect(cx + 8, fy + 22, cw - 16, fh - 26);

            // Retail signboard fascia band (Casablanca boutiques, cafés, banks)
            const brandColors = ['#0f2942', '#8c2d19', '#14532d', '#1e293b', '#92400e', '#312e81'];
            ctx.fillStyle = brandColors[(seed + c) % brandColors.length];
            ctx.fillRect(cx + 6, fy + 4, cw - 12, 20);
            ctx.fillStyle = 'rgba(255,255,255,0.75)';
            ctx.fillRect(cx + 22, fy + 11, cw * 0.45, 5);

            // Diagonal glass reflection
            ctx.fillStyle = 'rgba(220, 240, 255, 0.16)';
            ctx.fillRect(cx + 18, fy + 30, 26, fh - 44);
          } else {
            const padX = isGlassOffice ? 6 : 16;
            const winY = fy + 24;
            const winH = fh - 46;
            const winW = cw - padX * 2;
            const g = ctx.createLinearGradient(cx, winY, cx, winY + winH);
            g.addColorStop(0, isGlassOffice ? '#6295b8' : '#4a6e88');
            g.addColorStop(0.55, isGlassOffice ? '#325975' : '#243a4a');
            g.addColorStop(1, '#1a2834');
            ctx.fillStyle = g;
            ctx.fillRect(cx + padX, winY, winW, winH);

            ctx.strokeStyle = isGlassOffice ? '#d2dce6' : '#faf8f4';
            ctx.lineWidth = 4;
            ctx.strokeRect(cx + padX, winY, winW, winH);
            ctx.beginPath(); ctx.moveTo(cx + cw * 0.5, winY); ctx.lineTo(cx + cw * 0.5, winY + winH); ctx.stroke();

            if (!isGlassOffice && c % 2 === 0) {
              ctx.fillStyle = 'rgba(24, 34, 46, 0.62)';
              ctx.fillRect(cx + padX - 4, winY + winH * 0.60, winW + 8, winH * 0.40);
              ctx.strokeStyle = '#cbd5e1';
              ctx.lineWidth = 3;
              ctx.beginPath(); ctx.moveTo(cx + padX - 4, winY + winH * 0.60); ctx.lineTo(cx + padX + winW + 4, winY + winH * 0.60); ctx.stroke();
            }
          }
        }
      }
    },
    { repeat: [1, 1], srgb: true }
  );
}

function createSignTexture(lines, { bg = '#f1eee8', fg = '#1e293b', accent = null, fontSize = 72 } = {}) {
  return makeCanvasTex(
    1024,
    256,
    (ctx, w, h) => {
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);
      if (accent) {
        ctx.fillStyle = accent;
        ctx.fillRect(0, h - 16, w, 16);
      }
      ctx.fillStyle = fg;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      if (lines.length === 1) {
        ctx.font = `800 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
        ctx.fillText(lines[0], w / 2, h / 2);
      } else {
        ctx.font = `800 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
        ctx.fillText(lines[0], w / 2, h * 0.36);
        ctx.font = `700 ${Math.round(fontSize * 0.80)}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
        ctx.fillText(lines[1], w / 2, h * 0.72);
      }
    },
    { repeat: [1, 1], srgb: true, clamp: true }
  );
}

function createSoilTexture(dry = false) {
  return makeCanvasTex(
    512,
    512,
    (ctx, w, h) => {
      const rand = mulberry32(dry ? 707 : 808);
      ctx.fillStyle = dry ? '#9c7d58' : '#433121';
      ctx.fillRect(0, 0, w, h);
      for (let i = 0; i < 22000; i++) {
        const sz = 1.5 + rand() * 3.8;
        if (dry) {
          const r = 136 + Math.floor(rand() * 48);
          const g = 104 + Math.floor(rand() * 38);
          const b = 70 + Math.floor(rand() * 28);
          ctx.fillStyle = `rgb(${r},${g},${b})`;
        } else {
          const r = 50 + Math.floor(rand() * 36);
          const g = 35 + Math.floor(rand() * 26);
          const b = 22 + Math.floor(rand() * 18);
          ctx.fillStyle = `rgb(${r},${g},${b})`;
        }
        ctx.fillRect(rand() * w, rand() * h, sz, sz);
      }
      if (dry) {
        ctx.strokeStyle = 'rgba(60, 40, 24, 0.62)';
        ctx.lineWidth = 2.4;
        for (let i = 0; i < 28; i++) {
          let x = rand() * w;
          let y = rand() * h;
          ctx.beginPath(); ctx.moveTo(x, y);
          for (let s = 0; s < 5; s++) { x += (rand() - 0.5) * 65; y += (rand() - 0.5) * 65; ctx.lineTo(x, y); }
          ctx.stroke();
        }
      }
    },
    { repeat: [1, 1], srgb: true }
  );
}

function createPalmBarkTexture(pineapple = false) {
  return makeCanvasTex(
    256,
    512,
    (ctx, w, h) => {
      const rand = mulberry32(pineapple ? 909 : 919);
      ctx.fillStyle = pineapple ? '#654c36' : '#7b6c5c';
      ctx.fillRect(0, 0, w, h);
      if (pineapple) {
        const step = 28;
        for (let y = 0; y < h; y += step) {
          for (let x = 0; x < w; x += step) {
            const ox = (Math.floor(y / step) % 2) * (step / 2);
            ctx.fillStyle = rand() > 0.5 ? '#59422e' : '#7c6248';
            ctx.beginPath();
            ctx.moveTo(x + ox, y);
            ctx.lineTo(x + ox + step * 0.5, y + step * 0.5);
            ctx.lineTo(x + ox, y + step);
            ctx.lineTo(x + ox - step * 0.5, y + step * 0.5);
            ctx.closePath();
            ctx.fill();
            ctx.strokeStyle = 'rgba(34, 24, 15, 0.58)';
            ctx.lineWidth = 2;
            ctx.stroke();
          }
        }
      } else {
        for (let y = 0; y < h; y += 14) {
          ctx.fillStyle = y % 28 === 0 ? 'rgba(48, 38, 30, 0.48)' : 'rgba(170, 156, 140, 0.28)';
          ctx.fillRect(0, y, w, 4);
        }
        for (let i = 0; i < 4500; i++) {
          ctx.fillStyle = `rgba(56, 46, 38, ${0.15 + rand() * 0.26})`;
          ctx.fillRect(rand() * w, rand() * h, 2, 11);
        }
      }
    },
    { repeat: [2, 9], srgb: true }
  );
}

// ============================================================
// Detailed 3D Tree Pit ("Fosse d'arbre Chajarati") + Botanical Tree
// ============================================================
function buildTreePit(tree, sharedMats) {
  const pit = new THREE.Group();
  pit.name = `tree_pit_${tree.id}`;
  const size = Number(tree.pit_size_m || 1.85);
  const half = size * 0.5;
  const curbW = 0.17;
  const curbH = 0.09;

  // 4 beveled Moroccan granite coping curbs with crisp corner miter feel
  const curbNS = new THREE.BoxGeometry(size + curbW * 2, curbH, curbW);
  const curbEW = new THREE.BoxGeometry(curbW, curbH, size);
  for (const [geo, x, y, z] of [
    [curbNS, 0, curbH * 0.5, -half - curbW * 0.5],
    [curbNS, 0, curbH * 0.5, half + curbW * 0.5],
    [curbEW, -half - curbW * 0.5, curbH * 0.5, 0],
    [curbEW, half + curbW * 0.5, curbH * 0.5, 0],
  ]) {
    const m = new THREE.Mesh(geo, sharedMats.graniteCurb);
    m.position.set(x, y, z);
    m.castShadow = true;
    m.receiveShadow = true;
    pit.add(m);
  }

  // Soil / mulch bed (visually moist dark loam vs dry cracked ochre)
  const isDry = tree.status === 'arroser';
  const soilMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(size, size),
    isDry ? sharedMats.soilDry : sharedMats.soilMoist
  );
  soilMesh.rotation.x = -Math.PI / 2;
  soilMesh.position.y = 0.016;
  soilMesh.receiveShadow = true;
  pit.add(soilMesh);

  // Decorative cast-iron tree grate OR visible drip-irrigation ring pipe
  const hasGrate = (tree.pit_type || '').toLowerCase().includes('grille');
  if (hasGrate) {
    const grate = new THREE.Group();
    grate.position.y = 0.048;

    // Outer square cast-iron frame bars
    const frameNS = new THREE.BoxGeometry(size - 0.06, 0.022, 0.07);
    const frameEW = new THREE.BoxGeometry(0.07, 0.022, size - 0.06);
    for (const [g, x, z] of [
      [frameNS, 0, half - 0.05],
      [frameNS, 0, -(half - 0.05)],
      [frameEW, half - 0.05, 0],
      [frameEW, -(half - 0.05), 0],
    ]) {
      const m = new THREE.Mesh(g, sharedMats.castIron);
      m.position.set(x, 0.008, z);
      m.castShadow = true;
      grate.add(m);
    }

    // Concentric cast-iron inner & outer rings
    for (const rad of [0.36, 0.58, 0.78]) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(rad, 0.020, 8, 28), sharedMats.castIron);
      ring.rotation.x = Math.PI / 2;
      ring.position.y = 0.012;
      ring.castShadow = true;
      grate.add(ring);
    }

    // 16 radial cast-iron drainage slats
    for (let i = 0; i < 16; i++) {
      const ang = (i / 16) * Math.PI * 2;
      const spoke = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.018, half * 0.62), sharedMats.castIron);
      spoke.position.set(Math.sin(ang) * (half * 0.62), 0.008, Math.cos(ang) * (half * 0.62));
      spoke.rotation.y = ang;
      spoke.castShadow = true;
      grate.add(spoke);
    }
    pit.add(grate);
  } else {
    // Visible black drip-irrigation ring pipe + blue emitters on soil bed
    const dripPipe = new THREE.Mesh(new THREE.TorusGeometry(0.58, 0.020, 8, 28), sharedMats.dripPipe);
    dripPipe.rotation.x = Math.PI / 2;
    dripPipe.position.y = 0.036;
    pit.add(dripPipe);
    for (let i = 0; i < 6; i++) {
      const ang = (i / 6) * Math.PI * 2;
      const em = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.045, 8), sharedMats.dripEmitter);
      em.position.set(Math.sin(ang) * 0.58, 0.048, Math.cos(ang) * 0.58);
      pit.add(em);
    }
  }

  // Subtle status indicator ring outside the granite pit curb
  const ringColors = { sain: 0x10b981, arroser: 0x38bdf8, elaguer: 0xf59e0b };
  const statusRing = new THREE.Mesh(
    new THREE.RingGeometry(half + 0.21, half + 0.30, 32),
    new THREE.MeshBasicMaterial({
      color: ringColors[tree.status] || 0x10b981,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.78,
    })
  );
  statusRing.rotation.x = -Math.PI / 2;
  statusRing.position.y = 0.028;
  statusRing.userData.isChajaratiRing = true;
  pit.add(statusRing);

  return pit;
}

function buildBotanicalTree(tree, sharedMats, sharedGeos, seed) {
  const rand = mulberry32(seed);
  const root = new THREE.Group();
  root.name = `chajarati_tree_${tree.id}`;
  const [tx, ty, tz] = tree.position_rub;
  const baseY = tree.source === 'detected_3d_photogrammetry' && Number.isFinite(ty) ? ty + 0.04 : 0.18;
  root.position.set(tx, baseY, tz);

  root.add(buildTreePit(tree, sharedMats));

  const height = Number(tree.height_m || 10.5);
  const trunkRadius = Math.max(0.16, Number(tree.trunk_cm || 42) / 200.0);
  const species = (tree.species || '').toLowerCase();
  const isPhoenix = species.includes('phoenix');
  const isFicus = species.includes('ficus');

  const swayGroup = new THREE.Group();

  if (isFicus) {
    const trunkH = height * 0.40;
    const trunk = new THREE.Mesh(
      new THREE.CylinderGeometry(trunkRadius * 0.72, trunkRadius * 1.38, trunkH, 12),
      sharedMats.ficusBark
    );
    trunk.position.y = trunkH * 0.5;
    trunk.castShadow = true;
    trunk.receiveShadow = true;
    root.add(trunk);

    for (let b = 0; b < 5; b++) {
      const ang = (b / 5) * Math.PI * 2 + rand() * 0.4;
      const limb = new THREE.Mesh(
        new THREE.CylinderGeometry(trunkRadius * 0.28, trunkRadius * 0.52, trunkH * 0.78, 8),
        sharedMats.ficusBark
      );
      limb.position.set(Math.sin(ang) * 0.62, trunkH + 0.52, Math.cos(ang) * 0.62);
      limb.rotation.z = -Math.sin(ang) * 0.56;
      limb.rotation.x = Math.cos(ang) * 0.56;
      limb.castShadow = true;
      root.add(limb);
    }

    swayGroup.position.y = trunkH + 1.1;
    const canopyMat = tree.status === 'arroser' ? sharedMats.ficusLeafDry : sharedMats.ficusLeaf;
    for (const [lx, ly, lz, lr] of [
      [0, 1.45, 0, 2.25],
      [1.45, 0.85, 0.85, 1.60],
      [-1.4, 0.90, 0.85, 1.62],
      [0.75, 0.95, -1.45, 1.54],
      [-1.05, 0.72, -1.15, 1.52],
      [0.25, 2.55, -0.15, 1.50],
      [-0.55, 1.75, 1.30, 1.35],
    ]) {
      const cluster = new THREE.Mesh(new THREE.IcosahedronGeometry(lr, 2), canopyMat);
      cluster.position.set(lx, ly, lz);
      cluster.scale.set(1.0 + rand() * 0.14, 0.76 + rand() * 0.14, 1.0 + rand() * 0.14);
      cluster.castShadow = true;
      cluster.receiveShadow = true;
      swayGroup.add(cluster);
    }
    root.add(swayGroup);
  } else {
    const trunkH = height * (isPhoenix ? 0.70 : 0.82);
    const leanX = (rand() - 0.5) * 0.52;
    const leanZ = (rand() - 0.5) * 0.52;
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(leanX * 0.35, trunkH * 0.35, leanZ * 0.35),
      new THREE.Vector3(leanX * 0.78, trunkH * 0.72, leanZ * 0.78),
      new THREE.Vector3(leanX, trunkH, leanZ),
    ]);
    const segs = 14;
    const pts = curve.getPoints(segs);
    for (let i = 0; i < segs; i++) {
      const t0 = i / segs;
      const t1 = (i + 1) / segs;
      const flare = i === 0 ? 1.45 : 1.0;
      const r0 = THREE.MathUtils.lerp(trunkRadius * (isPhoenix ? 1.42 : 1.24) * flare, trunkRadius * 0.68, t0);
      const r1 = THREE.MathUtils.lerp(trunkRadius * (isPhoenix ? 1.42 : 1.24), trunkRadius * 0.68, t1);
      const p0 = pts[i];
      const p1 = pts[i + 1];
      const seg = new THREE.Mesh(
        new THREE.CylinderGeometry(r1, r0, p0.distanceTo(p1) + 0.06, 10),
        isPhoenix ? sharedMats.phoenixBark : sharedMats.washBark
      );
      seg.position.copy(p0).add(p1).multiplyScalar(0.5);
      seg.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), p1.clone().sub(p0).normalize());
      seg.castShadow = true;
      seg.receiveShadow = true;
      root.add(seg);
    }

    // Lush crownshaft + alpha-cutout serrated palm fronds in 3 full whorls
    swayGroup.position.set(leanX, trunkH, leanZ);
    const crownCore = new THREE.Mesh(
      new THREE.SphereGeometry(trunkRadius * (isPhoenix ? 1.65 : 1.25), 10, 8),
      sharedMats.crownSkirt
    );
    crownCore.scale.set(1, 1.35, 1);
    swayGroup.add(crownCore);

    const frondGeo = isPhoenix ? sharedGeos.phoenixFrond : sharedGeos.washFrond;
    const frondMat = isPhoenix
      ? (tree.status === 'arroser' ? sharedMats.phoenixFrondStressed : sharedMats.phoenixFrond)
      : (tree.status === 'arroser' ? sharedMats.washFrondStressed : sharedMats.washFrond);

    const whorls = isPhoenix
      ? [
          { count: 14, pitch: 0.16, yOff: 0.12, scale: 1.05 },
          { count: 12, pitch: 0.56, yOff: 0.34, scale: 0.94 },
          { count: 9, pitch: 1.02, yOff: 0.54, scale: 0.78 },
        ]
      : [
          { count: 12, pitch: 0.12, yOff: 0.10, scale: 1.04 },
          { count: 11, pitch: 0.52, yOff: 0.28, scale: 0.94 },
          { count: 8, pitch: 0.96, yOff: 0.45, scale: 0.80 },
        ];

    for (const w of whorls) {
      for (let i = 0; i < w.count; i++) {
        const yaw = (i / w.count) * Math.PI * 2 + rand() * 0.26;
        const pivot = new THREE.Group();
        pivot.position.y = w.yOff;
        pivot.rotation.y = yaw;
        const frond = new THREE.Mesh(frondGeo, frondMat);
        frond.rotation.x = Math.PI * 0.5 - w.pitch + (rand() - 0.5) * 0.14;
        frond.scale.setScalar(w.scale * (0.90 + rand() * 0.20));
        frond.castShadow = true;
        pivot.add(frond);
        swayGroup.add(pivot);
      }
    }

    // Dry drooping lower palm skirt for trees marked "À élaguer"
    if (tree.status === 'elaguer') {
      const dryMat = isPhoenix ? sharedMats.phoenixFrondDry : sharedMats.washFrondDry;
      for (let i = 0; i < 9; i++) {
        const pivot = new THREE.Group();
        pivot.position.y = -0.14;
        pivot.rotation.y = (i / 9) * Math.PI * 2 + rand() * 0.2;
        const dry = new THREE.Mesh(frondGeo, dryMat);
        dry.rotation.x = Math.PI * 0.78 + (rand() - 0.5) * 0.1;
        dry.scale.setScalar(0.78);
        pivot.add(dry);
        swayGroup.add(pivot);
      }
    }
    root.add(swayGroup);
  }

  root.traverse((obj) => {
    if (obj.isMesh) obj.userData.treeId = tree.id;
  });

  return { root, swayGroup, phase: rand() * Math.PI * 2 };
}

// ============================================================
// Iconic Casablanca Architecture (3D Recessed Twin Center, ONOMO, Zen, Streetwall & City Skyline)
// ============================================================
function buildTwinCenterComplex(emissiveMats) {
  const group = new THREE.Group();
  group.name = 'landmark_twin_center';

  const glassTex = createTwinGlassTexture(false);
  const glassEm = createTwinGlassTexture(true);
  const glassMat = new THREE.MeshStandardMaterial({
    map: glassTex,
    emissiveMap: glassEm,
    emissive: new THREE.Color(0xffefcc),
    emissiveIntensity: 0.0,
    roughness: 0.14,
    metalness: 0.74,
  });
  emissiveMats.push(glassMat);

  const concreteMat = new THREE.MeshStandardMaterial({
    color: 0xf0ede5,
    roughness: 0.68,
    metalness: 0.05,
  });
  const concreteTrimMat = new THREE.MeshStandardMaterial({
    color: 0xe2ded4,
    roughness: 0.74,
    metalness: 0.06,
  });
  const darkGlassMat = new THREE.MeshStandardMaterial({
    color: 0x1d3b4c,
    roughness: 0.12,
    metalness: 0.80,
  });
  const beaconMat = new THREE.MeshBasicMaterial({ color: 0xff3b30 });

  // Twin Towers (Tour Ouest Kenzi Tower + Tour Est Bureaux — 115m tall with real 3D recessed glass & Bofill piers!)
  for (const spec of [
    { x: -21, z: -186 },
    { x: 22, z: -186 },
  ]) {
    const tGroup = new THREE.Group();
    tGroup.position.set(spec.x, 0, spec.z);

    // Recessed reflective glass curtain-wall core (24.4 x 106 x 24.4m)
    const core = new THREE.Mesh(new THREE.BoxGeometry(24.4, 106, 24.4), glassMat);
    core.position.y = 53;
    core.castShadow = true;
    core.receiveShadow = true;
    tGroup.add(core);

    // 4 real 3D extruded Bofill off-white stone corner piers (creating deep architectural shadow relief!)
    const pierGeo = new THREE.BoxGeometry(5.6, 107.5, 5.6);
    for (const sx of [-10.4, 10.4]) {
      for (const sz of [-10.4, 10.4]) {
        const pier = new THREE.Mesh(pierGeo, concreteMat);
        pier.position.set(sx, 53.75, sz);
        pier.castShadow = true;
        pier.receiveShadow = true;
        tGroup.add(pier);
      }
    }

    // Horizontal 3D precast stone spandrel ledges wrapping the tower every 4 floors
    const ledgeGeo = new THREE.BoxGeometry(26.8, 1.35, 26.8);
    for (let ly = 24; ly <= 104; ly += 16) {
      const ledge = new THREE.Mesh(ledgeGeo, concreteTrimMat);
      ledge.position.y = ly;
      ledge.castShadow = true;
      ledge.receiveShadow = true;
      tGroup.add(ledge);
    }

    // Iconic stepped Bofill crown & penthouse (106m -> 115.5m)
    const crown1 = new THREE.Mesh(new THREE.BoxGeometry(27.4, 3.2, 27.4), concreteMat);
    crown1.position.y = 107.6;
    crown1.castShadow = true;
    tGroup.add(crown1);

    const crownGlass = new THREE.Mesh(new THREE.BoxGeometry(19.6, 5.4, 19.6), darkGlassMat);
    crownGlass.position.y = 111.8;
    tGroup.add(crownGlass);

    const crownCap = new THREE.Mesh(new THREE.BoxGeometry(21.2, 1.4, 21.2), concreteMat);
    crownCap.position.y = 115.2;
    tGroup.add(crownCap);

    // Twin antenna mast + red aviation beacon
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.25, 6.5, 8), concreteTrimMat);
    mast.position.y = 119.0;
    tGroup.add(mast);
    const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.55, 10, 10), beaconMat);
    beacon.position.y = 122.4;
    tGroup.add(beacon);

    group.add(tGroup);
  }

  // Commercial Podium linking both towers (74 x 15.5 x 34m)
  const podium = new THREE.Mesh(new THREE.BoxGeometry(74, 15.5, 34), concreteMat);
  podium.position.set(0.5, 7.75, -184);
  podium.castShadow = true;
  podium.receiveShadow = true;
  group.add(podium);

  // Double-height glazed mall entrance atrium + cantilevered entrance canopy
  const mallGlass = new THREE.Mesh(new THREE.BoxGeometry(44, 11.2, 2.2), darkGlassMat);
  mallGlass.position.set(0.5, 5.6, -166.4);
  group.add(mallGlass);

  const canopy = new THREE.Mesh(new THREE.BoxGeometry(48, 0.65, 5.2), concreteTrimMat);
  canopy.position.set(0.5, 5.8, -164.2);
  canopy.castShadow = true;
  group.add(canopy);

  // Sculptural white corner monolith ("Casablanca Twin Center")
  const monolith = new THREE.Mesh(new THREE.BoxGeometry(15.5, 16.0, 12.5), concreteMat);
  monolith.position.set(27.5, 8.0, -161.5);
  monolith.castShadow = true;
  monolith.receiveShadow = true;
  group.add(monolith);

  const twinSignTex = createSignTexture(['Casablanca', 'Twin Center'], {
    bg: '#f0ede5', fg: '#0f172a', accent: '#0ea5e9', fontSize: 88,
  });
  const twinSign = new THREE.Mesh(
    new THREE.PlaneGeometry(14.4, 4.2),
    new THREE.MeshStandardMaterial({ map: twinSignTex, roughness: 0.45 })
  );
  twinSign.position.set(27.5, 11.8, -155.16);
  group.add(twinSign);

  const sideSignTex = createSignTexture(['GALERIE TWIN CENTER'], {
    bg: '#f0ede5', fg: '#b91c1c', fontSize: 66,
  });
  const sideSign = new THREE.Mesh(
    new THREE.PlaneGeometry(11.4, 2.8),
    new THREE.MeshStandardMaterial({ map: sideSignTex, roughness: 0.45 })
  );
  sideSign.rotation.y = Math.PI / 2;
  sideSign.position.set(35.34, 7.6, -161.5);
  group.add(sideSign);

  // Wide marble/granite Parvis Twin Center plaza
  const parvis = new THREE.Mesh(
    new THREE.BoxGeometry(82, 0.24, 18),
    new THREE.MeshStandardMaterial({ color: 0xd9d4c8, roughness: 0.72 })
  );
  parvis.position.set(0.5, 0.12, -160);
  parvis.receiveShadow = true;
  group.add(parvis);

  return group;
}

function buildOnomoAndZenHotels(emissiveMats) {
  const group = new THREE.Group();
  group.name = 'landmark_onomo_zen';

  // ---- ONOMO HOTEL CASABLANCA CITY CENTER ----
  const onomo = new THREE.Group();
  onomo.position.set(32, 0, 122);

  const darkGlassTex = createCasablancaBuildingTexture(444, 4, false);
  const darkGlassEm = createCasablancaBuildingTexture(444, 4, true);
  const onomoGlassMat = new THREE.MeshStandardMaterial({
    map: darkGlassTex,
    emissiveMap: darkGlassEm,
    emissive: new THREE.Color(0xffe0a3),
    emissiveIntensity: 0.0,
    roughness: 0.16,
    metalness: 0.72,
  });
  emissiveMats.push(onomoGlassMat);

  const body = new THREE.Mesh(new THREE.BoxGeometry(24, 23.5, 36), onomoGlassMat);
  body.position.y = 11.75;
  body.castShadow = true;
  body.receiveShadow = true;
  onomo.add(body);

  const atriumMat = new THREE.MeshStandardMaterial({
    color: 0x1a3d63, roughness: 0.12, metalness: 0.78,
    emissive: new THREE.Color(0x0c2748), emissiveIntensity: 0.18,
  });
  const atrium = new THREE.Mesh(new THREE.BoxGeometry(4.4, 24.6, 11.6), atriumMat);
  atrium.position.set(-12.2, 12.3, 4.5);
  atrium.castShadow = true;
  onomo.add(atrium);

  const onomoSignTex = createSignTexture(['ONOMO HOTEL'], {
    bg: '#132a46', fg: '#ffffff', accent: '#e07a2f', fontSize: 84,
  });
  const onomoSignMat = new THREE.MeshStandardMaterial({
    map: onomoSignTex, emissiveMap: onomoSignTex,
    emissive: new THREE.Color(0xffffff), emissiveIntensity: 0.35, roughness: 0.28,
  });
  emissiveMats.push(onomoSignMat);
  const onomoSign = new THREE.Mesh(new THREE.PlaneGeometry(8.8, 2.3), onomoSignMat);
  onomoSign.rotation.y = -Math.PI / 2;
  onomoSign.position.set(-14.48, 16.0, 4.5);
  onomo.add(onomoSign);

  // Signature 3D extruded metallic-copper vertical louver fins ("brise-soleil cuivrés")!
  const copperMat = new THREE.MeshStandardMaterial({
    color: 0xcd6b28, roughness: 0.28, metalness: 0.68,
  });
  const finGeo = new THREE.BoxGeometry(1.25, 17.6, 0.24);
  for (let z = -17.0; z <= 17.0; z += 1.4) {
    if (z > -1.6 && z < 10.6) continue;
    const fin = new THREE.Mesh(finGeo, copperMat);
    fin.position.set(-12.38, 14.5, z);
    fin.rotation.y = 0.24;
    fin.castShadow = true;
    onomo.add(fin);
  }
  const finSideGeo = new THREE.BoxGeometry(0.24, 17.6, 1.25);
  for (let x = -11.0; x <= 11.0; x += 1.4) {
    const fin = new THREE.Mesh(finSideGeo, copperMat);
    fin.position.set(x, 14.5, 18.38);
    fin.rotation.y = -0.24;
    fin.castShadow = true;
    onomo.add(fin);
  }

  const overhang = new THREE.Mesh(
    new THREE.BoxGeometry(27.8, 1.1, 39.8),
    new THREE.MeshStandardMaterial({ color: 0x222831, roughness: 0.42, metalness: 0.48 })
  );
  overhang.position.y = 23.8;
  overhang.castShadow = true;
  onomo.add(overhang);
  group.add(onomo);

  // ---- ZEN HOTEL CASABLANCA ----
  const zen = new THREE.Group();
  zen.position.set(31, 0, 178);
  const zenTex = createCasablancaBuildingTexture(555, 0, false);
  const zenEm = createCasablancaBuildingTexture(555, 0, true);
  const zenMat = new THREE.MeshStandardMaterial({
    map: zenTex, emissiveMap: zenEm, emissive: new THREE.Color(0xffe1a8),
    emissiveIntensity: 0.0, roughness: 0.52, metalness: 0.14,
  });
  emissiveMats.push(zenMat);
  const zenBody = new THREE.Mesh(new THREE.BoxGeometry(22, 26, 22), zenMat);
  zenBody.position.y = 13;
  zenBody.castShadow = true;
  zenBody.receiveShadow = true;
  zen.add(zenBody);

  const zenSignTex = createSignTexture(['ZEN', 'HOTEL'], {
    bg: '#1c2430', fg: '#fbbf24', accent: '#f59e0b', fontSize: 86,
  });
  const zenSignMat = new THREE.MeshStandardMaterial({
    map: zenSignTex, emissiveMap: zenSignTex,
    emissive: new THREE.Color(0xfbbf24), emissiveIntensity: 0.35, roughness: 0.30,
  });
  emissiveMats.push(zenSignMat);
  const zenSign = new THREE.Mesh(new THREE.PlaneGeometry(5.2, 3.2), zenSignMat);
  zenSign.rotation.y = -Math.PI / 2;
  zenSign.position.set(-11.12, 8.8, -5.0);
  zen.add(zenSign);
  group.add(zen);

  return group;
}

function buildBoulevardStreetwallAndCityContext(emissiveMats) {
  const group = new THREE.Group();
  group.name = 'maarif_massira_buildings';

  const roofMat = new THREE.MeshStandardMaterial({ color: 0xc5bfb4, roughness: 0.86 });
  const parapetMat = new THREE.MeshStandardMaterial({ color: 0xede9e0, roughness: 0.70 });
  const balconyMat = new THREE.MeshStandardMaterial({ color: 0xe6e1d7, roughness: 0.72 });
  const hvacMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.55, metalness: 0.35 });

  const blocks = [
    // East streetwall
    { x: 31, z: -102, w: 22, d: 34, h: 24, style: 0, seed: 11, face: -1 },
    { x: 31, z: -64, w: 22, d: 32, h: 21, style: 1, seed: 12, face: -1 },
    { x: 31, z: -26, w: 22, d: 34, h: 26, style: 4, seed: 13, face: -1 },
    { x: 31, z: 12, w: 22, d: 32, h: 22, style: 2, seed: 14, face: -1 },
    { x: 31, z: 48, w: 22, d: 30, h: 24, style: 3, seed: 15, face: -1 },
    { x: 31, z: 82, w: 22, d: 28, h: 20, style: 5, seed: 16, face: -1 },
    // West streetwall
    { x: -31, z: -104, w: 22, d: 32, h: 25, style: 3, seed: 21, face: 1 },
    { x: -31, z: -66, w: 22, d: 34, h: 22, style: 0, seed: 22, face: 1 },
    { x: -31, z: -28, w: 22, d: 32, h: 27, style: 2, seed: 23, face: 1 },
    { x: -31, z: 10, w: 22, d: 34, h: 23, style: 1, seed: 24, face: 1 },
    { x: -31, z: 48, w: 22, d: 32, h: 25, style: 4, seed: 25, face: 1 },
    { x: -31, z: 86, w: 22, d: 34, h: 21, style: 0, seed: 26, face: 1 },
    { x: -31, z: 124, w: 22, d: 32, h: 24, style: 3, seed: 27, face: 1 },
    { x: -31, z: 178, w: 22, d: 30, h: 22, style: 5, seed: 28, face: 1 },
    // Zerktouni flanking architectural blocks
    { x: -66, z: -182, w: 30, d: 28, h: 28, style: 4, seed: 31, face: 0 },
    { x: -104, z: -182, w: 32, d: 28, h: 24, style: 0, seed: 32, face: 0 },
    { x: 74, z: -182, w: 30, d: 28, h: 26, style: 2, seed: 33, face: 0 },
    { x: -68, z: -108, w: 28, d: 28, h: 23, style: 1, seed: 34, face: 0 },
    { x: 72, z: -106, w: 28, d: 28, h: 25, style: 3, seed: 35, face: 0 },
  ];

  const styleMats = [];
  for (let s = 0; s < 6; s++) {
    const map = createCasablancaBuildingTexture(600 + s * 17, s, false);
    const em = createCasablancaBuildingTexture(600 + s * 17, s, true);
    const mat = new THREE.MeshStandardMaterial({
      map, emissiveMap: em, emissive: new THREE.Color(0xffe1a6), emissiveIntensity: 0.0,
      roughness: s === 4 ? 0.22 : 0.60, metalness: s === 4 ? 0.58 : 0.10,
    });
    emissiveMats.push(mat);
    styleMats.push(mat);
  }

  for (const b of blocks) {
    const bGroup = new THREE.Group();
    bGroup.position.set(b.x, 0, b.z);
    const wallMat = styleMats[b.style % styleMats.length];
    const body = new THREE.Mesh(
      new THREE.BoxGeometry(b.w, b.h, b.d),
      [wallMat, wallMat, roofMat, roofMat, wallMat, wallMat]
    );
    body.position.y = b.h * 0.5;
    body.castShadow = true;
    body.receiveShadow = true;
    bGroup.add(body);

    // Real 3D extruded floor balcony ledges facing the boulevard (adds real architectural shadow depth!)
    if (b.face !== 0) {
      const ledgeX = b.face * (b.w * 0.5 + 0.42);
      const ledgeGeo = new THREE.BoxGeometry(0.88, 0.34, b.d - 1.4);
      for (let fy = 4.6; fy < b.h - 1.5; fy += 3.6) {
        const ledge = new THREE.Mesh(ledgeGeo, balconyMat);
        ledge.position.set(ledgeX, fy, 0);
        ledge.castShadow = true;
        bGroup.add(ledge);
      }
    }

    const parapet = new THREE.Mesh(new THREE.BoxGeometry(b.w + 0.5, 0.95, b.d + 0.5), parapetMat);
    parapet.position.y = b.h + 0.48;
    bGroup.add(parapet);

    const hvac = new THREE.Mesh(new THREE.BoxGeometry(Math.min(6, b.w * 0.28), 2.1, Math.min(7, b.d * 0.24)), hvacMat);
    hvac.position.set((b.seed % 3 - 1) * 2.5, b.h + 1.05, ((b.seed + 1) % 3 - 1) * 3.0);
    hvac.castShadow = true;
    bGroup.add(hvac);

    group.add(bGroup);
  }

  // ---- 260-BUILDING PROCEDURAL CASABLANCA MAARIF / ANFA CITY SKYLINE (1 InstancedMesh draw call!) ----
  const rand = mulberry32(2026);
  const ctxGeo = new THREE.BoxGeometry(1, 1, 1);
  const ctxMat = new THREE.MeshStandardMaterial({
    map: styleMats[0].map,
    color: 0xebe6dc,
    roughness: 0.72,
    metalness: 0.08,
  });
  const placements = [];
  for (let gx = -480; gx <= 480; gx += 38) {
    for (let gz = -480; gz <= 420; gz += 38) {
      // Skip our detailed central corridor + Twin Center + Zerktouni + ONOMO footprint
      const inMainCorridor = Math.abs(gx) < 56 && gz > -215 && gz < 220;
      const inZerktouni = Math.abs(gx) < 130 && gz > -205 && gz < -92;
      if (inMainCorridor || inZerktouni) continue;
      if (rand() < 0.14) continue; // urban courtyards & side streets
      const bw = 18 + rand() * 14;
      const bd = 18 + rand() * 14;
      const bh = 14 + rand() * 18 + (rand() < 0.08 ? 22 : 0); // occasional Casablanca high-rise
      placements.push({
        x: gx + (rand() - 0.5) * 6,
        z: gz + (rand() - 0.5) * 6,
        w: bw, h: bh, d: bd,
        shade: 0.88 + rand() * 0.16,
      });
    }
  }
  const cityInst = new THREE.InstancedMesh(ctxGeo, ctxMat, placements.length);
  cityInst.receiveShadow = true;
  const dummy = new THREE.Object3D();
  const cTmp = new THREE.Color();
  placements.forEach((p, i) => {
    dummy.position.set(p.x, p.h * 0.5, p.z);
    dummy.scale.set(p.w, p.h, p.d);
    dummy.updateMatrix();
    cityInst.setMatrixAt(i, dummy.matrix);
    cTmp.setRGB(p.shade, p.shade * 0.99, p.shade * 0.96);
    cityInst.setColorAt(i, cTmp);
  });
  cityInst.instanceMatrix.needsUpdate = true;
  if (cityInst.instanceColor) cityInst.instanceColor.needsUpdate = true;
  group.add(cityInst);

  return group;
}

function buildBoulevardInfrastructureAndTraffic(lampHeads) {
  const group = new THREE.Group();
  group.name = 'boulevard_infrastructure';

  // Wide Casablanca urban terrain ground
  const cityGround = new THREE.Mesh(
    new THREE.PlaneGeometry(1800, 1800),
    new THREE.MeshStandardMaterial({ color: 0x9b968d, roughness: 0.94 })
  );
  cityGround.rotation.x = -Math.PI / 2;
  cityGround.position.y = -0.05;
  cityGround.receiveShadow = true;
  group.add(cityGround);

  // Main 6-lane Boulevard Al Massira Al Khadra roadbed (21m x 440m)
  const mainRoad = new THREE.Mesh(
    new THREE.PlaneGeometry(21.0, 440.0),
    new THREE.MeshStandardMaterial({ map: createAsphaltTexture(), roughness: 0.80, metalness: 0.05 })
  );
  mainRoad.rotation.x = -Math.PI / 2;
  mainRoad.position.set(0, 0.01, 10);
  mainRoad.receiveShadow = true;
  group.add(mainRoad);

  // Cross-streets: Bd Zerktouni (Z = -142) & Rue Jean Jaurès (Z = +154)
  const crossRoadMat = new THREE.MeshStandardMaterial({ color: 0x353a44, roughness: 0.84 });
  const zerktouniRoad = new THREE.Mesh(new THREE.PlaneGeometry(360, 26), crossRoadMat);
  zerktouniRoad.rotation.x = -Math.PI / 2;
  zerktouniRoad.position.set(0, 0.015, -142);
  zerktouniRoad.receiveShadow = true;
  group.add(zerktouniRoad);

  const jauresRoad = new THREE.Mesh(new THREE.PlaneGeometry(280, 20), crossRoadMat);
  jauresRoad.rotation.x = -Math.PI / 2;
  jauresRoad.position.set(0, 0.015, 154);
  jauresRoad.receiveShadow = true;
  group.add(jauresRoad);

  // White Zebra Crosswalks
  const stripeMat = new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.72 });
  for (const cz of [-126, -157, 142, 166]) {
    for (let sx = -9.2; sx <= 9.2; sx += 1.55) {
      const stripe = new THREE.Mesh(new THREE.PlaneGeometry(0.75, 3.6), stripeMat);
      stripe.rotation.x = -Math.PI / 2;
      stripe.position.set(sx, 0.028, cz);
      group.add(stripe);
    }
  }

  // Elevated Terrazzo Sidewalks + Granite Curbs
  const sidewalkMat = new THREE.MeshStandardMaterial({ map: createSidewalkTexture(), roughness: 0.76 });
  const curbMat = new THREE.MeshStandardMaterial({ color: 0xc2bcb1, roughness: 0.78 });
  for (const seg of [{ zCenter: 8, len: 264 }, { zCenter: 192, len: 48 }]) {
    for (const side of [-1, 1]) {
      const sw = new THREE.Mesh(new THREE.BoxGeometry(8.8, 0.18, seg.len), sidewalkMat);
      sw.position.set(side * 14.9, 0.09, seg.zCenter);
      sw.receiveShadow = true;
      group.add(sw);
      const curb = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.20, seg.len), curbMat);
      curb.position.set(side * 10.64, 0.10, seg.zCenter);
      curb.receiveShadow = true;
      group.add(curb);
    }
  }

  // Raised Central Median
  const median = new THREE.Mesh(
    new THREE.BoxGeometry(1.7, 0.22, 258),
    new THREE.MeshStandardMaterial({ color: 0xc8c3b8, roughness: 0.80 })
  );
  median.position.set(0, 0.11, 9);
  median.receiveShadow = true;
  group.add(median);

  // Dual-Arm Boulevard LED Streetlamps
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.36, metalness: 0.78 });
  const lampHeadMat = new THREE.MeshStandardMaterial({
    color: 0xfef3c7, emissive: new THREE.Color(0xffd27d), emissiveIntensity: 0.15, roughness: 0.2,
  });
  lampHeads.push(lampHeadMat);

  for (let z = -112; z <= 130; z += 28) {
    const lamp = new THREE.Group();
    lamp.position.set(0, 0.22, z);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.14, 9.2, 8), poleMat);
    pole.position.y = 4.6;
    pole.castShadow = true;
    lamp.add(pole);
    for (const dir of [-1, 1]) {
      const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.055, 2.2, 6), poleMat);
      arm.position.set(dir * 1.0, 9.15, 0);
      arm.rotation.z = dir * 1.32;
      lamp.add(arm);
      const head = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.14, 0.28), lampHeadMat);
      head.position.set(dir * 2.05, 9.36, 0);
      lamp.add(head);
    }
    group.add(lamp);
  }

  // Urban Benches & Traffic Lights
  const woodMat = new THREE.MeshStandardMaterial({ color: 0x8a5a36, roughness: 0.72 });
  for (let z = -100; z <= 125; z += 45) {
    for (const side of [-1, 1]) {
      const bench = new THREE.Group();
      bench.position.set(side * 16.4, 0.18, z);
      const seat = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.08, 2.1), woodMat);
      seat.position.y = 0.45;
      seat.castShadow = true;
      bench.add(seat);
      for (const lz of [-0.8, 0.8]) {
        const leg = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.44, 0.12), poleMat);
        leg.position.set(0, 0.22, lz);
        bench.add(leg);
      }
      group.add(bench);
    }
  }

  const redLed = new THREE.MeshBasicMaterial({ color: 0xef4444 });
  const greenLed = new THREE.MeshBasicMaterial({ color: 0x22c55e });
  for (const [tx, tz, rotY] of [
    [-11.2, -128, 0], [11.2, -128, Math.PI],
    [-11.2, 144, 0], [11.2, 144, Math.PI],
  ]) {
    const tl = new THREE.Group();
    tl.position.set(tx, 0.18, tz);
    tl.rotation.y = rotY;
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.1, 5.2, 8), poleMat);
    mast.position.y = 2.6;
    tl.add(mast);
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.36, 1.05, 0.34), poleMat);
    box.position.set(0, 4.6, 0.18);
    tl.add(box);
    const light = new THREE.Mesh(new THREE.CircleGeometry(0.11, 12), tz < 0 ? greenLed : redLed);
    light.position.set(0, tz < 0 ? 4.32 : 4.88, 0.36);
    tl.add(light);
    group.add(tl);
  }

  // Tasteful low-poly Casablanca cars & iconic Red Petits Taxis (gives instant 1:1 human scale!)
  const carCabinMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.2, metalness: 0.7 });
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.85 });
  const headLightMat = new THREE.MeshBasicMaterial({ color: 0xfff8dc });
  const tailLightMat = new THREE.MeshBasicMaterial({ color: 0xef4444 });
  const carSpecs = [
    { x: 3.4, z: -86, dir: -1, color: 0xdc2626 },  // Petit Taxi Rouge Casablanca!
    { x: 6.4, z: -24, dir: -1, color: 0xf8fafc },
    { x: 3.4, z: 42, dir: -1, color: 0x334155 },
    { x: 6.4, z: 108, dir: -1, color: 0xdc2626 }, // Petit Taxi Rouge près d'ONOMO!
    { x: -3.4, z: -98, dir: 1, color: 0x94a3b8 },
    { x: -6.4, z: -12, dir: 1, color: 0xdc2626 }, // Petit Taxi Rouge!
    { x: -3.4, z: 68, dir: 1, color: 0xe2e8f0 },
    { x: -6.4, z: 128, dir: 1, color: 0x1e3a5f },
  ];
  for (const cs of carSpecs) {
    const car = new THREE.Group();
    car.position.set(cs.x, 0.02, cs.z);
    if (cs.dir < 0) car.rotation.y = Math.PI;
    const bodyMat = new THREE.MeshStandardMaterial({ color: cs.color, roughness: 0.32, metalness: 0.45 });
    const lower = new THREE.Mesh(new THREE.BoxGeometry(1.78, 0.62, 4.1), bodyMat);
    lower.position.y = 0.52;
    lower.castShadow = true;
    car.add(lower);
    const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.52, 0.56, 2.05), carCabinMat);
    cabin.position.set(0, 1.08, -0.18);
    cabin.castShadow = true;
    car.add(cabin);
    for (const wx of [-0.82, 0.82]) {
      for (const wz of [-1.25, 1.25]) {
        const w = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.22, 10), wheelMat);
        w.rotation.z = Math.PI / 2;
        w.position.set(wx, 0.32, wz);
        car.add(w);
      }
    }
    const hl = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.14, 0.06), headLightMat);
    hl.position.set(0, 0.58, 2.06);
    car.add(hl);
    const tl = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.14, 0.06), tailLightMat);
    tl.position.set(0, 0.58, -2.06);
    car.add(tl);
    group.add(car);
  }

  return group;
}

// ============================================================
// Main Entrypoint: Build Full Hybrid LOD3 Casablanca Scene
// ============================================================
export function createCasablancaHybridTwin(manifest, { treesOnly = false } = {}) {
  const root = new THREE.Group();
  root.name = treesOnly ? 'casablanca_chajarati_trees_layer' : 'casablanca_hybrid_lod3_twin';

  const emissiveMats = [];
  const lampHeadMats = [];
  const animatedTrees = [];
  const treeMap = new Map();

  // Reusable arched alpha-cutout palm frond geometries
  function makeCurvedFrondGeo(width, length, droop) {
    const geo = new THREE.PlaneGeometry(width, length, 2, 7);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i) + length * 0.5;
      const u = y / length;
      const archZ = -Math.pow(u, 1.85) * droop;
      const vFold = Math.abs(x) * 0.14;
      pos.setXYZ(i, x, y, archZ - vFold);
    }
    geo.computeVertexNormals();
    return geo;
  }

  const sharedGeos = {
    washFrond: makeCurvedFrondGeo(2.05, 2.75, 1.05),
    phoenixFrond: makeCurvedFrondGeo(1.75, 3.65, 1.48),
  };

  const sharedTreeMats = {
    graniteCurb: new THREE.MeshStandardMaterial({ color: 0xbcb6aa, roughness: 0.70, metalness: 0.06 }),
    soilMoist: new THREE.MeshStandardMaterial({ map: createSoilTexture(false), roughness: 0.96 }),
    soilDry: new THREE.MeshStandardMaterial({ map: createSoilTexture(true), roughness: 0.98 }),
    castIron: new THREE.MeshStandardMaterial({ color: 0x262d37, roughness: 0.48, metalness: 0.78 }),
    dripPipe: new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.45, metalness: 0.12 }),
    dripEmitter: new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.32 }),
    washBark: new THREE.MeshStandardMaterial({ map: createPalmBarkTexture(false), roughness: 0.92 }),
    phoenixBark: new THREE.MeshStandardMaterial({ map: createPalmBarkTexture(true), roughness: 0.90 }),
    ficusBark: new THREE.MeshStandardMaterial({ color: 0x7d746a, roughness: 0.88 }),
    crownSkirt: new THREE.MeshStandardMaterial({ color: 0x7a5c38, roughness: 0.92 }),
    washFrond: new THREE.MeshStandardMaterial({
      map: createPalmFrondTexture('fan'), alphaTest: 0.35, transparent: false, side: THREE.DoubleSide, roughness: 0.58,
    }),
    washFrondStressed: new THREE.MeshStandardMaterial({
      map: createPalmFrondTexture('fan'), color: 0xcbd488, alphaTest: 0.35, side: THREE.DoubleSide, roughness: 0.68,
    }),
    washFrondDry: new THREE.MeshStandardMaterial({
      map: createPalmFrondTexture('fan'), color: 0xc29b61, alphaTest: 0.35, side: THREE.DoubleSide, roughness: 0.86,
    }),
    phoenixFrond: new THREE.MeshStandardMaterial({
      map: createPalmFrondTexture('healthy'), alphaTest: 0.35, side: THREE.DoubleSide, roughness: 0.56,
    }),
    phoenixFrondStressed: new THREE.MeshStandardMaterial({
      map: createPalmFrondTexture('stressed'), alphaTest: 0.35, side: THREE.DoubleSide, roughness: 0.68,
    }),
    phoenixFrondDry: new THREE.MeshStandardMaterial({
      map: createPalmFrondTexture('dry'), alphaTest: 0.35, side: THREE.DoubleSide, roughness: 0.86,
    }),
    ficusLeaf: new THREE.MeshStandardMaterial({ color: 0x2d6d36, roughness: 0.66 }),
    ficusLeafDry: new THREE.MeshStandardMaterial({ color: 0x5d7838, roughness: 0.74 }),
  };

  if (!treesOnly) {
    root.add(buildBoulevardInfrastructureAndTraffic(lampHeadMats));
    root.add(buildTwinCenterComplex(emissiveMats));
    root.add(buildOnomoAndZenHotels(emissiveMats));
    root.add(buildBoulevardStreetwallAndCityContext(emissiveMats));
  }

  const treesGroup = new THREE.Group();
  treesGroup.name = 'chajarati_trees_3d';
  (manifest?.chajarati_trees || []).forEach((tree, idx) => {
    const built = buildBotanicalTree(tree, sharedTreeMats, sharedGeos, 1000 + idx * 31);
    treesGroup.add(built.root);
    animatedTrees.push(built);
    treeMap.set(tree.id, { tree, group: built.root });
  });
  root.add(treesGroup);

  function setMoodLighting(moodKey) {
    const isNight = moodKey === 'night';
    const isGolden = moodKey === 'golden';
    const winEm = isNight ? 1.05 : (isGolden ? 0.35 : 0.0);
    const lampEm = isNight ? 1.95 : (isGolden ? 0.90 : 0.12);
    for (const mat of emissiveMats) {
      mat.emissiveIntensity = mat.emissiveMap && mat.map === mat.emissiveMap
        ? (isNight ? 0.95 : (isGolden ? 0.55 : 0.25))
        : winEm;
    }
    for (const mat of lampHeadMats) mat.emissiveIntensity = lampEm;
  }

  function setChajaratiRingsVisible(visible) {
    treesGroup.traverse((obj) => {
      if (obj.userData?.isChajaratiRing) obj.visible = visible;
    });
  }

  function updateWind(timeSec) {
    for (const item of animatedTrees) {
      item.swayGroup.rotation.z = Math.sin(timeSec * 1.15 + item.phase) * 0.022;
      item.swayGroup.rotation.x = Math.cos(timeSec * 0.85 + item.phase) * 0.015;
    }
  }

  function dispose() {
    root.traverse((obj) => {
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
  }

  return { root, treesGroup, treeMap, setMoodLighting, setChajaratiRingsVisible, updateWind, dispose };
}
