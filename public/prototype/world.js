// The playground's state, wind field, scenery and emitters.
'use strict';

// Classic scripts, run in the order prototype.html lists them, sharing one
// global scope; `scene` is the shared bundle the page puts on `window`.

const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d', { alpha: true });

// Scene dimensions (logical)
const W = canvas.width;
const H = canvas.height;
const GROUND_Y = scene.groundLineY(H);
const C = scene.SCENE_COLORS;

// State
let time = 0;
let globalWind = 1.8;
let emitters = [];
let waterParticles = [];
let windTracers = [];
let selectedEmitter = null;
let mode = 'water'; // 'water' or 'wind'
let isDragging = false;
let dragOffsetX = 0, dragOffsetY = 0;
let isSettingAngle = false;
let angleStartX = 0, angleStartY = 0;

// Simple seeded-ish noise for wind (multi-octave sine approximation)
function windNoise(x, y, t) {
  const s1 = Math.sin(x * 0.011 + t * 0.7) * 0.6;
  const s2 = Math.sin(x * 0.027 + y * 0.009 + t * 1.1) * 0.35;
  const s3 = Math.sin(x * 0.051 - y * 0.017 + t * 0.45) * 0.22;
  return s1 + s2 + s3;
}

function getWindAt(x, y) {
  // Global wind (mostly horizontal, slight vertical variation)
  let vx = globalWind * (1.0 + Math.sin(y * 0.008 + time * 0.4) * 0.15);
  let vy = globalWind * 0.08 * Math.sin(x * 0.012 + time * 0.6);

  // Add noise turbulence
  const noise = windNoise(x, y, time);
  vx += noise * (1.2 + globalWind * 0.3);
  vy += windNoise(x + 140, y + 80, time * 0.9) * 0.6;

  // Localized emitters
  for (const e of emitters) {
    const dx = x - e.x;
    const dy = y - (e.y - 10); // bias a little upward
    const dist = Math.hypot(dx, dy);
    if (dist < 6) continue;

    const falloff = Math.max(0, 1 - (dist / (e.radius || 260)));
    const falloff2 = Math.pow(falloff, 1.6); // sharper dropoff

    const strength = (e.power || 2.5) * falloff2 * 1.1;
    const dirX = Math.cos(e.angle - Math.PI / 2); // 0 = up
    const dirY = Math.sin(e.angle - Math.PI / 2);

    // Core stream direction
    vx += dirX * strength * 1.6;
    vy += dirY * strength * 1.6;

    // Add some spread / curl around the stream
    const cross = -dy * 0.6 + dx * 0.3; // perpendicular-ish
    vx += cross * strength * 0.035 * (e.spread || 20) / 20;
    vy += -cross * strength * 0.018;

    // Water jets create extra visible turbulence
    if (e.type === 'water') {
      vx += noise * strength * 0.4;
      vy += (Math.sin(dist * 0.07 + time * 3) * 0.6) * strength * 0.25;
    }
  }
  return { vx, vy };
}

// Grass
let grass = [];
function initGrass() {
  grass = [];
  for (let i = 0; i < 140; i++) {
    const x = 30 + Math.random() * (W - 60);
    const h = 18 + Math.random() * 32;
    const density = Math.random() * 0.6 + 0.7;
    grass.push({
      x,
      baseY: GROUND_Y + (Math.random() - 0.5) * 3,
      h,
      phase: Math.random() * Math.PI * 2,
      sway: 0,
      segments: 3 + (h > 32 ? 1 : 0),
      thickness: 1.1 + Math.random() * 0.6
    });
  }
  // Sort by x for slight depth layering
  grass.sort((a, b) => a.x - b.x);
}

// Trees — positions from shared layout (sceneData.ts)
let trees = [];
function initTrees() {
  trees = scene.layoutTreesForCanvas(W, H);
}

// Houses — shared layout
let houses = [];
function initHouses() {
  houses = scene.layoutHousesForCanvas(W, H);
}

// Clouds — shared layout
let clouds = [];
function initClouds() {
  clouds = scene.layoutCloudsForCanvas(W, H);
}

function resetScene() {
  emitters = [];
  waterParticles = [];
  windTracers = [];
  selectedEmitter = null;
  initGrass();
  initTrees();
  initHouses();
  initClouds();
  updateSelectedUI();
}

function addExampleSetup() {
  const left = scene.defaultPlaygroundEmitter(W, H);
  emitters.push({
    id: Date.now(),
    type: 'water',
    x: left.x,
    y: left.y,
    angle: left.angle,
    power: 4.6,
    spread: 14,
    radius: 310
  });
  emitters.push({
    id: Date.now() + 1,
    type: 'wind',
    x: scene.LAYOUT.emitterLeft * W + 115,
    y: GROUND_Y - 55,
    angle: 18,
    power: 3.2,
    spread: 27,
    radius: 240
  });
  emitters.push({
    id: Date.now() + 2,
    type: 'water',
    x: scene.LAYOUT.emitterCenter * W - 70,
    y: GROUND_Y - 12,
    angle: -32,
    power: 2.1,
    spread: 22,
    radius: 180
  });
  updateSelectedUI();
}

// Emitters
function createEmitter(x, y, type) {
  return {
    id: Date.now() + Math.random(),
    type,                 // 'water' | 'wind'
    x: Math.max(25, Math.min(W - 25, x)),
    y: Math.max(40, Math.min(GROUND_Y - 5, y)),
    angle: -12 + (Math.random() - 0.5) * 18, // mostly upward
    power: type === 'water' ? 2.8 : 3.4,
    spread: type === 'water' ? 16 : 24,
    radius: type === 'water' ? 280 : 220
  };
}

function getEmitterAt(px, py) {
  let closest = null;
  let minDist = 26;
  for (const e of emitters) {
    const d = Math.hypot(e.x - px, e.y - py);
    if (d < minDist) {
      minDist = d;
      closest = e;
    }
  }
  return closest;
}

function updateEmitterFromUI() {
  if (!selectedEmitter) return;
  const power = parseFloat(document.getElementById('power').value);
  const angle = parseFloat(document.getElementById('angle').value);
  const spread = parseFloat(document.getElementById('spread').value);

  selectedEmitter.power = power;
  selectedEmitter.angle = angle;
  selectedEmitter.spread = spread;
}

function syncUIFromEmitter() {
  if (!selectedEmitter) return;
  document.getElementById('power').value = selectedEmitter.power;
  document.getElementById('angle').value = selectedEmitter.angle;
  document.getElementById('spread').value = selectedEmitter.spread;
  updateEmitterValueLabels();
}

function updateEmitterValueLabels() {
  const p = document.getElementById('power-val');
  const a = document.getElementById('angle-val');
  const s = document.getElementById('spread-val');
  p.textContent = parseFloat(document.getElementById('power').value).toFixed(1);
  a.textContent = parseFloat(document.getElementById('angle').value).toFixed(0);
  s.textContent = parseFloat(document.getElementById('spread').value).toFixed(0);
}

function updateSelectedUI() {
  const info = document.getElementById('selected-info');
  const ctrls = document.getElementById('emitter-controls');
  
  if (!selectedEmitter) {
    info.innerHTML = '<span class="text-slate-500">None selected — click an emitter or add one</span>';
    ctrls.style.opacity = '0.4';
    ctrls.style.pointerEvents = 'none';
    return;
  }
  ctrls.style.opacity = '1';
  ctrls.style.pointerEvents = 'auto';

  const t = selectedEmitter.type === 'water' ? 
    '<span class="text-sky-400">WATER JET</span>' : 
    '<span class="text-emerald-400">WIND GUST</span>';
  
  info.innerHTML = `
    <div class="flex justify-between items-center">
      <div>${t}</div>
      <div class="text-[10px] text-slate-500 font-mono">#${selectedEmitter.id.toString().slice(-4)}</div>
    </div>
    <div class="text-[10px] mt-0.5 text-slate-400">
      x:${Math.round(selectedEmitter.x)} y:${Math.round(selectedEmitter.y)}
    </div>
  `;
  
  syncUIFromEmitter();
}
