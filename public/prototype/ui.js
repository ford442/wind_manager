// Pointer and keyboard input, the side controls and start-up.
'use strict';

// Classic scripts, run in the order prototype.html lists them, sharing one
// global scope; `scene` is the shared bundle the page puts on `window`.

// Interaction
function canvasToWorld(e) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = W / rect.width;
  const scaleY = H / rect.height;
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top) * scaleY
  };
}

function handlePointerDown(e) {
  e.preventDefault();
  const { x, y } = canvasToWorld(e);
  const hit = getEmitterAt(x, y);

  if (hit) {
    selectedEmitter = hit;
    updateSelectedUI();
    
    // Check if starting an angle drag (click near the direction arrow)
    const dx = x - hit.x;
    const dy = y - hit.y;
    const dist = Math.hypot(dx, dy);
    
    if (dist > 9 && dist < 38) {
      // angle drag
      isSettingAngle = true;
      angleStartX = x;
      angleStartY = y;
    } else {
      // position drag
      isDragging = true;
      dragOffsetX = x - hit.x;
      dragOffsetY = y - hit.y;
    }
  } else {
    // Create new emitter
    const useType = (e.shiftKey) ? (mode === 'water' ? 'wind' : 'water') : mode;
    const newE = createEmitter(x, y, useType);
    emitters.push(newE);
    selectedEmitter = newE;
    updateSelectedUI();
    
    // Start dragging the new one immediately
    isDragging = true;
    dragOffsetX = 0;
    dragOffsetY = 0;
  }
}

function handlePointerMove(e) {
  const { x, y } = canvasToWorld(e);

  if (isDragging && selectedEmitter) {
    selectedEmitter.x = Math.max(20, Math.min(W - 20, x - dragOffsetX));
    selectedEmitter.y = Math.max(35, Math.min(GROUND_Y - 3, y - dragOffsetY));
    updateSelectedUI();
  }

  if (isSettingAngle && selectedEmitter) {
    const dx = x - selectedEmitter.x;
    const dy = y - selectedEmitter.y;
    let ang = Math.atan2(dy, dx) * (180 / Math.PI) + 90; // convert to our "0 = up" convention
    ang = Math.max(-90, Math.min(90, ang));
    selectedEmitter.angle = ang;
    syncUIFromEmitter();
    updateSelectedUI();
  }
}

function handlePointerUp() {
  isDragging = false;
  isSettingAngle = false;
}

function handleClick(e) {
  // click without drag handled in down already for creation
}

function setupControls() {
  // Global wind
  const gw = document.getElementById('global-wind');
  gw.addEventListener('input', () => {
    globalWind = parseFloat(gw.value);
  });

  // Mode buttons
  const mw = document.getElementById('mode-water');
  const mwi = document.getElementById('mode-wind');
  function setMode(m) {
    mode = m;
    document.getElementById('mode-val').textContent = m === 'water' ? 'water + wind' : 'wind';
    mw.classList.toggle('bg-sky-600', m === 'water');
    mw.classList.toggle('bg-slate-700', m !== 'water');
    mwi.classList.toggle('bg-emerald-600', m === 'wind');
    mwi.classList.toggle('bg-slate-700', m !== 'wind');
  }
  mw.addEventListener('click', () => setMode('water'));
  mwi.addEventListener('click', () => setMode('wind'));
  setMode('water');

  // Emitter sliders
  const power = document.getElementById('power');
  const angle = document.getElementById('angle');
  const spread = document.getElementById('spread');

  [power, angle, spread].forEach(el => {
    el.addEventListener('input', () => {
      updateEmitterFromUI();
      updateEmitterValueLabels();
    });
  });

  power.addEventListener('input', updateEmitterValueLabels);
  angle.addEventListener('input', updateEmitterValueLabels);
  spread.addEventListener('input', updateEmitterValueLabels);

  // Delete
  document.getElementById('delete-emitter').addEventListener('click', () => {
    if (!selectedEmitter) return;
    emitters = emitters.filter(e => e.id !== selectedEmitter.id);
    selectedEmitter = null;
    updateSelectedUI();
  });

  // Pulse: temporary boost
  document.getElementById('pulse-emitter').addEventListener('click', () => {
    if (!selectedEmitter) return;
    const orig = selectedEmitter.power;
    selectedEmitter.power = Math.min(9.5, orig * 2.6);
    setTimeout(() => {
      if (selectedEmitter) selectedEmitter.power = orig;
    }, 380);
  });

  // Quick actions
  document.getElementById('clear-water').addEventListener('click', () => {
    waterParticles = [];
  });

  document.getElementById('add-example').addEventListener('click', () => {
    addExampleSetup();
  });

  document.getElementById('reset-all').addEventListener('click', () => {
    resetScene();
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') {
      selectedEmitter = null;
      updateSelectedUI();
    }
    if (ev.key.toLowerCase() === 'w') setMode('wind');
    if (ev.key.toLowerCase() === 'j' || ev.key.toLowerCase() === 'h') setMode('water');
    if (ev.key === 'Delete' || ev.key === 'Backspace') {
      if (selectedEmitter) {
        emitters = emitters.filter(e => e.id !== selectedEmitter.id);
        selectedEmitter = null;
        updateSelectedUI();
      }
    }
    if (ev.key === ' ' && selectedEmitter) {
      ev.preventDefault();
      const orig = selectedEmitter.power;
      selectedEmitter.power = Math.min(9.5, orig * 2.8);
      setTimeout(() => { if (selectedEmitter) selectedEmitter.power = orig; }, 420);
    }
  });

  // Value label live update
  ['power', 'angle', 'spread'].forEach(id => {
    const el = document.getElementById(id);
    el.addEventListener('input', updateEmitterValueLabels);
  });
  // initial labels
  updateEmitterValueLabels();
}

function setupCanvasListeners() {
  canvas.addEventListener('pointerdown', handlePointerDown);
  canvas.addEventListener('pointermove', handlePointerMove);
  window.addEventListener('pointerup', handlePointerUp);
  canvas.addEventListener('click', handleClick);

  // Prevent context menu on right click for nicer UX
  canvas.addEventListener('contextmenu', e => {
    e.preventDefault();
    const { x, y } = canvasToWorld(e);
    const hit = getEmitterAt(x, y);
    if (hit) {
      // quick delete on right click
      emitters = emitters.filter(e => e.id !== hit.id);
      if (selectedEmitter && selectedEmitter.id === hit.id) {
        selectedEmitter = null;
        updateSelectedUI();
      }
    } else {
      // right click = quick wind emitter
      const ne = createEmitter(x, y, 'wind');
      emitters.push(ne);
      selectedEmitter = ne;
      updateSelectedUI();
    }
  });

  // Bonus: mouse move creates temporary wind influence when no emitter selected
  let lastMouse = {x: W/2, y: GROUND_Y - 80};
  canvas.addEventListener('pointermove', (e) => {
    const { x, y } = canvasToWorld(e);
    lastMouse = {x, y};
  });
}

function init() {
  initGrass();
  initTrees();
  initHouses();
  initClouds();

  // Start with one water emitter at the shared left-fence layout position
  const start = scene.defaultPlaygroundEmitter(W, H);
  emitters.push({
    id: 1,
    type: 'water',
    x: start.x,
    y: start.y,
    angle: -18,
    power: 3.3,
    spread: 15,
    radius: 270
  });
  selectedEmitter = emitters[0];

  setupControls();
  setupCanvasListeners();
  updateSelectedUI();

  // Seed a few wind tracers
  for (let i = 0; i < 12; i++) {
    windTracers.push({
      x: 80 + Math.random() * 200,
      y: 120 + Math.random() * 180,
      vx: (Math.random() - 0.3) * 1.8,
      vy: Math.random() * 0.6,
      life: 30 + Math.random() * 20
    });
  }

  // Boot
  loop();

  // Auto-demo pulse after a moment
  setTimeout(() => {
    if (emitters.length > 0 && emitters[0].type === 'water') {
      const e0 = emitters[0];
      const orig = e0.power;
      e0.power = 5.8;
      setTimeout(() => { if (e0) e0.power = orig; }, 650);
    }
  }, 1600);

  // Helpful console note
  console.log('%c[wind_manager] Ready. Try different emitter arrangements. Strong upward water on the left shakes the tall tree.', 'color:#64748b');
}

window.onload = init;
