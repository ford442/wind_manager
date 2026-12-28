// Scenery, emitters and particles on the canvas, and the frame loop.
'use strict';

// Classic scripts, run in the order prototype.html lists them, sharing one
// global scope; `scene` is the shared bundle the page puts on `window`.

// Drawing helpers (sky/ground from shared sceneCanvas)
function drawSky() {
  scene.drawStylizedSky(ctx, W, H, 1);
}

function drawGround() {
  scene.drawStylizedGroundBase(ctx, W, H, 1);
}

function drawGrass() {
  ctx.strokeStyle = C.grassStroke;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  for (const blade of grass) {
    const wind = getWindAt(blade.x, blade.baseY - blade.h * 0.5);
    
    // Sway response: stronger at top, influenced by height
    const windForce = wind.vx * 0.9 + wind.vy * 0.3;
    const targetSway = windForce * (0.6 + blade.h / 55);
    
    blade.sway = blade.sway * 0.78 + targetSway * 0.22;

    const sway = blade.sway + Math.sin(time * 2.3 + blade.phase) * 1.4;

    ctx.lineWidth = blade.thickness;
    ctx.beginPath();
    
    let cx = blade.x;
    let cy = blade.baseY;
    ctx.moveTo(cx, cy);

    const segs = blade.segments;
    for (let s = 1; s <= segs; s++) {
      const t = s / segs;
      const bend = sway * t * t * (1.0 + t * 0.3); // more bend higher up
      const len = blade.h / segs;
      cx += bend * 0.6;
      cy -= len;
      ctx.lineTo(cx, cy);
    }
    ctx.stroke();
  }
  ctx.lineWidth = 1;
}

function drawTree(tree) {
  const wind = getWindAt(tree.x, GROUND_Y - tree.h * 0.6);
  const windX = wind.vx * 0.75 + wind.vy * 0.15;

  // Different response by type
  let amp = 1.0;
  let freq = 1.6;
  if (tree.type === 'tall') { amp = 1.35; freq = 0.95; }
  else if (tree.type === 'medium') { amp = 0.95; freq = 1.35; }
  else { amp = 0.7; freq = 2.1; }

  const sway = (Math.sin(time * freq + tree.phase) * 2.5 + windX * amp) * 0.7;
  const topSway = sway * 1.15;
  const midSway = sway * 0.75;

  // Trunk
  ctx.strokeStyle = C.trunk;
  ctx.lineWidth = tree.type === 'tall' ? 6.5 : tree.type === 'medium' ? 4.5 : 3.5;
  ctx.beginPath();
  ctx.moveTo(tree.x, GROUND_Y);
  ctx.quadraticCurveTo(
    tree.x + midSway * 0.35, GROUND_Y - tree.h * 0.55,
    tree.x + topSway * 0.55, GROUND_Y - tree.h
  );
  ctx.stroke();

  // Foliage layers
  const foliageColor = tree.type === 'tall' ? C.foliage : C.foliageMid;
  ctx.fillStyle = foliageColor;

  const layers = tree.type === 'tall' ? 5 : tree.type === 'medium' ? 4 : 3;
  for (let i = 0; i < layers; i++) {
    const ly = GROUND_Y - tree.h * (0.18 + i * 0.18);
    const lx = tree.x + (i === 0 ? midSway : (i === layers - 1 ? topSway : sway)) * (0.6 + i * 0.12);
    const r = 18 + (tree.h / 9) * (0.75 + Math.sin(i) * 0.15) - i * 1.5;

    ctx.beginPath();
    ctx.ellipse(lx, ly, r * 0.9, r * (0.7 + i * 0.05), sway * 0.01, 0, Math.PI * 2);
    ctx.fill();

    // highlight
    ctx.fillStyle = '#4ade80';
    ctx.globalAlpha = 0.18;
    ctx.beginPath();
    ctx.ellipse(lx - r * 0.25, ly - r * 0.2, r * 0.45, r * 0.32, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = foliageColor;
  }

  // top tuft
  ctx.beginPath();
  ctx.ellipse(
    tree.x + topSway * 0.6, GROUND_Y - tree.h - 6, 
    11, 9, topSway * 0.02, 0, Math.PI * 2
  );
  ctx.fill();
  ctx.lineWidth = 1;
}

function drawHouse(h) {
  const wind = getWindAt(h.x, GROUND_Y - h.h * 0.3);
  h.flagSway = h.flagSway * 0.8 + wind.vx * 0.55;

  // Body
  ctx.fillStyle = C.houseBody;
  ctx.fillRect(h.x - h.w / 2, GROUND_Y - h.h, h.w, h.h);

  // Roof
  ctx.fillStyle = C.houseRoof;
  ctx.beginPath();
  ctx.moveTo(h.x - h.w / 2 - 6, GROUND_Y - h.h);
  ctx.lineTo(h.x, GROUND_Y - h.h - h.h * 0.55);
  ctx.lineTo(h.x + h.w / 2 + 6, GROUND_Y - h.h);
  ctx.fill();

  // Windows
  ctx.fillStyle = '#64748b';
  const winW = 8, winH = 9;
  ctx.fillRect(h.x - h.w * 0.28, GROUND_Y - h.h * 0.68, winW, winH);
  ctx.fillRect(h.x + h.w * 0.12, GROUND_Y - h.h * 0.68, winW, winH);
  if (h.w > 70) {
    ctx.fillRect(h.x - h.w * 0.28, GROUND_Y - h.h * 0.42, winW, winH);
  }

  // Door
  ctx.fillStyle = '#1e2937';
  ctx.fillRect(h.x - 5, GROUND_Y - 28, 11, 28);

  // Flag / chimney indicator of wind
  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1.5;
  const fx = h.x + h.w / 2 + 4;
  const fy = GROUND_Y - h.h - h.h * 0.35;
  ctx.beginPath();
  ctx.moveTo(fx, fy);
  ctx.quadraticCurveTo(
    fx + 12 + h.flagSway * 0.8, fy - 2 + h.flagSway * 0.2,
    fx + 22 + h.flagSway * 1.6, fy + 4 + h.flagSway * 0.6
  );
  ctx.stroke();
  ctx.lineWidth = 1;
}

function drawCloud(c) {
  const wind = getWindAt(c.x, c.y);
  // Clouds move slower
  c.x += wind.vx * 0.035 + (globalWind * 0.022);
  if (c.x > W + 80) c.x = -90;
  if (c.x < -90) c.x = W + 80;

  const bob = Math.sin(time * 0.4 + c.phase) * 1.5;

  ctx.fillStyle = 'rgba(226, 232, 240, 0.82)';
  const s = c.s;
  
  ctx.beginPath();
  ctx.ellipse(c.x, c.y + bob, 26 * s, 11 * s, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.ellipse(c.x - 18 * s, c.y - 1 + bob, 17 * s, 12 * s, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.ellipse(c.x + 19 * s, c.y + 1 + bob, 15 * s, 9.5 * s, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.ellipse(c.x - 5 * s, c.y - 7 + bob, 12 * s, 9 * s, 0, 0, Math.PI * 2);
  ctx.fill();
}

function drawWindVisualization() {
  // Subtle vector field
  ctx.strokeStyle = 'rgba(163, 163, 172, 0.22)';
  ctx.lineWidth = 1.0;

  const stepX = 52;
  const stepY = 44;
  for (let x = 38; x < W - 20; x += stepX) {
    for (let y = 55; y < GROUND_Y - 20; y += stepY) {
      const w = getWindAt(x, y);
      const len = Math.min(28, Math.hypot(w.vx, w.vy) * 1.4);
      if (len < 1.5) continue;

      const nx = w.vx / (Math.hypot(w.vx, w.vy) || 1);
      const ny = w.vy / (Math.hypot(w.vx, w.vy) || 1);

      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + nx * len, y + ny * len);
      ctx.stroke();

      // small arrow head
      const hx = x + nx * len;
      const hy = y + ny * len;
      ctx.beginPath();
      ctx.moveTo(hx, hy);
      ctx.lineTo(hx - nx * 4 + ny * 2.5, hy - ny * 4 - nx * 2.5);
      ctx.moveTo(hx, hy);
      ctx.lineTo(hx - nx * 4 - ny * 2.5, hy - ny * 4 + nx * 2.5);
      ctx.stroke();
    }
  }
  ctx.lineWidth = 1;
}

function drawEmitters() {
  for (const e of emitters) {
    const isSel = selectedEmitter && selectedEmitter.id === e.id;
    const r = e.type === 'water' ? 7 : 6.5;

    // glow
    ctx.fillStyle = e.type === 'water' ? 'rgba(56, 189, 248, 0.25)' : 'rgba(52, 211, 153, 0.25)';
    ctx.beginPath();
    ctx.arc(e.x, e.y, r * 2.1, 0, Math.PI * 2);
    ctx.fill();

    // core
    ctx.fillStyle = e.type === 'water' ? '#38bdf8' : '#34d399';
    ctx.beginPath();
    ctx.arc(e.x, e.y, r, 0, Math.PI * 2);
    ctx.fill();

    if (isSel) {
      ctx.strokeStyle = '#f1f5f9';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(e.x, e.y, r + 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.lineWidth = 1;
    }

    // direction indicator
    const dirX = Math.cos(e.angle - Math.PI / 2) * 18;
    const dirY = Math.sin(e.angle - Math.PI / 2) * 18;
    ctx.strokeStyle = e.type === 'water' ? '#bae6fd' : '#a7f3d0';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(e.x, e.y);
    ctx.lineTo(e.x + dirX, e.y + dirY);
    ctx.stroke();

    // arrow head
    const ax = e.x + dirX;
    const ay = e.y + dirY;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(ax - dirX * 0.35 + dirY * 0.45, ay - dirY * 0.35 - dirX * 0.45);
    ctx.moveTo(ax, ay);
    ctx.lineTo(ax - dirX * 0.35 - dirY * 0.45, ay - dirY * 0.35 + dirX * 0.45);
    ctx.stroke();
    ctx.lineWidth = 1;
  }
}

function emitFromHoses() {
  for (const e of emitters) {
    if (e.type !== 'water') continue;

    const num = 2 + Math.floor(e.power / 1.5);
    for (let i = 0; i < num; i++) {
      const spreadRad = (e.spread || 18) * (Math.PI / 180);
      const jitter = (Math.random() - 0.5) * spreadRad * 1.6;
      const a = e.angle * (Math.PI / 180) + jitter - Math.PI / 2;

      const speed = e.power * (0.85 + Math.random() * 0.45);
      const vx0 = Math.cos(a) * speed;
      const vy0 = Math.sin(a) * speed;

      waterParticles.push({
        x: e.x + (Math.random() - 0.5) * 3,
        y: e.y + (Math.random() - 0.5) * 3,
        vx: vx0,
        vy: vy0,
        life: 52 + Math.random() * 28,
        size: 1.6 + Math.random() * 1.3
      });
    }
  }
}

function updateParticles() {
  // Water
  for (let i = waterParticles.length - 1; i >= 0; i--) {
    const p = waterParticles[i];
    const w = getWindAt(p.x, p.y);

    // Air drag + wind
    const drag = 0.048;
    p.vx += (w.vx * 0.85 - p.vx * 0.6) * drag;
    p.vy += (w.vy * 0.6 - p.vy * 0.2) * drag;

    // Gravity
    p.vy += 0.145;

    // slight air resistance
    p.vx *= 0.993;
    p.vy *= 0.993;

    p.x += p.vx;
    p.y += p.vy;
    p.life -= 1;

    // ground splat / disappear
    if (p.y > GROUND_Y - 1) {
      p.life = Math.min(p.life, 4);
      p.vy = Math.abs(p.vy) * -0.2;
      p.vx *= 0.3;
    }

    if (p.life <= 0 || p.x < -30 || p.x > W + 30) {
      waterParticles.splice(i, 1);
    }
  }

  // Wind tracers (visual only)
  for (let i = windTracers.length - 1; i >= 0; i--) {
    const t = windTracers[i];
    const w = getWindAt(t.x, t.y);
    t.vx = t.vx * 0.88 + w.vx * 0.12;
    t.vy = t.vy * 0.88 + w.vy * 0.12;
    t.x += t.vx * 0.65;
    t.y += t.vy * 0.65;
    t.life -= 1;
    if (t.life <= 0) windTracers.splice(i, 1);
  }

  // Occasionally spawn wind tracers near active emitters
  if (Math.random() < 0.65 && emitters.length > 0) {
    const e = emitters[Math.floor(Math.random() * emitters.length)];
    const spread = (e.spread || 18) * 0.6;
    const a = (e.angle - 90) * Math.PI / 180;
    windTracers.push({
      x: e.x + Math.cos(a) * 6 + (Math.random() - 0.5) * spread,
      y: e.y + Math.sin(a) * 6 + (Math.random() - 0.5) * spread * 0.6,
      vx: Math.cos(a) * (e.power * 0.4),
      vy: Math.sin(a) * (e.power * 0.4),
      life: 18 + Math.random() * 14
    });
  }
}

function drawParticles() {
  // Water
  ctx.fillStyle = '#67e8f9';
  for (const p of waterParticles) {
    const alpha = Math.max(0.15, Math.min(0.95, p.life / 45));
    ctx.globalAlpha = alpha;
    const r = p.size * (0.7 + Math.min(1, p.life / 20) * 0.3);
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.fill();

    // motion hint
    if (p.vy > 1.5 || Math.abs(p.vx) > 1.8) {
      ctx.globalAlpha = alpha * 0.45;
      ctx.beginPath();
      ctx.moveTo(p.x - p.vx * 0.18, p.y - p.vy * 0.18);
      ctx.lineTo(p.x, p.y);
      ctx.strokeStyle = '#67e8f9';
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.lineWidth = 1;
    }
  }
  ctx.globalAlpha = 1;

  // Wind tracers
  ctx.strokeStyle = 'rgba(163, 172, 182, 0.45)';
  ctx.lineWidth = 1.25;
  for (const t of windTracers) {
    const a = Math.max(0.1, t.life / 26);
    ctx.globalAlpha = a;
    ctx.beginPath();
    ctx.moveTo(t.x - t.vx * 0.5, t.y - t.vy * 0.5);
    ctx.lineTo(t.x + t.vx * 0.25, t.y + t.vy * 0.25);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.lineWidth = 1;
}

function draw() {
  ctx.clearRect(0, 0, W, H);

  drawSky();
  drawGround();

  // Background elements first
  for (const c of clouds) drawCloud(c);

  // Trees (back to front)
  for (const t of trees) {
    drawTree(t);
  }

  for (const h of houses) {
    drawHouse(h);
  }

  // Grass on top of ground elements
  drawGrass();

  // Wind field
  drawWindVisualization();

  // Emitters + particles
  drawEmitters();
  drawParticles();

  // Subtle vignette at edges
  const vg = ctx.createRadialGradient(W/2, H/2, H * 0.55, W/2, H/2 + 40, H * 0.92);
  vg.addColorStop(0, 'rgba(0,0,0,0)');
  vg.addColorStop(1, 'rgba(15, 23, 42, 0.35)');
  ctx.fillStyle = vg;
  ctx.fillRect(0, 0, W, H);
}

function update() {
  time += 0.016;

  // Update houses flags from wind
  for (const h of houses) {
    const w = getWindAt(h.x + 20, GROUND_Y - h.h * 0.5);
    h.flagSway = h.flagSway * 0.82 + w.vx * 0.7;
  }

  // Update trees sway base (real sway calculated in draw)
  for (const t of trees) {
    const w = getWindAt(t.x, GROUND_Y - t.h * 0.7);
    t.sway = t.sway * 0.86 + w.vx * 0.08;
  }

  // Emit water
  if (emitters.some(e => e.type === 'water')) {
    emitFromHoses();
  }

  updateParticles();

  // Update UI counters
  document.getElementById('part-val').textContent = waterParticles.length + windTracers.length;
  document.getElementById('gw-val').textContent = globalWind.toFixed(1);
}

function loop() {
  update();
  draw();
  requestAnimationFrame(loop);
}
