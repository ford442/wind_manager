import { VOLUME_DOMAIN } from './grid';
import type { CameraMode } from './params';

/** Column-major 4×4 matrices (WGSL `mat4x4f` layout). */
export type Mat4 = Float32Array;

export function mul(a: Mat4, b: Mat4): Mat4 {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r]! * b[c * 4 + k]!;
      o[c * 4 + r] = s;
    }
  }
  return o;
}

/** Perspective with WebGPU clip depth in [0, 1]. */
export function perspective(fovY: number, aspect: number, near: number, far: number): Mat4 {
  const f = 1 / Math.tan(fovY / 2);
  const o = new Float32Array(16);
  o[0] = f / aspect;
  o[5] = f;
  o[10] = far / (near - far);
  o[11] = -1;
  o[14] = (far * near) / (near - far);
  return o;
}

export type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: V3): V3 => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

export function lookAt(eye: V3, target: V3, up: V3 = [0, 1, 0]): Mat4 {
  const z = norm(sub(eye, target));
  const x = norm(cross(up, z));
  const y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
  ]);
}

type Tuple16 = [
  number, number, number, number, number, number, number, number,
  number, number, number, number, number, number, number, number,
];

/** A matrix as a 16-tuple: literal indices are statically in range. */
function elements(m: Mat4): Tuple16 {
  if (m.length !== 16) throw new Error(`expected a 4×4 matrix, got ${m.length} elements`);
  return Array.from(m) as Tuple16;
}

export function invert(m: Mat4): Mat4 {
  const a = elements(m);
  const inv = Array(16).fill(0) as Tuple16;
  inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
  inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
  inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
  inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];
  inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
  inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
  inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
  inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];
  inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
  inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
  inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
  inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];
  inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
  inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
  inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
  inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];
  const det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
  const s = det !== 0 ? 1 / det : 0;
  return new Float32Array(inv.map((v) => v * s));
}

export const EYE_HEIGHT = 1.7;

/**
 * One frame of continuous camera input, whatever device it came from
 * (keyboard, gamepad). Axes are in [-1, 1]; `lookX` / `lookY` are look rates
 * (fraction of {@link LOOK_RATE}), not pixels: mouse and pointer-lock motion go
 * through {@link YardCamera.look} instead, once per event.
 */
export interface CameraInput {
  /** Walk: forward (+) / back. Orbit: pan the target toward the view (+). */
  forward: number;
  /** Walk: strafe right (+). Orbit: pan right (+). */
  strafe: number;
  /** Turn right (+) / look up (+). */
  lookX: number;
  lookY: number;
  /** Orbit: zoom in (+) / out. Walk: unused. */
  zoom: number;
  run: boolean;
}

export const NO_INPUT: Readonly<CameraInput> = { forward: 0, strafe: 0, lookX: 0, lookY: 0, zoom: 0, run: false };

/** Walking and running speed (m/s), and how fast the camera reaches it (s). */
export const WALK_SPEED = 1.6;
export const RUN_SPEED = 4.2;
export const WALK_ACCEL_TAU = 0.12;
/** Look rate at full stick deflection (rad/s). */
export const LOOK_RATE = 2.4;
/** Pointer-lock mouse look (rad per pixel of movement). */
export const MOUSE_LOOK = 0.0022;
/** Radius of the body for collision against solids (m). */
export const BODY_RADIUS = 0.25;
/** The ranges the camera keeps its pose in (radians, metres): input and share links alike. */
export const CAMERA_LIMITS = {
  pitch: [0.03, 1.45],
  walkPitch: [-1.3, 1.3],
  dist: [3, 60],
  x: [-5, VOLUME_DOMAIN.w + 5],
  z: [-5, VOLUME_DOMAIN.d + 5],
} as const satisfies Record<string, readonly [number, number]>;

const within = (v: number, [min, max]: readonly [number, number]) => Math.max(min, Math.min(max, v));

/**
 * Radial dead zone for a stick: inside `dz` reads zero, outside it the
 * magnitude is rescaled to start from zero (no jump at the edge) and clamped
 * to 1, keeping the direction.
 */
export function deadzone(x: number, y: number, dz = 0.15): [number, number] {
  const m = Math.hypot(x, y);
  if (m <= dz || m === 0) return [0, 0];
  const s = Math.min(1, (m - dz) / (1 - dz)) / m;
  return [x * s, y * s];
}

/** Button-like value of a gamepad button (`pressed` or analog `value`). */
interface PadButton { pressed: boolean; value: number }

/**
 * The W3C "standard" gamepad mapping: left stick moves / pans, right stick
 * looks / orbits, triggers zoom (RT in, LT out), left-stick press or LB runs.
 * Stick y axes point down, so they are negated.
 */
export function gamepadInput(axes: readonly number[], buttons: readonly PadButton[]): CameraInput {
  const [mx, my] = deadzone(axes[0] ?? 0, axes[1] ?? 0);
  const [lx, ly] = deadzone(axes[2] ?? 0, axes[3] ?? 0);
  const b = (i: number) => buttons[i]?.value ?? (buttons[i]?.pressed ? 1 : 0);
  const neg = (v: number) => (v === 0 ? 0 : -v);
  return {
    forward: neg(my),
    strafe: mx,
    lookX: lx,
    lookY: neg(ly),
    zoom: b(7) - b(6),
    run: Boolean(buttons[10]?.pressed || buttons[4]?.pressed),
  };
}

/** WASD / arrows move, Q E turn, R F look up/down, Shift runs, +/- zoom (orbit). */
export function keyboardInput(keys: ReadonlySet<string>): CameraInput {
  const k = (...names: string[]) => (names.some((n) => keys.has(n)) ? 1 : 0);
  return {
    forward: k('w', 'arrowup') - k('s', 'arrowdown'),
    strafe: k('d', 'arrowright') - k('a', 'arrowleft'),
    lookX: k('e') - k('q'),
    lookY: k('r') - k('f'),
    zoom: k('=', '+') - k('-', '_'),
    run: keys.has('shift'),
  };
}

/** Sum of two inputs (keyboard + gamepad), each axis clamped to [-1, 1]. */
export function combineInputs(a: CameraInput, b: CameraInput): CameraInput {
  const c = (x: number) => Math.max(-1, Math.min(1, x));
  return {
    forward: c(a.forward + b.forward),
    strafe: c(a.strafe + b.strafe),
    lookX: c(a.lookX + b.lookX),
    lookY: c(a.lookY + b.lookY),
    zoom: c(a.zoom + b.zoom),
    run: a.run || b.run,
  };
}

/**
 * Orbit (around a target in the yard) or first person (walk at eye height,
 * pointer-lock mouse look, WASD / gamepad). Angles in radians; yaw 0 looks
 * along +x, π/2 along +z. Everything here is plain math on numbers, so the
 * page only forwards events and `tests/volume/camera.test.ts` drives the rest.
 */
export class YardCamera {
  mode: CameraMode = 'orbit';
  // From the front of the yard (+z), +x to the right like the side view,
  // framing the default hose and the hero tree.
  target: V3 = [VOLUME_DOMAIN.w * 0.75, 1.0, VOLUME_DOMAIN.d * 0.5];
  yaw = 1.25;
  pitch = 0.36;
  dist = 17;
  walkPos: V3 = [VOLUME_DOMAIN.w * 0.45, EYE_HEIGHT, VOLUME_DOMAIN.d * 0.72];
  walkYaw = -0.25;
  walkPitch = -0.05;
  /** Walk velocity in the ground plane (m/s), eased toward the input. */
  walkVel: [number, number] = [0, 0];
  fovY = (55 * Math.PI) / 180;
  /**
   * Optional collision: true where a body at (x, y, z) would be inside a
   * solid (the page answers from the voxelized mask). Walking slides along
   * the blocked axis instead of entering it.
   */
  blocked: ((x: number, y: number, z: number) => boolean) | null = null;
  /**
   * Optional ground height (m) at (x, z): the drawn terrain surface (the page
   * answers from src/volume/terrain.ts `groundAt`). The walker's eye and body
   * stand on it, the orbit eye stays above it and panning keeps the target's
   * height above it. Without it the ground is y = 0.
   */
  ground: ((x: number, z: number) => number) | null = null;

  groundY(x: number, z: number): number {
    return this.ground?.(x, z) ?? 0;
  }

  eye(): V3 {
    if (this.mode === 'walk') return [...this.walkPos];
    const cp = Math.cos(this.pitch);
    const x = this.target[0] + this.dist * cp * Math.cos(this.yaw);
    const z = this.target[2] + this.dist * cp * Math.sin(this.yaw);
    const y = this.target[1] + this.dist * Math.sin(this.pitch);
    // Never under the ground (a low orbit on rising terrain).
    return [x, Math.max(y, this.groundY(x, z) + ORBIT_CLEARANCE), z];
  }

  forward(): V3 {
    if (this.mode === 'walk') {
      const cp = Math.cos(this.walkPitch);
      return [cp * Math.cos(this.walkYaw), Math.sin(this.walkPitch), cp * Math.sin(this.walkYaw)];
    }
    return norm(sub(this.target, this.eye()));
  }

  viewProj(aspect: number): { viewProj: Mat4; invViewProj: Mat4; eye: V3 } {
    const eye = this.eye();
    const f = this.forward();
    const view = lookAt(eye, [eye[0] + f[0], eye[1] + f[1], eye[2] + f[2]]);
    const proj = perspective(this.fovY, aspect, 0.05, 400);
    const viewProj = mul(proj, view);
    return { viewProj, invViewProj: invert(viewProj), eye };
  }

  /** Pointer drag in pixels (orbit: orbit; walk: look). */
  rotate(dx: number, dy: number): void {
    if (this.mode === 'walk') {
      this.walkYaw += dx * 0.004;
      this.walkPitch = clampPitch(this.walkPitch - dy * 0.004);
    } else {
      this.yaw += dx * 0.005;
      this.pitch = within(this.pitch + dy * 0.005, CAMERA_LIMITS.pitch);
    }
  }

  /** Pointer-lock mouse motion (pixels): first-person look at {@link MOUSE_LOOK} rad/px. */
  look(dx: number, dy: number): void {
    if (this.mode !== 'walk') {
      this.rotate(dx, dy);
      return;
    }
    this.walkYaw += dx * MOUSE_LOOK;
    this.walkPitch = clampPitch(this.walkPitch - dy * MOUSE_LOOK);
  }

  pan(dx: number, dy: number): void {
    if (this.mode === 'walk') return;
    const s = this.dist * 0.0016;
    const right: V3 = [-Math.sin(this.yaw), 0, Math.cos(this.yaw)];
    const fwd: V3 = [Math.cos(this.yaw), 0, Math.sin(this.yaw)];
    this.moveTarget(this.target[0] - (right[0] * dx - fwd[0] * dy) * s, this.target[2] - (right[2] * dx - fwd[2] * dy) * s);
  }

  /** Orbit target to (x, z) in the yard margin, keeping its height above the ground. */
  private moveTarget(x: number, z: number): void {
    const [x0, y0, z0] = this.target;
    const nx = clampX(x);
    const nz = clampZ(z);
    this.target = [nx, y0 + (this.groundY(nx, nz) - this.groundY(x0, z0)), nz];
  }

  zoom(delta: number): void {
    if (this.mode === 'walk') {
      this.move(-delta * 0.01, 0);
      return;
    }
    this.dist = within(this.dist * Math.exp(delta * 0.001), CAMERA_LIMITS.dist);
  }

  /** Walk: forward/back and strafe in metres, staying at eye height inside the yard. */
  move(forward: number, strafe: number): void {
    const fx = Math.cos(this.walkYaw);
    const fz = Math.sin(this.walkYaw);
    this.walkTo(this.walkPos[0] + fx * forward - fz * strafe, this.walkPos[2] + fz * forward + fx * strafe);
  }

  /**
   * Advance continuous input by `dt` seconds. Walk: the ground velocity eases
   * toward walking (or running) speed in the stick's direction with time
   * constant {@link WALK_ACCEL_TAU}, so starts and stops are smooth and the
   * speed does not depend on the frame rate; look rates turn the view.
   * Orbit: the sticks orbit and pan the target, triggers zoom.
   */
  update(input: CameraInput, dt: number): void {
    if (!(dt > 0)) return;
    const turn = LOOK_RATE * dt;
    if (this.mode === 'walk') {
      this.walkYaw += input.lookX * turn;
      this.walkPitch = clampPitch(this.walkPitch + input.lookY * turn);
      let f = input.forward;
      let s = input.strafe;
      const m = Math.hypot(f, s);
      if (m > 1) { f /= m; s /= m; }
      const speed = input.run ? RUN_SPEED : WALK_SPEED;
      const fx = Math.cos(this.walkYaw);
      const fz = Math.sin(this.walkYaw);
      const goal: [number, number] = [(fx * f - fz * s) * speed, (fz * f + fx * s) * speed];
      const k = 1 - Math.exp(-dt / WALK_ACCEL_TAU);
      this.walkVel[0] += (goal[0] - this.walkVel[0]) * k;
      this.walkVel[1] += (goal[1] - this.walkVel[1]) * k;
      if (Math.hypot(this.walkVel[0], this.walkVel[1]) < 1e-4 && m === 0) this.walkVel = [0, 0];
      this.walkTo(this.walkPos[0] + this.walkVel[0] * dt, this.walkPos[2] + this.walkVel[1] * dt);
      return;
    }
    this.yaw += input.lookX * turn;
    this.pitch = within(this.pitch - input.lookY * turn, CAMERA_LIMITS.pitch);
    const pace = this.dist * 0.8 * dt * (input.run ? 2.5 : 1);
    // The view looks along -(cos yaw, sin yaw) in the ground plane; screen right is (sin yaw, -cos yaw).
    const ahead: V3 = [-Math.cos(this.yaw), 0, -Math.sin(this.yaw)];
    const right: V3 = [Math.sin(this.yaw), 0, -Math.cos(this.yaw)];
    this.moveTarget(
      this.target[0] + (right[0] * input.strafe + ahead[0] * input.forward) * pace,
      this.target[2] + (right[2] * input.strafe + ahead[2] * input.forward) * pace,
    );
    if (input.zoom) this.dist = within(this.dist * Math.exp(-input.zoom * 1.5 * dt), CAMERA_LIMITS.dist);
  }

  /**
   * Move the walker to (x, z) inside the yard margin. With `blocked` set, a
   * step into a solid keeps the free axis (slides along walls); a step that
   * is blocked on both axes stays put. The eye is put back at
   * {@link EYE_HEIGHT} above the ground either way.
   */
  private walkTo(x: number, z: number): void {
    const [x0, , z0] = this.walkPos;
    let nx = clampX(x);
    let nz = clampZ(z);
    const hit = (px: number, pz: number) => this.collides(px, pz);
    if (hit(nx, nz)) {
      if (!hit(nx, z0)) nz = z0;
      else if (!hit(x0, nz)) nx = x0;
      else { nx = x0; nz = z0; }
      if (nx === x0) this.walkVel[0] = 0;
      if (nz === z0) this.walkVel[1] = 0;
    }
    this.walkPos = [nx, this.groundY(nx, nz) + EYE_HEIGHT, nz];
  }

  /** Stand the walker on the ground where it is (after the ground changed). */
  standOnGround(): void {
    this.walkPos = [this.walkPos[0], this.groundY(this.walkPos[0], this.walkPos[2]) + EYE_HEIGHT, this.walkPos[2]];
  }

  /** Body (radius BODY_RADIUS, knee and chest above the ground under it) at (x, z) touches a solid. */
  private collides(x: number, z: number): boolean {
    const b = this.blocked;
    if (!b) return false;
    const r = BODY_RADIUS;
    const g = this.groundY(x, z);
    for (const y of [0.4, 1.2]) {
      for (const [dx, dz] of [[0, 0], [r, 0], [-r, 0], [0, r], [0, -r]] as const) {
        if (b(x + dx, g + y, z + dz)) return true;
      }
    }
    return false;
  }

  /**
   * Where a ray first meets the ground (the `ground` surface; y = 0 without
   * one), or null: marched in 5 cm steps to 200 m, then bisected.
   */
  groundHit(ray: { o: V3; d: V3 }): V3 | null {
    if (!this.ground) {
      if (ray.d[1] >= -1e-3) return null;
      const t = -ray.o[1] / ray.d[1];
      return [ray.o[0] + ray.d[0] * t, 0, ray.o[2] + ray.d[2] * t];
    }
    const at = (t: number): V3 => [ray.o[0] + ray.d[0] * t, ray.o[1] + ray.d[1] * t, ray.o[2] + ray.d[2] * t];
    const above = (t: number) => { const p = at(t); return p[1] - this.groundY(p[0], p[2]); };
    if (above(0) <= 0) return null;
    const step = 0.05;
    for (let t = step; t <= 200; t += step) {
      if (above(t) > 0) continue;
      let lo = t - step, hi = t;
      for (let k = 0; k < 30; k++) {
        const mid = (lo + hi) / 2;
        if (above(mid) > 0) lo = mid; else hi = mid;
      }
      return at(hi);
    }
    return null;
  }

  /** World ray through a viewport point (`ndc` in [-1, 1]). */
  ray(ndcX: number, ndcY: number, aspect: number): { o: V3; d: V3 } {
    const { invViewProj, eye } = this.viewProj(aspect);
    const v = [ndcX, ndcY, 1, 1] as const;
    const row = (r: number) => v.reduce((sum, vc, c) => sum + invViewProj[c * 4 + r]! * vc, 0);
    const w = row(3);
    const far: V3 = [row(0) / w, row(1) / w, row(2) / w];
    return { o: eye, d: norm(sub(far, eye)) };
  }
}

/** Least height (m) of the orbit eye above the ground. */
export const ORBIT_CLEARANCE = 0.3;

const clampPitch = (p: number) => within(p, CAMERA_LIMITS.walkPitch);
const clampX = (x: number) => within(x, CAMERA_LIMITS.x);
const clampZ = (z: number) => within(z, CAMERA_LIMITS.z);
