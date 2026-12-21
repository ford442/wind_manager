import { describe, expect, it } from 'vitest';
import {
  EYE_HEIGHT, NO_INPUT, ORBIT_CLEARANCE, RUN_SPEED, WALK_SPEED, YardCamera, combineInputs, deadzone, gamepadInput, invert,
  keyboardInput, lookAt, mul, perspective, type CameraInput, type Mat4,
} from '../../src/volume/camera';
import { VOLUME_DOMAIN } from '../../src/volume/grid';
import { at } from '../helpers';

const identity = (): Mat4 => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

/** Column-major mat4 × (x, y, z, 1) with the perspective divide. */
function project(m: Mat4, x: number, y: number, z: number): [number, number, number] {
  const row = (r: number) => at(m, r) * x + at(m, 4 + r) * y + at(m, 8 + r) * z + at(m, 12 + r);
  const w = row(3);
  return [row(0) / w, row(1) / w, row(2) / w];
}

const expectClose = (actual: ArrayLike<number>, expected: ArrayLike<number>, digits = 5) => {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < expected.length; i++) expect(at(actual, i)).toBeCloseTo(at(expected, i), digits);
};

describe('mul / invert', () => {
  const m = mul(perspective(1, 1.5, 0.1, 100), lookAt([3, 2, 5], [0, 1, 0]));

  it('identity is neutral', () => {
    expectClose(mul(identity(), m), m, 6);
    expectClose(mul(m, identity()), m, 6);
  });

  it('is column-major: translation lands in elements 12..14', () => {
    const t = identity();
    t[12] = 4;
    t[13] = 5;
    t[14] = 6;
    expect(project(mul(t, t), 0, 0, 0)).toEqual([8, 10, 12]);
  });

  it('invert(m) · m = I for a view-projection', () => {
    expectClose(mul(invert(m), m), identity(), 3);
  });

  it('inverts a rigid transform exactly', () => {
    const view = lookAt([1, 2, 3], [4, 2, -1]);
    expectClose(mul(view, invert(view)), identity(), 5);
  });

  it('returns zeros for a singular matrix instead of NaN', () => {
    const inv = invert(new Float32Array(16));
    expect([...inv].every((v) => v === 0)).toBe(true);
  });

  it('rejects a matrix of the wrong size', () => {
    expect(() => invert(new Float32Array(9))).toThrow(/4×4/);
  });
});

describe('perspective (WebGPU depth 0..1)', () => {
  it('maps the near plane to 0 and the far plane to 1', () => {
    const p = perspective(Math.PI / 2, 1, 0.5, 50);
    expect(project(p, 0, 0, -0.5)[2]).toBeCloseTo(0, 5);
    expect(project(p, 0, 0, -50)[2]).toBeCloseTo(1, 5);
  });

  it('puts the edge of the field of view at |y| = 1 and divides x by the aspect', () => {
    const p = perspective(Math.PI / 2, 2, 0.1, 100);
    expect(project(p, 0, 10, -10)[1]).toBeCloseTo(1, 5);
    expect(project(p, 20, 0, -10)[0]).toBeCloseTo(1, 5);
  });
});

describe('lookAt', () => {
  it('sends the eye to the origin and the target onto -z', () => {
    const eye: [number, number, number] = [3, 4, 5];
    const target: [number, number, number] = [3, 4, 0];
    const view = lookAt(eye, target);
    expectClose(project(view, ...eye), [0, 0, 0]);
    expectClose(project(view, ...target), [0, 0, -5]);
  });
});

describe('YardCamera', () => {
  it('orbits at `dist` from the target', () => {
    const cam = new YardCamera();
    const eye = cam.eye();
    const d = Math.hypot(eye[0] - cam.target[0], eye[1] - cam.target[1], eye[2] - cam.target[2]);
    expect(d).toBeCloseTo(cam.dist, 10);
  });

  it('forward() points from the eye at the target in orbit mode', () => {
    const cam = new YardCamera();
    const eye = cam.eye();
    const f = cam.forward();
    expect(Math.hypot(...f)).toBeCloseTo(1, 10);
    for (let a = 0; a < 3; a++) expect(at(eye, a) + at(f, a) * cam.dist).toBeCloseTo(at(cam.target, a), 8);
  });

  it('clamps orbit pitch and zoom distance', () => {
    const cam = new YardCamera();
    cam.rotate(0, 1e6);
    expect(cam.pitch).toBe(1.45);
    cam.rotate(0, -1e6);
    expect(cam.pitch).toBe(0.03);
    cam.zoom(1e9);
    expect(cam.dist).toBe(60);
    cam.zoom(-1e9);
    expect(cam.dist).toBe(3);
  });

  it('keeps the orbit target near the yard when panning', () => {
    const cam = new YardCamera();
    for (let i = 0; i < 200; i++) cam.pan(1e5, 1e5);
    expect(cam.target[0]).toBeGreaterThanOrEqual(-5);
    expect(cam.target[0]).toBeLessThanOrEqual(VOLUME_DOMAIN.w + 5);
    expect(cam.target[2]).toBeGreaterThanOrEqual(-5);
    expect(cam.target[2]).toBeLessThanOrEqual(VOLUME_DOMAIN.d + 5);
  });

  it('walks at eye height, inside the yard margin, and clamps look pitch', () => {
    const cam = new YardCamera();
    cam.mode = 'walk';
    cam.walkPos[1] = 99;
    cam.move(1e6, 1e6);
    expect(cam.walkPos[1]).toBe(EYE_HEIGHT);
    expect(Math.abs(cam.walkPos[0])).toBeLessThanOrEqual(VOLUME_DOMAIN.w + 5);
    expect(Math.abs(cam.walkPos[2])).toBeLessThanOrEqual(VOLUME_DOMAIN.d + 5);
    cam.rotate(0, -1e6);
    expect(cam.walkPitch).toBe(1.3);
    // Pan is orbit-only.
    const before = [...cam.target];
    cam.pan(10, 10);
    expect([...cam.target]).toEqual(before);
  });

  it('shoots the centre ray along forward() from the eye', () => {
    const cam = new YardCamera();
    const { o, d } = cam.ray(0, 0, 16 / 9);
    expectClose(o, cam.eye(), 6);
    expectClose(d, cam.forward(), 4);
  });

  it('shoots off-centre rays to the matching side of the view', () => {
    const cam = new YardCamera();
    const centre = cam.ray(0, 0, 1).d;
    const right = cam.ray(0.5, 0, 1).d;
    const up = cam.ray(0, 0.5, 1).d;
    // A ray to the right of centre turns away from forward() but stays unit length.
    expect(Math.hypot(...right)).toBeCloseTo(1, 5);
    expect(right[0] * centre[0] + right[1] * centre[1] + right[2] * centre[2]).toBeLessThan(0.999);
    expect(up[1]).toBeGreaterThan(centre[1]);
  });

  it('viewProj maps the target to the screen centre', () => {
    const cam = new YardCamera();
    const { viewProj } = cam.viewProj(1.6);
    const [x, y, z] = project(viewProj, ...cam.target);
    expect(x).toBeCloseTo(0, 4);
    expect(y).toBeCloseTo(0, 4);
    expect(z).toBeGreaterThan(0);
    expect(z).toBeLessThan(1);
  });
});

const input = (patch: Partial<CameraInput>): CameraInput => ({ ...NO_INPUT, ...patch });
const pad = (value = 0) => ({ pressed: value > 0.5, value });

describe('deadzone', () => {
  it('reads zero inside the dead zone and keeps the direction outside it', () => {
    expect(deadzone(0.1, 0.05)).toEqual([0, 0]);
    const [x, y] = deadzone(0.6, 0.8);
    expect(Math.hypot(x, y)).toBeCloseTo(1, 10);
    expect(y / x).toBeCloseTo(0.8 / 0.6, 10);
  });

  it('starts from zero at the edge (no jump) and clamps beyond the unit circle', () => {
    const [x] = deadzone(0.1500001, 0, 0.15);
    expect(x).toBeLessThan(1e-5);
    const [a, b] = deadzone(1, 1);
    expect(Math.hypot(a, b)).toBeCloseTo(1, 10);
  });
});

describe('gamepadInput (standard mapping)', () => {
  it('maps the left stick to movement (y down = back) and the right stick to look', () => {
    const i = gamepadInput([0, -1, 1, 0], []);
    expect(i.forward).toBeCloseTo(1, 10);
    expect(i.strafe).toBe(0);
    expect(i.lookX).toBeCloseTo(1, 10);
    expect(i.lookY).toBe(0);
  });

  it('ignores resting stick noise and zooms with the triggers', () => {
    const buttons = Array.from({ length: 17 }, () => pad());
    buttons[7] = pad(0.75);
    const i = gamepadInput([0.05, -0.04, 0.02, 0.1], buttons);
    expect([i.forward, i.strafe, i.lookX, i.lookY]).toEqual([0, 0, 0, 0]);
    expect(i.zoom).toBeCloseTo(0.75, 10);
    buttons[10] = pad(1);
    expect(gamepadInput([], buttons).run).toBe(true);
  });
});

describe('keyboardInput / combineInputs', () => {
  it('maps WASD and Shift', () => {
    const i = keyboardInput(new Set(['w', 'a', 'shift']));
    expect(i).toMatchObject({ forward: 1, strafe: -1, run: true });
    expect(keyboardInput(new Set(['s', 'd']))).toMatchObject({ forward: -1, strafe: 1, run: false });
  });

  it('adds devices and clamps each axis', () => {
    const c = combineInputs(input({ forward: 1, lookX: 0.5 }), input({ forward: 1, lookX: 0.25, run: true }));
    expect(c.forward).toBe(1);
    expect(c.lookX).toBeCloseTo(0.75, 10);
    expect(c.run).toBe(true);
  });
});

describe('YardCamera.update (first person)', () => {
  const walker = () => {
    const cam = new YardCamera();
    cam.mode = 'walk';
    cam.walkPos = [10, EYE_HEIGHT, 8];
    cam.walkYaw = 0; // looking along +x
    return cam;
  };

  it('eases toward walking speed and then walks at it, independent of the frame rate', () => {
    const run = (dt: number) => {
      const cam = walker();
      for (let t = 0; t < 2 - 1e-9; t += dt) cam.update(input({ forward: 1 }), dt);
      return cam;
    };
    const a = run(1 / 30);
    const b = run(1 / 144);
    expect(Math.hypot(...a.walkVel)).toBeCloseTo(WALK_SPEED, 3);
    expect(a.walkVel[1]).toBeCloseTo(0, 10);
    // 2 s at walking speed less the ease-in (≈ τ · v): within a few cm at any frame rate.
    expect(a.walkPos[0] - 10).toBeCloseTo(b.walkPos[0] - 10, 1);
    expect(a.walkPos[0] - 10).toBeGreaterThan(2 * WALK_SPEED - 0.25);
    expect(a.walkPos[1]).toBe(EYE_HEIGHT);
  });

  it('runs faster, strafes to the right of the view, and does not go faster on a diagonal', () => {
    const cam = walker();
    for (let i = 0; i < 120; i++) cam.update(input({ forward: 1, run: true }), 1 / 60);
    expect(Math.hypot(...cam.walkVel)).toBeCloseTo(RUN_SPEED, 2);

    const s = walker();
    for (let i = 0; i < 120; i++) s.update(input({ strafe: 1 }), 1 / 60);
    // Looking along +x, right is +z.
    expect(s.walkVel[1]).toBeCloseTo(WALK_SPEED, 2);

    const d = walker();
    for (let i = 0; i < 120; i++) d.update(input({ forward: 1, strafe: 1 }), 1 / 60);
    expect(Math.hypot(...d.walkVel)).toBeCloseTo(WALK_SPEED, 2);
  });

  it('comes to rest when the input stops', () => {
    const cam = walker();
    for (let i = 0; i < 60; i++) cam.update(input({ forward: 1 }), 1 / 60);
    for (let i = 0; i < 240; i++) cam.update(NO_INPUT, 1 / 60);
    expect(cam.walkVel).toEqual([0, 0]);
  });

  it('turns at the look rate and clamps pitch', () => {
    const cam = walker();
    cam.update(input({ lookX: 1 }), 0.5);
    expect(cam.walkYaw).toBeCloseTo(1.2, 10);
    for (let i = 0; i < 100; i++) cam.update(input({ lookY: 1 }), 0.1);
    expect(cam.walkPitch).toBe(1.3);
  });

  it('pointer-lock look turns by pixels, independent of dt', () => {
    const cam = walker();
    cam.look(100, -50);
    expect(cam.walkYaw).toBeCloseTo(0.22, 10);
    expect(cam.walkPitch).toBeCloseTo(-0.05 + 0.11, 10);
  });

  it('slides along a wall instead of walking into it', () => {
    const cam = walker();
    // A wall at x ≥ 11 (any height).
    cam.blocked = (x) => x >= 11;
    for (let i = 0; i < 600; i++) cam.update(input({ forward: 1, strafe: 1 }), 1 / 60);
    expect(cam.walkPos[0]).toBeLessThan(11 - 0.2);
    expect(cam.walkPos[2]).toBeGreaterThan(8 + 3);
  });

  it('ignores a zero or negative dt', () => {
    const cam = walker();
    cam.update(input({ forward: 1, lookX: 1 }), 0);
    cam.update(input({ forward: 1, lookX: 1 }), -1);
    expect(cam.walkPos).toEqual([10, EYE_HEIGHT, 8]);
    expect(cam.walkYaw).toBe(0);
  });
});

describe('YardCamera.update (orbit)', () => {
  it('pans the target toward the view and to its right', () => {
    const cam = new YardCamera();
    cam.yaw = Math.PI / 2; // eye at +z of the target, looking along -z; right is +x
    const t0 = [...cam.target];
    cam.update(input({ forward: 1 }), 0.1);
    expect(cam.target[2]).toBeLessThan(t0[2]!);
    expect(cam.target[0]).toBeCloseTo(t0[0]!, 8);
    const t1 = [...cam.target];
    cam.update(input({ strafe: 1 }), 0.1);
    expect(cam.target[0]).toBeGreaterThan(t1[0]!);
  });

  it('zooms with the triggers within the distance limits', () => {
    const cam = new YardCamera();
    const d0 = cam.dist;
    cam.update(input({ zoom: 1 }), 0.2);
    expect(cam.dist).toBeLessThan(d0);
    for (let i = 0; i < 100; i++) cam.update(input({ zoom: -1 }), 0.5);
    expect(cam.dist).toBe(60);
  });
});

describe('YardCamera on terrain', () => {
  // A ramp rising 0.25 m per metre toward +x, level below x = 4 and above x = 20.
  const ramp = (x: number) => 0.25 * Math.max(0, Math.min(16, x - 4));

  it('walks uphill with the eye at EYE_HEIGHT above the ground', () => {
    const cam = new YardCamera();
    cam.ground = (x) => ramp(x);
    cam.mode = 'walk';
    cam.walkPos = [2, EYE_HEIGHT, 8];
    cam.walkYaw = 0;
    for (let i = 0; i < 600; i++) {
      cam.update(input({ forward: 1 }), 1 / 60);
      expect(cam.walkPos[1]).toBeCloseTo(ramp(cam.walkPos[0]) + EYE_HEIGHT, 10);
    }
    expect(cam.walkPos[0]).toBeGreaterThan(10);
  });

  it('stands on the ground where it is after the ground changes', () => {
    const cam = new YardCamera();
    cam.mode = 'walk';
    cam.walkPos = [12, EYE_HEIGHT, 8];
    cam.ground = (x) => ramp(x);
    cam.standOnGround();
    expect(cam.walkPos).toEqual([12, ramp(12) + EYE_HEIGHT, 8]);
  });

  it('tests collision at knee and chest height above the ground, not above y = 0', () => {
    const cam = new YardCamera();
    cam.ground = (x) => ramp(x);
    cam.mode = 'walk';
    cam.walkPos = [9, ramp(9) + EYE_HEIGHT, 8];
    cam.walkYaw = 0;
    // Solid only below the ground surface (the staircase under the drawn ramp): never blocks.
    cam.blocked = (x, y) => y < ramp(x) - 0.01;
    for (let i = 0; i < 120; i++) cam.update(input({ forward: 1 }), 1 / 60);
    expect(cam.walkPos[0]).toBeGreaterThan(10);
    // A wall standing on the ramp at x ≥ 15, 1 m tall from its foot: blocks the knee.
    cam.blocked = (x, y) => x >= 15 && y < ramp(15) + 1;
    for (let i = 0; i < 600; i++) cam.update(input({ forward: 1 }), 1 / 60);
    expect(cam.walkPos[0]).toBeLessThan(15);
    expect(cam.walkPos[0]).toBeGreaterThan(14.5);
  });

  it('keeps the orbit eye above the ground and the target\'s height above it while panning', () => {
    const cam = new YardCamera();
    cam.ground = (x) => 3 * ramp(x);
    cam.target = [2, 1, 8];
    cam.yaw = 0; // eye toward +x, up the ramp
    cam.pitch = 0.03;
    cam.dist = 30;
    const eye = cam.eye();
    expect(eye[1]).toBeCloseTo(3 * ramp(eye[0]) + ORBIT_CLEARANCE, 10);
    cam.yaw = Math.PI / 2;
    for (let i = 0; i < 60; i++) cam.update(input({ strafe: 1 }), 1 / 30); // right is +x
    expect(cam.target[0]).toBeGreaterThan(5);
    expect(cam.target[1] - 3 * ramp(cam.target[0])).toBeCloseTo(1, 8);
  });

  it('finds where a ray meets the ground', () => {
    const cam = new YardCamera();
    const flat = cam.groundHit({ o: [0, 2, 0], d: [Math.SQRT1_2, -Math.SQRT1_2, 0] });
    expect(flat).toEqual([2, 0, 0]);
    cam.ground = (x) => ramp(x);
    // Down a 45° ray from (0, 6) toward +x: 6 − x = 0.25 (x − 4) at x = 5.6.
    const hit = cam.groundHit({ o: [0, 6, 3], d: [Math.SQRT1_2, -Math.SQRT1_2, 0] })!;
    expect(hit[0]).toBeCloseTo(5.6, 5);
    expect(hit[1]).toBeCloseTo(ramp(5.6), 5);
    expect(hit[2]).toBe(3);
    // A ray starting under the ground or going up misses.
    expect(cam.groundHit({ o: [10, 0, 3], d: [0, -1, 0] })).toBeNull();
    expect(cam.groundHit({ o: [10, 9, 3], d: [0, 1, 0] })).toBeNull();
  });
});
