import { describe, expect, it } from 'vitest';
import { EYE_HEIGHT, YardCamera, invert, lookAt, mul, perspective, type Mat4 } from '../../src/volume/camera';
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
