import { describe, expect, it } from 'vitest';
import { toBase64Url } from '../../src/sim/base64url';
import { MAX_REPLAY_EVENTS } from '../../src/sim/replay';
import { YardCamera } from '../../src/volume/camera';
import {
  MAX_EMITTERS, VOLUME_PRESETS, airEmitter, defaultVolumeParams, waterEmitter, type VolumeParams,
} from '../../src/volume/params';
import {
  MAX_YARD_FILE, MAX_YARD_JSON, YARD_HASH_PREFIX, applyCameraPose, applyYardState, cameraPose, decodeYardHash, encodeYardHash,
  importYardJson, parseYardState, replayAdjustments, serializeYard, yardJson, type SavedYard,
} from '../../src/volume/state';
import { EXAMPLE_SCENES } from '../../src/scene/defaults';
import { normalizeObject, type ModelObject } from '../../src/scene/objects';
import { applyVolumeTier } from '../../src/volume/tiers';

const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T;

function ok(raw: unknown): { state: SavedYard; adjusted: string[] } {
  const r = parseYardState(raw);
  if ('error' in r) throw new Error(r.error);
  return r;
}

/** A setup that differs from the defaults in every group of the codec. */
function busySetup(): { p: VolumeParams; camera: YardCamera } {
  const p = defaultVolumeParams();
  const camera = new YardCamera();
  Object.assign(p, {
    seed: 1234, gridId: 'slab', terrain: 'hill', terrainRise: 2.25, tAmb: 24.5, rhAmb: 61, windSpeed: 3.2,
    windFromDeg: 360, latentOn: false, solidObstacles: false, sunElevationDeg: 7, sunAzimuthDeg: -135,
    exposureEv: -0.4, bloom: 0.12, mistGain: 2.5, hazeGain: 0.3, volumeContrast: 4.25, sideZ: 3.75,
    dustThreshold: 1.15, showVolume: false, showThermal: true, showDust: true, viewMode: 'yard',
    sideField: 'speed', quality: 'high', tonemap: 'aces',
  } satisfies Partial<VolumeParams>);
  p.emitters = [
    waterEmitter(5.5, 4.25, { speed: 11.5, dist: 'lognormal', dScaleUm: 150, dShape: 1.6 }),
    airEmitter(9, 12, { angleDeg: 88, azimuthDeg: -90 }),
  ];
  camera.mode = 'walk';
  p.cameraMode = 'walk';
  camera.target = [3.5, 1.25, 6];
  camera.yaw = -2.5;
  camera.pitch = 0.6;
  camera.dist = 22;
  camera.walkPos = [-1.5, 1.7, 14.25];
  camera.walkYaw = 1.2;
  camera.walkPitch = -0.3;
  return { p, camera };
}

describe('yard state round trip', () => {
  it('restores setup and camera through a link', () => {
    const { p, camera } = busySetup();
    const saved = serializeYard(p, camera);
    const hash = encodeYardHash(saved);
    expect(hash.startsWith(YARD_HASH_PREFIX)).toBe(true);
    const parsed = decodeYardHash(hash);
    if ('error' in parsed) throw new Error(parsed.error);
    expect(parsed.adjusted).toEqual([]);
    expect(parsed.state).toEqual(saved);

    const q = defaultVolumeParams();
    const cam = new YardCamera();
    expect(applyYardState(q, parsed.state)).toEqual([]);
    applyCameraPose(cam, q, parsed.state.camera);
    expect(serializeYard(q, cam)).toEqual(saved);
    expect(cameraPose(cam)).toEqual(cameraPose(camera));
    expect(q.cameraMode).toBe('walk');
  });

  it('round trips through indented JSON', () => {
    const { p, camera } = busySetup();
    const saved = serializeYard(p, camera);
    const parsed = importYardJson(yardJson(saved, true));
    if ('error' in parsed) throw new Error(parsed.error);
    expect(parsed).toEqual({ state: saved, adjusted: [] });
  });

  // Every value the page itself can produce has to survive the codec unchanged,
  // or a replay would drift from the run it recorded.
  it.each(VOLUME_PRESETS.map((pr) => [pr.id, pr] as const))('keeps preset %s as it is', (_id, preset) => {
    const p = defaultVolumeParams();
    preset.apply(p);
    const saved = serializeYard(p, new YardCamera());
    const parsed = ok(clone(saved));
    expect(parsed.adjusted).toEqual([]);
    expect(parsed.state).toEqual(saved);
  });

  it('keeps the device tier and its droplet pool', () => {
    const p = defaultVolumeParams();
    applyVolumeTier(p, 'high');
    p.gridId = 'fine';
    const saved = serializeYard(p, new YardCamera());
    const q = defaultVolumeParams();
    applyVolumeTier(q, 'low');
    const adjusted = applyYardState(q, saved);
    expect(q.tier).toBe('low');
    expect(q.maxDroplets).toBeLessThan(p.maxDroplets);
    expect(q.gridId).toBe('coarse');
    expect(adjusted).toEqual(['Grid fine replaced by coarse on this device (low tier)']);
  });

  it('keeps a grid the reading device offers', () => {
    const p = defaultVolumeParams();
    applyVolumeTier(p, 'low');
    const saved = serializeYard(p, new YardCamera());
    const q = defaultVolumeParams();
    applyVolumeTier(q, 'high');
    expect(applyYardState(q, saved)).toEqual([]);
    expect(q.gridId).toBe('coarse');
  });

  it('reuses the source objects a later state names again', () => {
    const p = defaultVolumeParams();
    p.emitters = [waterEmitter(5, 5), airEmitter(8, 8)];
    const before = [...p.emitters];
    const saved = serializeYard(p, new YardCamera());
    saved.emitters[1]!.speed = 4;
    applyYardState(p, saved);
    expect(p.emitters[0]).toBe(before[0]);
    expect(p.emitters[1]).toBe(before[1]);
    expect(before[1]!.speed).toBe(4);
    applyYardState(p, { ...saved, emitters: [saved.emitters[1]!] });
    expect(p.emitters).toEqual([before[1]]);
    expect(p.emitters[0]).toBe(before[1]);
  });
});

describe('the scene in a yard state', () => {
  const model: ModelObject = {
    kind: 'model', x: 10, z: 6, yaw: 45, model: '1z-0123456789abcdef', name: 'shed.glb', scale: 0.25, size: [4, 2, 3], solid: [0, 2],
  };

  it('is restored exactly through a link and through JSON', () => {
    for (const scene of [null, [], [model].map(normalizeObject), ...EXAMPLE_SCENES.map((s) => s.yard.map(normalizeObject))]) {
      const p = defaultVolumeParams();
      p.scene = scene;
      const saved = serializeYard(p, new YardCamera());
      for (const parsed of [decodeYardHash(encodeYardHash(saved)), importYardJson(yardJson(saved, true))]) {
        if ('error' in parsed) throw new Error(parsed.error);
        expect(parsed.adjusted).toEqual([]);
        const q = defaultVolumeParams();
        q.scene = [normalizeObject(model)];
        applyYardState(q, parsed.state);
        expect(q.scene).toEqual(scene);
      }
    }
  });

  it('is the default scene in a link from before there were scenes', () => {
    const { scene: _scene, ...old } = serializeYard(defaultVolumeParams(), new YardCamera());
    const { state, adjusted } = ok(clone(old));
    expect(adjusted).toEqual([]);
    expect(state.scene).toBeNull();
    const p = defaultVolumeParams();
    p.scene = [];
    applyYardState(p, state);
    expect(p.scene).toBeNull();
  });

  it('keeps the list a page already has when it is the same scene, so nothing is rebuilt', () => {
    const p = defaultVolumeParams();
    p.scene = EXAMPLE_SCENES[1]!.yard.map(normalizeObject);
    const list = p.scene;
    applyYardState(p, ok(clone(serializeYard(p, new YardCamera()))).state);
    expect(p.scene).toBe(list);
  });

  it('says what was dropped, and passes a file\'s models on unread', () => {
    const { state, adjusted } = ok({ app: 'yard', v: 1, scene: [{ kind: 'castle' }, model], models: [{ id: 'x' }] });
    expect(state.scene).toEqual([normalizeObject(model)]);
    expect(adjusted).toEqual(['1 scene object(s) could not be read and were left out']);
    expect(state.models).toEqual([{ id: 'x' }]);
    // Never in what the page makes itself.
    expect(serializeYard(defaultVolumeParams(), new YardCamera())).not.toHaveProperty('models');
  });

  it('has room in a file, not in a link, for models', () => {
    const big = `{"app":"yard","v":1,"seed":7,"pad":"${'x'.repeat(MAX_YARD_JSON)}"}`;
    expect(importYardJson(big)).toHaveProperty('error');
    expect(importYardJson(big, MAX_YARD_FILE)).toMatchObject({ state: { seed: 7 } });
  });
});

describe('untrusted yard input', () => {
  it.each([
    ['text that is not JSON', '{oops', 'Invalid JSON syntax'],
    ['a number', '7', 'Invalid JSON: expected an object'],
    ['an array', '[]', 'Invalid JSON: expected an object'],
    ['another object', '{"hello":1}', 'Not a yard configuration.'],
    ['a slice configuration', '{"v":2,"emitters":[]}', 'This is a configuration of the physics sim (the 2D slice): open it there.'],
    ['a newer version', '{"app":"yard","v":2}', 'Unsupported yard state version 2 (expected 1)'],
  ])('rejects %s', (_what, json, error) => {
    expect(importYardJson(json)).toEqual({ error });
  });

  it('rejects oversized text and links', () => {
    expect(importYardJson(' '.repeat(MAX_YARD_JSON + 1))).toEqual({ error: 'Configuration too large' });
    expect(decodeYardHash(YARD_HASH_PREFIX + 'A'.repeat(2 * MAX_YARD_JSON))).toEqual({ error: 'Link too long' });
  });

  it('rejects links that do not decode', () => {
    expect(decodeYardHash('#s=abc')).toEqual({ error: 'No yard share hash in URL' });
    expect(decodeYardHash(`${YARD_HASH_PREFIX}%%%`)).toEqual({ error: 'Could not decode the URL hash' });
    expect(decodeYardHash(YARD_HASH_PREFIX + toBase64Url('{oops'))).toEqual({ error: 'Invalid JSON syntax' });
  });

  it('fills a bare configuration with defaults and no complaints', () => {
    const { state, adjusted } = ok({ app: 'yard', v: 1 });
    expect(adjusted).toEqual([]);
    const d = defaultVolumeParams();
    expect(state.gridId).toBe(d.gridId);
    expect(state.tAmb).toBe(d.tAmb);
    expect(state.emitters).toEqual([]);
    expect(state.camera).toEqual(cameraPose(new YardCamera()));
    expect(state.replay).toBeUndefined();
  });

  it('clamps every number and reports each one', () => {
    const { state, adjusted } = ok({
      app: 'yard', v: 1, seed: -1.5, terrainRise: 99, tAmb: 4000, rhAmb: -3, windSpeed: 1e9, sunElevationDeg: 400,
      bloom: -1, mistGain: 1e308, sideZ: -7,
      emitters: [{ type: 'water', x: 1e9, y: -4, rate: 1e12, speed: 1e6, size: 50, angleDeg: -10, spreadDeg: 400, azimuthDeg: 540 }],
      camera: { mode: 'walk', dist: 1e9, pitch: -9, walkPitch: 9, walkPos: [1e9, 1e9, -1e9], target: [0, 0, 0], yaw: 1e300 },
    });
    expect(state.terrainRise).toBe(3);
    expect(state.tAmb).toBe(45);
    expect(state.rhAmb).toBe(5);
    expect(state.windSpeed).toBe(10);
    expect(state.sunElevationDeg).toBe(80);
    expect(state.bloom).toBe(0);
    expect(state.mistGain).toBe(5);
    expect(state.sideZ).toBe(0);
    const em = state.emitters[0]!;
    expect(em).toMatchObject({ x: 31.6, y: 0.1, rate: 150000, speed: 30, size: 1.5, angleDeg: 0, spreadDeg: 60, azimuthDeg: -180 });
    expect(state.camera).toMatchObject({ dist: 60, pitch: 0.03, walkPitch: 1.3, walkPos: [37, 12, -5], yaw: 1e4 });
    expect(adjusted.length).toBeGreaterThan(5);
    // The list is capped; the rest is counted.
    expect(adjusted.length).toBeLessThanOrEqual(13);
    expect(adjusted.at(-1)).toMatch(/^…and \d+ more adjustment/);
  });

  it('replaces values of the wrong type', () => {
    const { state, adjusted } = ok({
      app: 'yard', v: 1, gridId: 'huge', terrain: 7, tAmb: 'hot', latentOn: 'yes', showDust: 1, viewMode: '__proto__',
      camera: 'here', emitters: {},
    });
    const d = defaultVolumeParams();
    expect(state).toMatchObject({ gridId: d.gridId, terrain: d.terrain, tAmb: d.tAmb, latentOn: true, showDust: false, viewMode: d.viewMode });
    expect(adjusted).toEqual(expect.arrayContaining([
      `Unknown grid; using ${d.gridId}`,
      'Ambient temperature was invalid; using the default',
      'The camera pose was invalid; using the default',
      'Sources were not a list; none loaded',
    ]));
  });

  it('caps the source list and drops what is not a source', () => {
    const many = Array.from({ length: 1000 }, () => ({ type: 'water', x: 3, z: 3 }));
    const capped = ok({ app: 'yard', v: 1, emitters: many });
    expect(capped.state.emitters).toHaveLength(MAX_EMITTERS);
    expect(capped.adjusted[0]).toBe(`Dropped ${1000 - MAX_EMITTERS} source(s) (at most ${MAX_EMITTERS})`);
    expect(new Set(capped.state.emitters.map((e) => e.id)).size).toBe(MAX_EMITTERS);

    const junk = ok({ app: 'yard', v: 1, emitters: [null, { type: 'laser' }, { type: 'air', id: 5 }, { type: 'air', id: 5 }] });
    expect(junk.state.emitters.map((e) => e.id)).toEqual([5, 1]);
    expect(junk.adjusted).toEqual(['Source 1 was not a hose or a fan; dropped', 'Source 2 was not a hose or a fan; dropped']);
  });

  it('carries the slice, its place in the yard and the colour ranges', () => {
    const p = defaultVolumeParams();
    Object.assign(p, { sideAxis: 'x', sideX: 7.25, sideField: 'vorticity', sliceInScene: true } satisfies Partial<VolumeParams>);
    p.scales.vorticity = { mode: 'typed', lo: -4, hi: 6 };
    p.scales.temp = { mode: 'fixed', lo: -3, hi: 3 };
    const parsed = decodeYardHash(encodeYardHash(serializeYard(p, new YardCamera())));
    if ('error' in parsed) throw new Error(parsed.error);
    expect(parsed.state.scales).toEqual({ vorticity: { mode: 'typed', lo: -4, hi: 6 } });

    const q = defaultVolumeParams();
    q.scales.pressure = { mode: 'auto', lo: -10, hi: 10 };
    const ranges = q.scales;
    applyYardState(q, parsed.state);
    expect(q).toMatchObject({ sideAxis: 'x', sideX: 7.25, sideField: 'vorticity', sliceInScene: true });
    // In place: the page's legend and control hold this object.
    expect(q.scales).toBe(ranges);
    expect(q.scales).toEqual({ vorticity: { mode: 'typed', lo: -4, hi: 6 } });
    // A link saved before has the z slice through the yard and the fixed ranges.
    const old = ok({ app: 'yard', v: 1, sideZ: 5, sideField: 'speed' });
    expect(old.adjusted).toEqual([]);
    expect(old.state).toMatchObject({ sideAxis: 'z', sliceInScene: false, sideZ: 5, sideField: 'speed' });
    expect(old.state).not.toHaveProperty('scales');
  });

  it('keeps only its own keys', () => {
    const { state } = ok(JSON.parse(
      '{"app":"yard","v":1,"maxDroplets":1e12,"substeps":9999,"__proto__":{"polluted":true},"emitters":[{"type":"water","extra":1}]}',
    ));
    expect(state).not.toHaveProperty('maxDroplets');
    expect(state).not.toHaveProperty('polluted');
    expect(state.emitters[0]).not.toHaveProperty('extra');
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
    const p = defaultVolumeParams();
    const pool = p.maxDroplets;
    applyYardState(p, state);
    expect(p.maxDroplets).toBe(pool);
  });

  it('caps a replay log and reports what playing it will change', () => {
    const events = [
      { f: 1, set: { tAmb: 500, __proto__x: 1, gridId: 'huge' } },
      { f: 2, set: { emitters: Array.from({ length: 100 }, () => ({ type: 'water' })) } },
      ...Array.from({ length: 5000 }, (_, i) => ({ f: i + 3, burst: 1 })),
    ];
    const { state } = ok({ app: 'yard', v: 1, replay: { frames: 6000, events } });
    expect(state.replay!.events).toHaveLength(MAX_REPLAY_EVENTS);
    expect(replayAdjustments(state)).toEqual([
      'Replay: Ambient temperature capped at 45 °C',
      `Replay: Dropped ${100 - MAX_EMITTERS} source(s) (at most ${MAX_EMITTERS})`,
    ]);
  });
});
