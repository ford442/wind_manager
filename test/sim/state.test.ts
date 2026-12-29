import { describe, expect, it } from 'vitest';
import { MAX_EMITTERS, createEmitter } from '../../src/sim/emitters';
import { EXAMPLE_SCENES } from '../../src/scene/defaults';
import { normalizeObject } from '../../src/scene/objects';
import { defaultParams } from '../../src/sim/params';
import {
  STATE_VERSION,
  applySavedState,
  decodeStateHash,
  encodeStateHash,
  exportStateJson,
  importStateJson,
  parseSavedState,
  serializeState,
} from '../../src/sim/state';

/** Params that differ from the defaults in every kind of field. */
function customParams() {
  const p = defaultParams();
  p.tAmb = 21.5;
  p.rhAmb = 64;
  p.latentOn = false;
  p.solidObstacles = false;
  p.showClouds = false;
  p.grassStiffness = 0.4;
  p.emitters = [
    createEmitter('water', 6, 0.5, { angleDeg: -12, rate: 4200 }),
    createEmitter('air', 20, 1.5, { speed: 14 }),
  ];
  p.selectedEmitterId = p.emitters[1]?.id ?? null;
  return p;
}

describe('state JSON', () => {
  it('round-trips through export/import', () => {
    const p = customParams();
    const parsed = importStateJson(exportStateJson(p));
    expect(parsed).toEqual({ state: serializeState(p) });
  });

  it('serializes the selected emitter by index, not id', () => {
    expect(serializeState(customParams()).selectedEmitter).toBe(1);
  });

  it('rejects invalid syntax, non-objects and other versions', () => {
    expect(importStateJson('{nope')).toEqual({ error: 'Invalid JSON syntax' });
    expect(importStateJson('null')).toHaveProperty('error');
    expect(importStateJson('3')).toHaveProperty('error');
    const wrong = importStateJson(JSON.stringify({ v: STATE_VERSION + 1 }));
    expect(wrong).toHaveProperty('error');
    expect((wrong as { error: string }).error).toContain('Unsupported state version');
  });

  it('fills missing and mistyped fields from the defaults', () => {
    const defs = defaultParams();
    const parsed = parseSavedState({ v: STATE_VERSION, tAmb: 'hot', rhAmb: Number.NaN, latentOn: 1 });
    if (!('state' in parsed)) throw new Error(parsed.error);
    expect(parsed.state.tAmb).toBe(defs.tAmb);
    expect(parsed.state.rhAmb).toBe(defs.rhAmb);
    expect(parsed.state.latentOn).toBe(defs.latentOn);
    // Links made before obstacles existed default to obstacles on.
    expect(parsed.state.solidObstacles).toBe(true);
    expect(parsed.state.emitters).toEqual([]);
  });

  it('drops emitters of unknown type and fills emitter defaults by type', () => {
    const parsed = parseSavedState({
      v: STATE_VERSION,
      emitters: [{ type: 'steam' }, 7, null, { type: 'air', x: 3 }],
    });
    if (!('state' in parsed)) throw new Error(parsed.error);
    expect(parsed.state.emitters).toHaveLength(1);
    expect(parsed.state.emitters[0]).toMatchObject({ type: 'air', x: 3, y: 0, spreadDeg: 22, speed: 9, rate: 5000 });
  });
});

describe('ambient wind in saved states', () => {
  it('loads a link saved before the wind existed as calm, even over a windy scene', () => {
    const old = serializeState(defaultParams()) as unknown as Record<string, unknown>;
    const { windSpeed: _s, windFromDeg: _d, ...before } = old;
    const parsed = parseSavedState(before);
    if (!('state' in parsed)) throw new Error(parsed.error);
    const target = { ...defaultParams(), windSpeed: 6, windFromDeg: 45 };
    applySavedState(target, parsed.state);
    expect([target.windSpeed, target.windFromDeg]).toEqual([0, 270]);
  });

  it('round-trips the wind through JSON and the URL hash', () => {
    const p = { ...customParams(), windSpeed: 3.4, windFromDeg: 135 };
    for (const r of [importStateJson(exportStateJson(p)), decodeStateHash(encodeStateHash(p))]) {
      if (!('state' in r)) throw new Error(r.error);
      expect([r.state.windSpeed, r.state.windFromDeg]).toEqual([3.4, 135]);
    }
  });
});

describe('soil column in saved states', () => {
  it('decodes a link saved before the soil column existed with the column off', () => {
    const old = serializeState(defaultParams()) as unknown as Record<string, unknown>;
    // A v2 state from before the soil keys: the same object without them.
    const { soilColumn: _c, soilMoisture: _m, ...before } = old;
    const parsed = parseSavedState({ ...before, surfaceEnergy: true });
    if (!('state' in parsed)) throw new Error(parsed.error);
    expect(parsed.state.surfaceEnergy).toBe(true);
    expect(parsed.state.soilColumn).toBe(false);
    expect(parsed.state.soilMoisture).toBe(defaultParams().soilMoisture);
    const target = defaultParams();
    expect(applySavedState(target, parsed.state).adjusted.filter((m) => m.startsWith('Soil'))).toEqual([]);
    expect([target.surfaceEnergy, target.soilColumn]).toEqual([true, false]);
  });

  it('round-trips the soil settings through JSON and the URL hash', () => {
    const p = customParams();
    Object.assign(p, { surfaceEnergy: true, soilColumn: true, soilMoisture: 85 });
    const json = importStateJson(exportStateJson(p));
    const hash = decodeStateHash(encodeStateHash(p));
    for (const r of [json, hash]) {
      if (!('state' in r)) throw new Error(r.error);
      expect([r.state.surfaceEnergy, r.state.soilColumn, r.state.soilMoisture]).toEqual([true, true, 85]);
    }
  });

  it('clamps an out-of-range moisture and ignores a mistyped toggle', () => {
    const parsed = parseSavedState({ ...serializeState(defaultParams()), soilColumn: 'yes', soilMoisture: 400 });
    if (!('state' in parsed)) throw new Error(parsed.error);
    expect(parsed.state.soilColumn).toBe(false);
    const target = defaultParams();
    const result = applySavedState(target, parsed.state);
    expect(target.soilMoisture).toBe(100);
    expect(result.adjusted).toContain('Soil moisture capped at 100 % sat.');
  });
});

describe('colour ranges in saved states', () => {
  const scales = { temp: { mode: 'typed', lo: -15, hi: 2 }, speed: { mode: 'auto', lo: 0, hi: 3 } } as const;

  it('round-trip through JSON and the URL hash', () => {
    const p = customParams();
    for (const parsed of [
      importStateJson(exportStateJson(p, true, scales)),
      decodeStateHash(encodeStateHash(p, scales)),
    ]) {
      if (!('state' in parsed)) throw new Error(parsed.error);
      expect(parsed.state.scales).toEqual(scales);
    }
  });

  it('are left out on the fixed default, and drop what a ramp cannot take', () => {
    expect(serializeState(defaultParams(), { temp: { mode: 'fixed', lo: -3, hi: 3 } })).not.toHaveProperty('scales');
    const parsed = parseSavedState({ ...serializeState(defaultParams()), scales: { temp: { mode: 'typed', lo: 4, hi: 9 } } });
    if (!('state' in parsed)) throw new Error(parsed.error);
    expect(parsed.state.scales).toEqual({ temp: { mode: 'typed', lo: -3, hi: 3 } });
  });
});

describe('the scene in saved states', () => {
  const loaded = (r: ReturnType<typeof importStateJson>) => {
    if ('error' in r) throw new Error(r.error);
    return r.state;
  };
  const scene = EXAMPLE_SCENES[0]!.slice.map(normalizeObject);

  it('is restored exactly through JSON and the URL hash', () => {
    for (const s of [null, [], scene]) {
      const p = defaultParams();
      p.scene = s;
      for (const back of [loaded(importStateJson(exportStateJson(p))), loaded(decodeStateHash(encodeStateHash(p)))]) {
        const q = defaultParams();
        q.scene = [];
        applySavedState(q, back);
        expect(q.scene).toEqual(s);
      }
    }
  });

  it('is the default scene in a link from before there were scenes, even over an edited one', () => {
    const old = JSON.parse(exportStateJson(defaultParams())) as Record<string, unknown>;
    delete old.scene;
    const back = importStateJson(JSON.stringify(old));
    expect(back).not.toHaveProperty('notes');
    const q = defaultParams();
    q.scene = scene;
    applySavedState(q, loaded(back));
    expect(q.scene).toBeNull();
  });

  it('says what it could not read', () => {
    const p = JSON.parse(exportStateJson(defaultParams())) as Record<string, unknown>;
    p.scene = [{ kind: 'model', x: 1 }, scene[0]];
    expect(importStateJson(JSON.stringify(p))).toMatchObject({
      state: { scene: [scene[0]] }, notes: ['1 scene object(s) could not be read and were left out.'],
    });
  });
});

describe('URL hash', () => {
  it('round-trips through encode/decode', () => {
    const p = customParams();
    const hash = encodeStateHash(p);
    expect(hash.startsWith('#s=')).toBe(true);
    expect(decodeStateHash(hash)).toEqual({ state: serializeState(p) });
  });

  it('is URL-safe base64 (no +, / or = padding)', () => {
    const hash = encodeStateHash(customParams());
    expect(hash.slice(3)).toMatch(/^[A-Za-z0-9_-]+$/);
  });

  it('survives non-ASCII text in the payload', () => {
    // The encoder goes through UTF-8 bytes; the JSON itself is ASCII, so check the layer directly.
    const state = { ...serializeState(defaultParams()), note: 'ñ → ☂' };
    const hash = `#s=${Buffer.from(JSON.stringify(state), 'utf8').toString('base64url')}`;
    expect(decodeStateHash(hash)).toHaveProperty('state');
  });

  it('reports a missing prefix and undecodable payloads', () => {
    expect(decodeStateHash('')).toEqual({ error: 'No share hash in URL' });
    expect(decodeStateHash('#x=abc')).toEqual({ error: 'No share hash in URL' });
    expect(decodeStateHash('#s=***not base64***')).toEqual({ error: 'Could not decode URL hash' });
  });
});

describe('applySavedState', () => {
  it('restores the saved configuration into params', () => {
    const src = customParams();
    const saved = serializeState(src);
    const target = defaultParams();
    const result = applySavedState(target, saved);
    expect(result.needsGridRebuild).toBe(false);
    expect(target.tAmb).toBe(21.5);
    expect(target.latentOn).toBe(false);
    expect(target.emitters.map((e) => [e.type, e.x, e.y])).toEqual([['water', 6, 0.5], ['air', 20, 1.5]]);
    expect(target.selectedEmitterId).toBe(target.emitters[1]?.id);
  });

  it('truncates emitters beyond the maximum and warns', () => {
    const saved = serializeState(defaultParams());
    saved.emitters = Array.from({ length: MAX_EMITTERS + 3 }, () => ({ ...serializeState(customParams()).emitters[0]! }));
    const target = defaultParams();
    const result = applySavedState(target, saved);
    expect(target.emitters).toHaveLength(MAX_EMITTERS);
    expect(result.warnings.some((w) => w.includes('Truncated 3'))).toBe(true);
  });

  it('clamps emitters into the domain and the selection into range', () => {
    const saved = serializeState(customParams());
    saved.emitters = [{ ...saved.emitters[0]!, x: -50, y: 900 }];
    saved.selectedEmitter = 9;
    const target = defaultParams();
    applySavedState(target, saved);
    const em = target.emitters[0]!;
    expect(em.x).toBeGreaterThan(0);
    expect(em.y).toBeLessThan(target.domainH);
    expect(target.selectedEmitterId).toBe(em.id);
  });

  it('snaps a changed grid and flags a rebuild', () => {
    const saved = serializeState(defaultParams());
    saved.nx = 250;
    saved.ny = 100;
    const target = defaultParams();
    const result = applySavedState(target, saved);
    expect(target.nx % 8).toBe(0);
    expect(target.ny % 8).toBe(0);
    expect(result.needsGridRebuild).toBe(true);
    expect(result.adjusted.length).toBeGreaterThan(0);
  });

  it('pulls out-of-range physics from a link into the shared ranges and says so', () => {
    const parsed = parseSavedState({ ...serializeState(defaultParams()), tAmb: 500, rhAmb: -1, substeps: 40 });
    if (!('state' in parsed)) throw new Error(parsed.error);
    const target = defaultParams();
    const result = applySavedState(target, parsed.state);
    expect([target.tAmb, target.rhAmb, target.substeps]).toEqual([45, 5, 8]);
    expect(result.adjusted).toEqual(expect.arrayContaining([
      'Ambient temperature capped at 45 °C', 'Ambient humidity raised to 5 %', 'Substeps capped at 8',
    ]));
  });
});
