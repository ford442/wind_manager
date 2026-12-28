import { describe, expect, it } from 'vitest';
import {
  MAX_REPLAY_EVENTS,
  ReplayPlayer,
  ReplayRecorder,
  applyPatch,
  diffState,
  parseReplayLog,
} from '../../src/sim/replay';
import { DEFAULT_SEED, dispatchSeedBase, randomSeed, sanitizeSeed } from '../../src/sim/seed';
import { createEmitter } from '../../src/sim/emitters';
import { defaultParams } from '../../src/sim/params';
import {
  GRID_KEYS,
  STATE_VERSION,
  applySavedState,
  decodeStateHash,
  encodeSavedStateHash,
  parseSavedState,
  serializeState,
} from '../../src/sim/state';

const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T;

describe('seed', () => {
  it('keeps seed 1 on the counter the solver always used', () => {
    expect(dispatchSeedBase(DEFAULT_SEED)).toBe(1);
    expect(dispatchSeedBase(2)).not.toBe(2);
    const bases = new Set([0, 1, 2, 3, 42, 0xffffffff].map(dispatchSeedBase));
    expect(bases.size).toBe(6);
  });
  it('sanitizes user input', () => {
    expect(sanitizeSeed('x')).toBe(DEFAULT_SEED);
    expect(sanitizeSeed(Number.NaN)).toBe(DEFAULT_SEED);
    expect(sanitizeSeed(-7.9)).toBe(7);
    expect(sanitizeSeed(2 ** 40)).toBe(0xffffffff);
    const r = randomSeed(() => 0);
    expect(r).toBeGreaterThan(DEFAULT_SEED);
  });
});

describe('state patches', () => {
  it('round-trips a diff, sparse for edited emitters', () => {
    const p = defaultParams();
    p.emitters = [createEmitter('water', 4, 0.5), createEmitter('air', 10, 1)];
    const a = serializeState(p);
    const b = clone(a);
    b.tAmb = 22;
    b.emitters[1]!.x = 12.5;
    const patch = diffState(a, b)!;
    expect(patch).toEqual({ tAmb: 22, emitters: { $i: { 1: { x: 12.5 } } } });
    const c = clone(a) as unknown as Record<string, unknown>;
    applyPatch(c, patch);
    expect(c).toEqual(b);
    expect(diffState(a, clone(a))).toBeNull();
  });
  it('replaces arrays whose length changed', () => {
    const a = { emitters: [{ x: 1 }], k: 1 };
    const b = { emitters: [{ x: 1 }, { x: 2 }], k: 1 };
    expect(diffState(a, b)).toEqual({ emitters: [{ x: 1 }, { x: 2 }] });
    expect(diffState(a, { ...b, k: 2 }, new Set(['k', 'emitters']))).toBeNull();
  });
});

describe('ReplayRecorder / ReplayPlayer', () => {
  it('logs changes by frame and plays them back in order', () => {
    const rec = new ReplayRecorder(GRID_KEYS);
    const s0 = serializeState(defaultParams());
    rec.restart(s0);
    rec.observe(0, s0);
    const s1 = { ...clone(s0), tAmb: 25 };
    rec.observe(10, s1);
    rec.burst(10);
    rec.observe(11, s1);
    const s2 = { ...clone(s1), rhAmb: 60, nx: 256 };
    rec.observe(30, s2);
    rec.burst(45);
    const log = rec.log(60);
    expect(log).toEqual({
      frames: 60,
      events: [{ f: 10, set: { tAmb: 25 }, burst: 1 }, { f: 30, set: { rhAmb: 60 } }, { f: 45, burst: 1 }],
    });

    const play = new ReplayPlayer(log);
    expect(play.take(0)).toEqual([]);
    expect(play.begun).toBe(true);
    expect(play.take(10).map((e) => e.f)).toEqual([10]);
    expect(play.take(29)).toEqual([]);
    // A skipped frame still delivers its events, in order.
    expect(play.take(50).map((e) => e.f)).toEqual([30, 45]);
    expect(play.remaining).toBe(0);
  });

  it('replays a wind change at the frame it was made', () => {
    const rec = new ReplayRecorder(GRID_KEYS);
    const calm = serializeState(defaultParams());
    rec.restart(calm);
    rec.observe(12, { ...clone(calm), windSpeed: 4, windFromDeg: 90 });
    const events = rec.log(20).events;
    expect(events).toEqual([{ f: 12, set: { windSpeed: 4, windFromDeg: 90 } }]);
    const state = clone(calm) as unknown as Record<string, unknown>;
    applyPatch(state, events[0]!.set!);
    expect([state.windSpeed, state.windFromDeg]).toEqual([4, 90]);
  });

  it('caps the log and says so', () => {
    const rec = new ReplayRecorder();
    rec.restart({ a: 0 });
    for (let i = 1; i <= MAX_REPLAY_EVENTS + 5; i++) rec.observe(i, { a: i });
    expect(rec.count).toBe(MAX_REPLAY_EVENTS);
    expect(rec.truncated).toBe(true);
    rec.restart({ a: 0 });
    expect(rec.count).toBe(0);
    expect(rec.truncated).toBe(false);
  });

  it('parses untrusted logs', () => {
    expect(parseReplayLog(null)).toBeNull();
    expect(parseReplayLog({ events: 3 })).toBeNull();
    const log = parseReplayLog({
      frames: 99.6,
      events: [{ f: 5, set: { tAmb: 20 } }, { f: -1, burst: 1 }, { f: 2.5, burst: 1 }, { f: 1, burst: 1 }, { f: 3 }, 'x'],
    });
    expect(log).toEqual({ frames: 100, events: [{ f: 1, burst: 1 }, { f: 5, set: { tAmb: 20 } }] });
  });
});

describe('state codec v2', () => {
  it('carries the seed, burst settings and a replay log through the URL hash', () => {
    const p = defaultParams();
    p.seed = 123456;
    p.burstDuration = 1.25;
    p.burstMultiplier = 12;
    const state = { ...serializeState(p), replay: { frames: 90, events: [{ f: 12, burst: 1 as const }] } };
    expect(state.v).toBe(STATE_VERSION);
    const back = decodeStateHash(encodeSavedStateHash(state));
    if (!('state' in back)) throw new Error(back.error);
    expect(back.state).toEqual(state);
    const q = defaultParams();
    applySavedState(q, back.state);
    expect([q.seed, q.burstDuration, q.burstMultiplier]).toEqual([123456, 1.25, 12]);
  });

  it('reads v1 links with the seed every run used before seeds existed', () => {
    const v1 = { ...serializeState(defaultParams()), v: 1, seed: undefined, replay: { events: [{ f: 1, burst: 1 }] } };
    const parsed = parseSavedState(JSON.parse(JSON.stringify(v1)));
    if (!('state' in parsed)) throw new Error(parsed.error);
    expect(parsed.state.v).toBe(STATE_VERSION);
    expect(parsed.state.seed).toBe(DEFAULT_SEED);
    expect(parsed.state.replay).toBeUndefined();
  });
});

describe('exact loading for replays', () => {
  it('runs the recorded parameters, where a plain link gets the stability nudge', () => {
    // The default substeps are below what the sanitizer suggests for the default grid.
    const p = defaultParams();
    const saved = serializeState(p);
    const nudged = defaultParams();
    applySavedState(nudged, clone(saved));
    const exact = defaultParams();
    const result = applySavedState(exact, clone(saved), { exact: true });
    expect(serializeState(exact)).toEqual(saved);
    expect(result.adjusted).toEqual([]);
    expect(nudged.substeps).toBeGreaterThanOrEqual(p.substeps);
  });
});

describe('replay logs from links', () => {
  it('cannot reach a prototype', () => {
    const target: Record<string, unknown> = { emitters: [{ x: 1 }] };
    applyPatch(target, JSON.parse('{"__proto__":{"polluted":1},"constructor":2,"emitters":{"$i":{"0":{"__proto__":{"polluted":1}}}}}') as Parameters<typeof applyPatch>[1]);
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
    expect(Object.getPrototypeOf(target)).toBe(Object.prototype);
    expect(Object.keys(target)).toEqual(['emitters']);
  });

  it('cannot change an ignored key', () => {
    const player = new ReplayPlayer<{ n: number; grid: string }>(
      { frames: 1, events: [{ f: 0, set: { n: 2, grid: 'huge' } }] }, new Set(['grid']),
    );
    const state = { n: 1, grid: 'yard' };
    expect(player.patched(state, player.take(0)[0]!)).toEqual({ n: 2, grid: 'yard' });
    expect(state).toEqual({ n: 1, grid: 'yard' });
  });
});
