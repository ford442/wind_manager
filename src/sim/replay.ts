/**
 * Recorded parameter changes: what turns a seed + starting state into a run
 * someone else can reproduce frame for frame. Both apps use it, each with its
 * own state type (src/sim/state.ts, src/volume/state.ts).
 *
 * The recorder snapshots the serialized state (a plain JSON object) at the
 * sim reset, then at every frame before the step compares the current
 * snapshot with the last one and logs what changed, keyed by the sim frame
 * the change first applies to. The player hands those patches back at the
 * same frames. Changes are diffed per top-level key, and one level deeper
 * for arrays of objects of unchanged length (dragging an emitter logs
 * `{ emitters: { $i: { 0: { x } } } }`, not the whole emitter list).
 *
 * Events are keyed by sim frame, not time: the sim advances a fixed `dt ×
 * substeps` per sim frame, so frame k of the replay is frame k of the original
 * whatever the frame rate of either machine.
 */

export type Json = null | boolean | number | string | Json[] | { [k: string]: Json };
export type Patch = Record<string, Json>;

export interface ReplayEvent {
  /** Sim frame (frames stepped since reset) the change applies before. */
  f: number;
  /** Changed state keys (see {@link diffState}). */
  set?: Patch;
  /** A burst was triggered (src/sim/burst.ts). */
  burst?: 1;
}

export interface ReplayLog {
  /** Frames recorded: the sim frame when the link was made. */
  frames: number;
  events: ReplayEvent[];
}

/** Events kept per recording; past this the log is marked truncated. */
export const MAX_REPLAY_EVENTS = 4000;

const SPARSE = '$i';
/** Keys no state has, and which would reach an object's prototype if a log from a link did. */
const UNSAFE: ReadonlySet<string> = new Set(['__proto__', 'constructor', 'prototype']);

function isPlainObject(v: unknown): v is Record<string, Json> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

const same = (a: unknown, b: unknown) => a === b || JSON.stringify(a) === JSON.stringify(b);

/** The keys of `next` that differ from `prev`, as a patch {@link applyPatch} replays. */
export function diffState(prevState: object, nextState: object, ignore: ReadonlySet<string> = new Set()): Patch | null {
  const prev = prevState as Readonly<Record<string, unknown>>;
  const out: Patch = {};
  let any = false;
  for (const [k, v] of Object.entries(nextState)) {
    if (ignore.has(k) || same(prev[k], v)) continue;
    const old = prev[k];
    if (Array.isArray(old) && Array.isArray(v) && old.length === v.length && v.every(isPlainObject) && old.every(isPlainObject)) {
      const sparse: Record<string, Json> = {};
      v.forEach((item, i) => {
        const sub = diffState(old[i] as object, item);
        if (sub) sparse[i] = sub;
      });
      out[k] = { [SPARSE]: sparse };
    } else {
      out[k] = JSON.parse(JSON.stringify(v ?? null)) as Json;
    }
    any = true;
  }
  return any ? out : null;
}

/** Apply a {@link diffState} patch to a state object in place. */
export function applyPatch(target: Record<string, unknown>, patch: Patch): void {
  for (const [k, v] of Object.entries(patch)) {
    if (UNSAFE.has(k)) continue;
    if (isPlainObject(v) && SPARSE in v && Array.isArray(target[k])) {
      const arr = target[k] as Record<string, unknown>[];
      const sparse = v[SPARSE];
      if (!isPlainObject(sparse)) continue;
      for (const [i, sub] of Object.entries(sparse)) {
        const item = arr[Number(i)];
        if (isPlainObject(item) && isPlainObject(sub)) applyPatch(item, sub);
      }
    } else {
      target[k] = JSON.parse(JSON.stringify(v)) as unknown;
    }
  }
}

export class ReplayRecorder<S extends object> {
  private last: Record<string, unknown> = {};
  private list: ReplayEvent[] = [];
  /** True once {@link MAX_REPLAY_EVENTS} was hit: later changes are not in the log. */
  truncated = false;

  /** `ignore`: keys that never go in a patch (grid size: changing it resets the run). */
  constructor(private readonly ignore: ReadonlySet<string> = new Set()) {}

  /** Start a new recording from `base`, the state at the sim reset. */
  restart(base: S): void {
    this.last = JSON.parse(JSON.stringify(base)) as Record<string, unknown>;
    this.list = [];
    this.truncated = false;
  }

  /** Log what changed since the last call (call before stepping `frame`). */
  observe(frame: number, now: S): void {
    const set = diffState(this.last, now, this.ignore);
    if (!set) return;
    this.last = JSON.parse(JSON.stringify(now)) as Record<string, unknown>;
    const ev = this.at(frame);
    if (!ev) return;
    if (ev.set) applyPatch(ev.set as Record<string, unknown>, set);
    else ev.set = set;
  }

  /** Log a burst trigger at `frame`. */
  burst(frame: number): void {
    const ev = this.at(frame);
    if (ev) ev.burst = 1;
  }

  get count(): number {
    return this.list.length;
  }

  log(frames: number): ReplayLog {
    return JSON.parse(JSON.stringify({ frames, events: this.list })) as ReplayLog;
  }

  private at(frame: number): ReplayEvent | null {
    const tail = this.list[this.list.length - 1];
    if (tail && tail.f === frame) return tail;
    if (this.list.length >= MAX_REPLAY_EVENTS) {
      this.truncated = true;
      return null;
    }
    const ev: ReplayEvent = { f: frame };
    this.list.push(ev);
    return ev;
  }
}

export class ReplayPlayer<S extends object> {
  private next = 0;
  /** True once a frame was taken (a reset after that ends the replay). */
  begun = false;

  /** `ignore`: keys a patch may not change, as for the recorder. */
  constructor(readonly log: ReplayLog, private readonly ignore: ReadonlySet<string> = new Set()) {}

  /** Events that apply before stepping `frame` (and any skipped earlier ones). */
  take(frame: number): ReplayEvent[] {
    this.begun = true;
    const out: ReplayEvent[] = [];
    const ev = this.log.events;
    while (this.next < ev.length && ev[this.next]!.f <= frame) out.push(ev[this.next++]!);
    return out;
  }

  /**
   * A copy of `state` with `ev`'s changes. The log is untrusted: validate the
   * result as any saved state before applying it.
   */
  patched(state: S, ev: ReplayEvent): Record<string, unknown> {
    const out = JSON.parse(JSON.stringify(state)) as Record<string, unknown>;
    if (ev.set) applyPatch(out, Object.fromEntries(Object.entries(ev.set).filter(([k]) => !this.ignore.has(k))));
    return out;
  }

  get remaining(): number {
    return this.log.events.length - this.next;
  }
}

/** Untrusted JSON → a replay log (events sorted, malformed ones dropped), or null. */
export function parseReplayLog(raw: unknown): ReplayLog | null {
  if (!isPlainObject(raw) || !Array.isArray(raw.events)) return null;
  const events: ReplayEvent[] = [];
  for (const e of raw.events.slice(0, MAX_REPLAY_EVENTS)) {
    if (!isPlainObject(e) || typeof e.f !== 'number' || !Number.isInteger(e.f) || e.f < 0) continue;
    const ev: ReplayEvent = { f: e.f };
    if (isPlainObject(e.set)) ev.set = e.set;
    if (e.burst === 1) ev.burst = 1;
    if (ev.set || ev.burst) events.push(ev);
  }
  events.sort((a, b) => a.f - b.f);
  const frames = typeof raw.frames === 'number' && Number.isFinite(raw.frames) ? Math.max(0, Math.round(raw.frames)) : 0;
  return { frames, events };
}
