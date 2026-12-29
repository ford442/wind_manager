import {
  MAX_EMITTERS,
  clampEmitterPosition,
  createEmitter,
  type Emitter,
  type EmitterType,
} from './emitters';
import { sanitizeAdvancedParams } from './advanced';
import { SLICE_TIERS } from './tiers';
import { defaultParams, type Params } from './params';
import { TERRAIN_RISE_MAX, isTerrainKind, type TerrainKind } from './terrain';
import { PHYSICS_KEYS, decodePhysics, type PhysicsParams } from '../physics/params';
import { DROP_SIZE_DEFAULTS, clampDropSize, isDropSizeDist, type DropSizeDist } from '../physics/dropsize';
import { DEFAULT_SEED, sanitizeSeed } from './seed';
import { parseReplayLog, type ReplayLog } from './replay';
import { parseScaleSettings, savedScales, type ScaleSettings } from '../scale/fields';
import { fromBase64Url, toBase64Url } from './base64url';
import { parseScene, sceneKey, type Scene } from '../scene/objects';

/**
 * Codec version. v2 adds the run seed, the burst settings and an optional
 * replay log (src/sim/replay.ts); v1 links still load (seed 1, the seed every
 * run used before seeds existed, so an old link reproduces as it did).
 */
export const STATE_VERSION = 2;
const READABLE_VERSIONS: readonly number[] = [1, 2];
const HASH_PREFIX = '#s=';

export interface SavedEmitter {
  type: EmitterType;
  x: number;
  y: number;
  angleDeg: number;
  spreadDeg: number;
  speed: number;
  rate: number;
  rMinUm: number;
  rMaxUm: number;
  /** Optional in the JSON (older links: log-uniform). */
  dist: DropSizeDist;
  dScaleUm: number;
  dShape: number;
}

/**
 * A saved slice state / share link. The shared physics fields
 * (src/physics/params.ts) are optional in the JSON: a missing one takes the
 * default (links made before obstacles existed get `solidObstacles: true`).
 */
export interface SavedState extends PhysicsParams {
  v: typeof STATE_VERSION;
  /** Run seed (src/sim/seed.ts). Optional in the JSON (v1 links: 1). */
  seed: number;
  burstDuration: number;
  burstMultiplier: number;
  nx: number;
  ny: number;
  domainW: number;
  domainH: number;
  /** The edited scene (src/scene/objects.ts); null, or absent in older links: the built-in layout. */
  scene: Scene | null;
  /** Optional in the JSON (older links: flat ground, sun at 35°). */
  terrain: TerrainKind;
  terrainRise: number;
  sunAngleDeg: number;
  overlay: number;
  showArrows: boolean;
  showDroplets: boolean;
  showTracers: boolean;
  showTracerStreaks: boolean;
  tracerDensity: number;
  tracerLifetime: number;
  showGrass: boolean;
  grassDensity: number;
  grassStiffness: number;
  showTrees: boolean;
  showHouses: boolean;
  showClouds: boolean;
  showGroundMist: boolean;
  showWetGround: boolean;
  showGroundMoisture: boolean;
  stylizedView: boolean;
  emitters: SavedEmitter[];
  selectedEmitter: number;
  /**
   * Parameter changes recorded after the reset this state describes: with
   * the same seed they replay the run frame for frame (src/sim/replay.ts).
   */
  replay?: ReplayLog;
  /**
   * The colour ranges away from the fixed defaults (src/scale/fields.ts). View
   * state, not part of the run: `applySavedState` leaves it to the caller.
   */
  scales?: ScaleSettings;
}

/** A parsed state, and what had to be left out of it (for the user). */
export interface LoadedState {
  state: SavedState;
  notes?: string[];
}

/** Keys a replay patch never carries: changing them rebuilds the grid, which resets the run. */
export const GRID_KEYS: ReadonlySet<string> = new Set(['v', 'nx', 'ny', 'domainW', 'domainH', 'replay']);

export interface ApplyStateResult {
  needsGridRebuild: boolean;
  warnings: string[];
  adjusted: string[];
}

function num(v: unknown, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function bool(v: unknown, fallback: boolean): boolean {
  return typeof v === 'boolean' ? v : fallback;
}

function toSavedEmitter(em: Emitter): SavedEmitter {
  return {
    type: em.type,
    x: em.x,
    y: em.y,
    angleDeg: em.angleDeg,
    spreadDeg: em.spreadDeg,
    speed: em.speed,
    rate: em.rate,
    rMinUm: em.rMinUm,
    rMaxUm: em.rMaxUm,
    dist: em.dist,
    dScaleUm: em.dScaleUm,
    dShape: em.dShape,
  };
}

export function serializeState(p: Params, scales?: ScaleSettings): SavedState {
  const selected = p.selectedEmitterId
    ? Math.max(0, p.emitters.findIndex((e) => e.id === p.selectedEmitterId))
    : 0;

  const ranges = scales && savedScales(scales);
  return {
    ...(ranges && { scales: ranges }),
    v: STATE_VERSION,
    seed: p.seed,
    burstDuration: p.burstDuration,
    burstMultiplier: p.burstMultiplier,
    nx: p.nx,
    ny: p.ny,
    domainW: p.domainW,
    domainH: p.domainH,
    ...(Object.fromEntries(PHYSICS_KEYS.map((k) => [k, p[k]])) as unknown as PhysicsParams),
    scene: p.scene,
    terrain: p.terrain,
    terrainRise: p.terrainRise,
    sunAngleDeg: p.sunAngleDeg,
    overlay: p.overlay,
    showArrows: p.showArrows,
    showDroplets: p.showDroplets,
    showTracers: p.showTracers,
    showTracerStreaks: p.showTracerStreaks,
    tracerDensity: p.tracerDensity,
    tracerLifetime: p.tracerLifetime,
    showGrass: p.showGrass,
    grassDensity: p.grassDensity,
    grassStiffness: p.grassStiffness,
    showTrees: p.showTrees,
    showHouses: p.showHouses,
    showClouds: p.showClouds,
    showGroundMist: p.showGroundMist,
    showWetGround: p.showWetGround,
    showGroundMoisture: p.showGroundMoisture,
    stylizedView: p.stylizedView,
    emitters: p.emitters.map(toSavedEmitter),
    selectedEmitter: selected < 0 ? 0 : selected,
  };
}

function parseEmitter(raw: unknown): SavedEmitter | null {
  if (!raw || typeof raw !== 'object') return null;
  const o = raw as Record<string, unknown>;
  const type: EmitterType | null =
    o.type === 'water' ? 'water' : o.type === 'air' ? 'air' : null;
  if (!type) return null;
  const em: SavedEmitter = {
    type,
    x: num(o.x, 0),
    y: num(o.y, 0),
    angleDeg: num(o.angleDeg, 0),
    spreadDeg: num(o.spreadDeg, type === 'water' ? 15 : 22),
    speed: num(o.speed, type === 'water' ? 10 : 9),
    rate: num(o.rate, type === 'water' ? 6000 : 5000),
    rMinUm: num(o.rMinUm, 50),
    rMaxUm: num(o.rMaxUm, 800),
    dist: isDropSizeDist(o.dist) ? o.dist : DROP_SIZE_DEFAULTS.dist,
    dScaleUm: num(o.dScaleUm, DROP_SIZE_DEFAULTS.dScaleUm),
    dShape: num(o.dShape, DROP_SIZE_DEFAULTS.dShape),
  };
  clampDropSize(em);
  return em;
}

export function parseSavedState(raw: unknown): LoadedState | { error: string } {
  if (!raw || typeof raw !== 'object') {
    return { error: 'Invalid JSON — expected an object' };
  }
  const o = raw as Record<string, unknown>;
  const version = o.v;
  if (typeof version !== 'number' || !READABLE_VERSIONS.includes(version)) {
    return { error: `Unsupported state version ${String(version)} (expected ${READABLE_VERSIONS.join(' or ')})` };
  }

  const defs = defaultParams();
  const { scene, notes } = parseScene(o.scene, 'slice');
  const emitters: SavedEmitter[] = [];
  if (Array.isArray(o.emitters)) {
    for (const item of o.emitters) {
      const em = parseEmitter(item);
      if (em) emitters.push(em);
    }
  }

  const state: SavedState = {
    v: STATE_VERSION,
    seed: sanitizeSeed(num(o.seed, DEFAULT_SEED)),
    burstDuration: Math.max(0.05, Math.min(10, num(o.burstDuration, defs.burstDuration))),
    burstMultiplier: Math.max(1, Math.min(100, num(o.burstMultiplier, defs.burstMultiplier))),
    nx: num(o.nx, defs.nx),
    ny: num(o.ny, defs.ny),
    domainW: num(o.domainW, defs.domainW),
    domainH: num(o.domainH, defs.domainH),
    // The shared physics, typed by src/physics/params.ts (wrong types and
    // missing keys take the defaults; applySavedState clamps the ranges).
    // Older v1 links only have jacobiIters: pressureCycles takes its default,
    // and links made before obstacles existed get solidObstacles on.
    ...decodePhysics(o, 'slice'),
    scene,
    terrain: isTerrainKind(o.terrain) ? o.terrain : defs.terrain,
    terrainRise: Math.max(0, Math.min(TERRAIN_RISE_MAX, num(o.terrainRise, defs.terrainRise))),
    sunAngleDeg: Math.max(-80, Math.min(80, num(o.sunAngleDeg, defs.sunAngleDeg))),
    overlay: num(o.overlay, defs.overlay),
    showArrows: bool(o.showArrows, defs.showArrows),
    showDroplets: bool(o.showDroplets, defs.showDroplets),
    showTracers: bool(o.showTracers, defs.showTracers),
    showTracerStreaks: bool(o.showTracerStreaks, defs.showTracerStreaks),
    tracerDensity: num(o.tracerDensity, defs.tracerDensity),
    tracerLifetime: num(o.tracerLifetime, defs.tracerLifetime),
    showGrass: bool(o.showGrass, defs.showGrass),
    grassDensity: num(o.grassDensity, defs.grassDensity),
    grassStiffness: num(o.grassStiffness, defs.grassStiffness),
    showTrees: bool(o.showTrees, defs.showTrees),
    showHouses: bool(o.showHouses, defs.showHouses),
    showClouds: bool(o.showClouds, defs.showClouds),
    showGroundMist: bool(o.showGroundMist, defs.showGroundMist),
    showWetGround: bool(o.showWetGround, defs.showWetGround),
    showGroundMoisture: bool(o.showGroundMoisture, defs.showGroundMoisture),
    stylizedView: bool(o.stylizedView, defs.stylizedView),
    emitters,
    selectedEmitter: num(o.selectedEmitter, 0),
  };
  const replay = version >= 2 ? parseReplayLog(o.replay) : null;
  if (replay) state.replay = replay;
  const scales = savedScales(parseScaleSettings(o.scales));
  if (scales) state.scales = scales;

  return { state, ...(notes.length > 0 && { notes }) };
}

/**
 * Apply a saved state to `target`. Ranges are clamped either way; with
 * `exact` the stability nudge (more substeps for a coarse grid) is skipped, so
 * a replay link runs exactly the parameters its run used.
 */
export function applySavedState(target: Params, saved: SavedState, { exact = false }: { exact?: boolean } = {}): ApplyStateResult {
  const prev = { nx: target.nx, ny: target.ny };
  const warnings: string[] = [];

  target.seed = saved.seed;
  target.burstDuration = saved.burstDuration;
  target.burstMultiplier = saved.burstMultiplier;
  // The high tier's default grid (every link made before tiers) means "the
  // default grid": on a lower tier, that tier's default (src/sim/tiers.ts).
  const highDefault = saved.nx === SLICE_TIERS.high.nx && saved.ny === SLICE_TIERS.high.ny;
  target.nx = highDefault ? SLICE_TIERS[target.tier].nx : saved.nx;
  target.ny = highDefault ? SLICE_TIERS[target.tier].ny : saved.ny;
  target.domainW = saved.domainW;
  target.domainH = saved.domainH;
  Object.assign(target, Object.fromEntries(PHYSICS_KEYS.map((k) => [k, saved[k]])));
  // The same scene keeps its list: nothing to rebuild (a replay applies its changes one by one).
  if (sceneKey(saved.scene) !== sceneKey(target.scene)) target.scene = saved.scene;
  target.terrain = saved.terrain;
  target.terrainRise = saved.terrainRise;
  target.sunAngleDeg = saved.sunAngleDeg;
  target.overlay = saved.overlay;
  target.showArrows = saved.showArrows;
  target.showDroplets = saved.showDroplets;
  target.showTracers = saved.showTracers;
  target.showTracerStreaks = saved.showTracerStreaks;
  target.tracerDensity = saved.tracerDensity;
  target.tracerLifetime = saved.tracerLifetime;
  target.showGrass = saved.showGrass;
  target.grassDensity = saved.grassDensity;
  target.grassStiffness = saved.grassStiffness;
  target.showTrees = saved.showTrees;
  target.showHouses = saved.showHouses;
  target.showClouds = saved.showClouds;
  target.showGroundMist = saved.showGroundMist;
  target.showWetGround = saved.showWetGround;
  target.showGroundMoisture = saved.showGroundMoisture;
  target.stylizedView = saved.stylizedView;

  const defs = saved.emitters.slice(0, MAX_EMITTERS);
  if (saved.emitters.length > MAX_EMITTERS) {
    warnings.push(`Truncated ${saved.emitters.length - MAX_EMITTERS} emitter(s) (max ${MAX_EMITTERS})`);
  }

  target.emitters = defs.map((def) => {
    const em = createEmitter(def.type, def.x, def.y, def);
    clampEmitterPosition(em, target);
    return em;
  });

  const sel = Math.max(0, Math.min(defs.length - 1, Math.round(saved.selectedEmitter)));
  target.selectedEmitterId = target.emitters[sel]?.id ?? target.emitters[0]?.id ?? null;

  const result = sanitizeAdvancedParams(target, prev, { nudge: !exact });
  return {
    needsGridRebuild: result.needsGridRebuild,
    warnings: [...warnings, ...result.warnings],
    adjusted: result.adjusted,
  };
}

export function exportStateJson(p: Params, pretty = true, scales?: ScaleSettings): string {
  const state = serializeState(p, scales);
  return pretty ? JSON.stringify(state, null, 2) : JSON.stringify(state);
}

/** A share hash for an already-serialized state (e.g. the reset state + a replay log). */
export function encodeSavedStateHash(state: SavedState): string {
  return HASH_PREFIX + toBase64Url(JSON.stringify(state));
}

export function importStateJson(json: string): LoadedState | { error: string } {
  let raw: unknown;
  try {
    raw = JSON.parse(json);
  } catch {
    return { error: 'Invalid JSON syntax' };
  }
  return parseSavedState(raw);
}

export function encodeStateHash(p: Params, scales?: ScaleSettings): string {
  return HASH_PREFIX + toBase64Url(exportStateJson(p, false, scales));
}

export function decodeStateHash(hash: string): LoadedState | { error: string } {
  if (!hash || !hash.startsWith(HASH_PREFIX)) {
    return { error: 'No share hash in URL' };
  }
  try {
    const json = fromBase64Url(hash.slice(HASH_PREFIX.length));
    return importStateJson(json);
  } catch {
    return { error: 'Could not decode URL hash' };
  }
}

export function loadStateFromHash(): LoadedState | { error: string } | null {
  const hash = location.hash;
  if (!hash || !hash.startsWith(HASH_PREFIX)) return null;
  return decodeStateHash(hash);
}

export function pushStateToUrl(p: Params, replace = true, scales?: ScaleSettings): void {
  const hash = encodeStateHash(p, scales);
  const url = `${location.pathname}${location.search}${hash}`;
  if (replace) {
    history.replaceState(null, '', url);
  } else {
    history.pushState(null, '', url);
  }
}

export function shareableUrl(p: Params | SavedState, scales?: ScaleSettings): string {
  const hash = 'v' in p ? encodeSavedStateHash(p) : encodeStateHash(p, scales);
  return `${location.origin}${location.pathname}${location.search}${hash}`;
}
