import { PHYSICS_KEYS, PHYSICS_SCHEMA, clampPhysics, decodePhysics, type PhysicsParams } from '../physics/params';
import { DROP_SIZE_DEFAULTS, isDropSizeDist } from '../physics/dropsize';
import { fromBase64Url, toBase64Url } from '../sim/base64url';
import { ReplayPlayer, parseReplayLog, type ReplayLog } from '../sim/replay';
import { DEFAULT_SEED, sanitizeSeed } from '../sim/seed';
import { TERRAIN_RISE_MAX, isTerrainKind, type TerrainKind } from '../sim/terrain';
import { isTier, type Tier } from '../gpu/tiers';
import { parseScene, sceneKey, type Scene } from '../scene/objects';
import { assignScales, parseScaleSettings, savedScales, type ScaleSettings } from '../scale/fields';
import { CAMERA_LIMITS, YardCamera } from './camera';
import { VOLUME_DOMAIN, VOLUME_GRIDS } from './grid';
import {
  MAX_EMITTERS, airEmitter, clampVolumeEmitter, defaultVolumeParams, isCameraMode, isQuality, isSideAxis, isSideField,
  isTonemapper, isViewMode, waterEmitter,
  type CameraMode, type NumericEmitterKey, type VolumeEmitter, type VolumeParams,
} from './params';
import { VOLUME_TIERS } from './tiers';
import type { SavedModel } from './models';

/**
 * The yard's saved state: the codec of its share links, JSON files and replay
 * logs, built on the shared physics schema (src/physics/params.ts). It holds
 * the grid, terrain, scene, sources, sun and view, camera pose and seed; what
 * belongs to the device (tier, droplet pool) is not restored from it. Imported
 * models are in a JSON file only: a link says which are missing.
 *
 * Everything read here is untrusted: every value is type-checked and clamped,
 * lists are capped, and each change is reported.
 */
export const YARD_STATE_VERSION = 1;
export const YARD_HASH_PREFIX = '#y=';
/** Longest JSON text read from a link or a file (a full replay log is well under it). */
export const MAX_YARD_JSON = 4 * 1024 * 1024;
/** Longest JSON file: the above and the imported models of a scene, base64. */
export const MAX_YARD_FILE = 96 * 1024 * 1024;
/** Adjustments listed one by one; the rest are only counted. */
const MAX_REPORTED = 12;

export interface YardCameraPose {
  mode: CameraMode;
  target: [number, number, number];
  yaw: number;
  pitch: number;
  dist: number;
  walkPos: [number, number, number];
  walkYaw: number;
  walkPitch: number;
}

/** A source with the identity replay patches follow it by. */
export interface SavedYardEmitter extends VolumeEmitter {
  id: number;
}

type NumberViewKey =
  | 'sunElevationDeg' | 'sunAzimuthDeg' | 'exposureEv' | 'bloom' | 'mistGain' | 'hazeGain'
  | 'volumeContrast' | 'sideZ' | 'sideX' | 'dustThreshold';
type BooleanViewKey =
  | 'showVolume' | 'showDroplets' | 'showGrass' | 'showThermal' | 'showLeaves' | 'showTracers' | 'showDust' | 'sliceInScene';
type EnumViewKey = 'viewMode' | 'sideAxis' | 'sideField' | 'quality' | 'tonemap';
export type YardViewKey = NumberViewKey | BooleanViewKey | EnumViewKey;

export interface SavedYard extends PhysicsParams, Pick<VolumeParams, YardViewKey> {
  v: typeof YARD_STATE_VERSION;
  app: 'yard';
  seed: number;
  /** The tier it was saved on (a replay needs the same droplet pool). */
  tier: Tier;
  gridId: string;
  terrain: TerrainKind;
  terrainRise: number;
  /** The objects in the yard; null is the default scene (src/scene/objects.ts). */
  scene: Scene | null;
  /** The files of the scene's imported models, unread (src/volume/models.ts `loadSavedModel`): in a JSON file only. */
  models?: SavedModel[];
  emitters: SavedYardEmitter[];
  camera: YardCameraPose;
  /** Parameter changes after the reset this state describes (src/sim/replay.ts). */
  replay?: ReplayLog;
  /** The colour ranges away from the fixed defaults (src/scale/fields.ts). */
  scales?: ScaleSettings;
}

/** Keys a replay patch never carries: each one resets the run, or is not part of it (the colour ranges are the viewer's). */
export const YARD_REPLAY_IGNORE: ReadonlySet<string> = new Set([
  'v', 'app', 'tier', 'gridId', 'terrain', 'terrainRise', 'camera', 'replay', 'scales', 'models',
]);

/** The ranges of the view's sliders (volume.html). */
const VIEW_NUMBERS: Readonly<Record<NumberViewKey, readonly [label: string, min: number, max: number]>> = {
  sunElevationDeg: ['Sun elevation', -2, 80],
  sunAzimuthDeg: ['Sun azimuth', -180, 180],
  exposureEv: ['Exposure', -3, 3],
  bloom: ['Bloom', 0, 0.3],
  mistGain: ['Mist density', 0, 5],
  hazeGain: ['Humid haze', 0, 5],
  volumeContrast: ['Tint contrast', 0.5, 8],
  sideZ: ['Side slice z', 0, VOLUME_DOMAIN.d],
  sideX: ['Side slice x', 0, VOLUME_DOMAIN.w],
  dustThreshold: ['Dust lift-off wind', 0.2, 3],
};
const VIEW_BOOLEANS: readonly BooleanViewKey[] = [
  'showVolume', 'showDroplets', 'showGrass', 'showThermal', 'showLeaves', 'showTracers', 'showDust', 'sliceInScene',
];
const VIEW_ENUMS: Readonly<Record<EnumViewKey, readonly [label: string, accepts: (v: string) => boolean]>> = {
  viewMode: ['Layout', isViewMode],
  sideAxis: ['Slice axis', isSideAxis],
  sideField: ['Side field', isSideField],
  quality: ['Quality', isQuality],
  tonemap: ['Tonemap', isTonemapper],
};
const EMITTER_NUMBERS: readonly NumericEmitterKey[] = [
  'x', 'y', 'z', 'size', 'angleDeg', 'azimuthDeg', 'spreadDeg', 'speed', 'rate', 'dropsPerParcel',
  'rMinUm', 'rMaxUm', 'dScaleUm', 'dShape',
];
const TERRAIN_RISE_MIN = 0.25;
/** Camera heights (m) a link may ask for; walking puts the eye on the ground again. */
const CAMERA_Y: readonly [number, number] = [-1, VOLUME_DOMAIN.h + 4];
const MAX_YAW = 1e4;

// --- identity -----------------------------------------------------------------

// A source keeps its fractional emission between substeps by object identity
// (src/volume/step.ts), so a replay has to change the same objects the
// recorded run changed: each gets an id that travels in the state.
const ids = new WeakMap<VolumeEmitter, number>();
let nextId = 1;

function idOf(em: VolumeEmitter): number {
  let id = ids.get(em);
  if (id === undefined) ids.set(em, (id = nextId++));
  return id;
}

// --- encode -------------------------------------------------------------------

export function cameraPose(c: YardCamera): YardCameraPose {
  return {
    mode: c.mode,
    target: [...c.target],
    yaw: c.yaw,
    pitch: c.pitch,
    dist: c.dist,
    walkPos: [...c.walkPos],
    walkYaw: c.walkYaw,
    walkPitch: c.walkPitch,
  };
}

/** `em` with its keys in the codec's order (replay diffs compare them as text). */
function emitterFields(em: VolumeEmitter, id: number): SavedYardEmitter {
  const out = { id, type: em.type, dist: em.dist } as SavedYardEmitter;
  for (const k of EMITTER_NUMBERS) out[k] = em[k];
  return out;
}

export function serializeYard(p: VolumeParams, camera: YardCamera): SavedYard {
  const out: Record<string, unknown> = {
    v: YARD_STATE_VERSION,
    app: 'yard',
    seed: p.seed,
    tier: p.tier,
    gridId: p.gridId,
    terrain: p.terrain,
    terrainRise: p.terrainRise,
    scene: p.scene,
  };
  for (const k of PHYSICS_KEYS) out[k] = p[k];
  for (const k of Object.keys(VIEW_NUMBERS) as NumberViewKey[]) out[k] = p[k];
  for (const k of VIEW_BOOLEANS) out[k] = p[k];
  for (const k of Object.keys(VIEW_ENUMS) as EnumViewKey[]) out[k] = p[k];
  out.emitters = p.emitters.map((em) => emitterFields(em, idOf(em)));
  out.camera = cameraPose(camera);
  const scales = savedScales(p.scales);
  if (scales) out.scales = scales;
  return out as unknown as SavedYard;
}

export function yardJson(state: SavedYard, pretty = false): string {
  return JSON.stringify(state, null, pretty ? 2 : undefined);
}

export function encodeYardHash(state: SavedYard): string {
  return YARD_HASH_PREFIX + toBase64Url(yardJson(state));
}

// --- decode -------------------------------------------------------------------

type Raw = Record<string, unknown>;
const isObject = (v: unknown): v is Raw => typeof v === 'object' && v !== null && !Array.isArray(v);

/** Reads untrusted values, noting each one it had to change. */
class Reader {
  readonly adjusted: string[] = [];

  note(msg: string): void {
    this.adjusted.push(msg);
  }

  /** A finite number in [min, max]; a missing one is the fallback, silently. */
  number(v: unknown, label: string, fallback: number, [min, max]: readonly [number, number]): number {
    if (v === undefined) return fallback;
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      this.note(`${label} was not a number; using ${fallback}`);
      return fallback;
    }
    const next = Math.max(min, Math.min(max, v));
    if (next !== v) this.note(`${label} ${v > max ? 'capped at' : 'raised to'} ${next}`);
    return next;
  }

  boolean(v: unknown, label: string, fallback: boolean): boolean {
    if (v === undefined) return fallback;
    if (typeof v === 'boolean') return v;
    this.note(`${label} was not on or off; using ${fallback ? 'on' : 'off'}`);
    return fallback;
  }

  choice<T extends string>(v: unknown, label: string, fallback: T, accepts: (s: string) => boolean): T {
    if (v === undefined) return fallback;
    if (typeof v === 'string' && accepts(v)) return v as T;
    this.note(`Unknown ${label}; using ${fallback}`);
    return fallback;
  }

  report(): string[] {
    const more = this.adjusted.length - MAX_REPORTED;
    return more > 0 ? [...this.adjusted.slice(0, MAX_REPORTED), `…and ${more} more adjustment(s)`] : this.adjusted;
  }
}

function readPhysics(r: Reader, o: Raw): PhysicsParams {
  for (const k of PHYSICS_KEYS) {
    const spec = PHYSICS_SCHEMA[k];
    const v = o[k];
    const ok = spec.kind === 'number' ? typeof v === 'number' && Number.isFinite(v) : typeof v === 'boolean';
    if (v !== undefined && !ok) r.note(`${spec.label} was invalid; using the default`);
  }
  const physics = decodePhysics(o, 'volume');
  for (const msg of clampPhysics(physics, 'volume')) r.note(msg);
  return physics;
}

function readEmitters(r: Reader, raw: unknown): SavedYardEmitter[] {
  if (raw === undefined) return [];
  if (!Array.isArray(raw)) {
    r.note('Sources were not a list; none loaded');
    return [];
  }
  if (raw.length > MAX_EMITTERS) r.note(`Dropped ${raw.length - MAX_EMITTERS} source(s) (at most ${MAX_EMITTERS})`);
  const out: SavedYardEmitter[] = [];
  const taken = new Set<number>();
  raw.slice(0, MAX_EMITTERS).forEach((item: unknown, i) => {
    const label = `Source ${i + 1}`;
    if (!isObject(item) || (item.type !== 'water' && item.type !== 'air')) {
      r.note(`${label} was not a hose or a fan; dropped`);
      return;
    }
    const em = item.type === 'water' ? waterEmitter(VOLUME_DOMAIN.w / 2, VOLUME_DOMAIN.d / 2) : airEmitter(VOLUME_DOMAIN.w / 2, VOLUME_DOMAIN.d / 2);
    if (item.dist !== undefined && !isDropSizeDist(item.dist)) r.note(`${label}: unknown drop sizes; using ${DROP_SIZE_DEFAULTS.dist}`);
    em.dist = isDropSizeDist(item.dist) ? item.dist : DROP_SIZE_DEFAULTS.dist;
    for (const k of EMITTER_NUMBERS) {
      em[k] = r.number(item[k], `${label} ${k}`, em[k], [-Number.MAX_VALUE, Number.MAX_VALUE]);
    }
    const before = { ...em };
    clampVolumeEmitter(em);
    for (const k of EMITTER_NUMBERS) {
      if (em[k] !== before[k]) r.note(`${label} ${k} set to ${em[k]}`);
    }
    let id = typeof item.id === 'number' && Number.isSafeInteger(item.id) && item.id > 0 ? item.id : 0;
    if (!id || taken.has(id)) {
      id = 1;
      while (taken.has(id)) id++;
    }
    taken.add(id);
    out.push(emitterFields(em, id));
  });
  return out;
}

function readTriple(r: Reader, v: unknown, label: string, fallback: [number, number, number]): [number, number, number] {
  if (v === undefined) return fallback;
  if (!Array.isArray(v) || v.length !== 3) {
    r.note(`${label} was not a point; using the default`);
    return fallback;
  }
  return [
    r.number(v[0], `${label} x`, fallback[0], CAMERA_LIMITS.x),
    r.number(v[1], `${label} y`, fallback[1], CAMERA_Y),
    r.number(v[2], `${label} z`, fallback[2], CAMERA_LIMITS.z),
  ];
}

function readCamera(r: Reader, raw: unknown): YardCameraPose {
  const d = cameraPose(new YardCamera());
  if (raw === undefined) return d;
  if (!isObject(raw)) {
    r.note('The camera pose was invalid; using the default');
    return d;
  }
  const yaw: readonly [number, number] = [-MAX_YAW, MAX_YAW];
  return {
    mode: r.choice(raw.mode, 'camera mode', d.mode, isCameraMode),
    target: readTriple(r, raw.target, 'Camera target', d.target),
    yaw: r.number(raw.yaw, 'Camera yaw', d.yaw, yaw),
    pitch: r.number(raw.pitch, 'Camera pitch', d.pitch, CAMERA_LIMITS.pitch),
    dist: r.number(raw.dist, 'Camera distance', d.dist, CAMERA_LIMITS.dist),
    walkPos: readTriple(r, raw.walkPos, 'Walker', d.walkPos),
    walkYaw: r.number(raw.walkYaw, 'Walker yaw', d.walkYaw, yaw),
    walkPitch: r.number(raw.walkPitch, 'Walker pitch', d.walkPitch, CAMERA_LIMITS.walkPitch),
  };
}

export type YardParseResult = { state: SavedYard; adjusted: string[] } | { error: string };

export function parseYardState(raw: unknown): YardParseResult {
  if (!isObject(raw)) return { error: 'Invalid JSON: expected an object' };
  if (raw.app !== 'yard') {
    return { error: raw.app === undefined && typeof raw.v === 'number'
      ? 'This is a configuration of the physics sim (the 2D slice): open it there.'
      : 'Not a yard configuration.' };
  }
  if (raw.v !== YARD_STATE_VERSION) return { error: `Unsupported yard state version ${String(raw.v)} (expected ${YARD_STATE_VERSION})` };

  const r = new Reader();
  const d = defaultVolumeParams();
  const out: Record<string, unknown> = { v: YARD_STATE_VERSION, app: 'yard' };

  const seed = raw.seed === undefined ? DEFAULT_SEED : sanitizeSeed(raw.seed);
  if (raw.seed !== undefined && seed !== raw.seed) r.note(`Seed set to ${seed}`);
  out.seed = seed;
  out.tier = r.choice(raw.tier, 'tier', d.tier, isTier);
  out.gridId = r.choice(raw.gridId, 'grid', d.gridId, (s) => VOLUME_GRIDS.some((g) => g.id === s));
  out.terrain = r.choice(raw.terrain, 'terrain', d.terrain, isTerrainKind);
  out.terrainRise = r.number(raw.terrainRise, 'Terrain rise', d.terrainRise, [TERRAIN_RISE_MIN, TERRAIN_RISE_MAX]);
  const { scene, notes } = parseScene(raw.scene, 'yard');
  out.scene = scene;
  for (const msg of notes) r.note(msg.replace(/\.$/, ''));
  if (Array.isArray(raw.models) && raw.models.length) out.models = raw.models;
  Object.assign(out, readPhysics(r, raw));
  for (const [k, [label, min, max]] of Object.entries(VIEW_NUMBERS) as [NumberViewKey, readonly [string, number, number]][]) {
    out[k] = r.number(raw[k], label, d[k], [min, max]);
  }
  for (const k of VIEW_BOOLEANS) out[k] = r.boolean(raw[k], k, d[k]);
  for (const [k, [label, accepts]] of Object.entries(VIEW_ENUMS) as [EnumViewKey, readonly [string, (s: string) => boolean]][]) {
    out[k] = r.choice<string>(raw[k], label, d[k], accepts);
  }
  out.emitters = readEmitters(r, raw.emitters);
  out.camera = readCamera(r, raw.camera);
  const scales = savedScales(parseScaleSettings(raw.scales, (msg) => r.note(msg)));
  if (scales) out.scales = scales;
  const replay = parseReplayLog(raw.replay);
  if (replay) out.replay = replay;
  return { state: out as unknown as SavedYard, adjusted: r.report() };
}

export function importYardJson(json: string, limit = MAX_YARD_JSON): YardParseResult {
  if (json.length > limit) return { error: 'Configuration too large' };
  let raw: unknown;
  try {
    raw = JSON.parse(json);
  } catch {
    return { error: 'Invalid JSON syntax' };
  }
  return parseYardState(raw);
}

export function decodeYardHash(hash: string): YardParseResult {
  if (!hash.startsWith(YARD_HASH_PREFIX)) return { error: 'No yard share hash in URL' };
  // Base64 is 4 characters for 3 bytes.
  if (hash.length > (MAX_YARD_JSON * 4) / 3 + 8) return { error: 'Link too long' };
  try {
    return importYardJson(fromBase64Url(hash.slice(YARD_HASH_PREFIX.length)));
  } catch {
    return { error: 'Could not decode the URL hash' };
  }
}

/**
 * What playing `s.replay` will have to adjust: the log is as untrusted as the
 * state, and each event is validated like one when it is played.
 */
export function replayAdjustments(s: SavedYard): string[] {
  const { replay, models: _models, ...start } = s;
  if (!replay) return [];
  const player = new ReplayPlayer<SavedYard>(replay, YARD_REPLAY_IGNORE);
  const found = new Set<string>();
  let state = start as SavedYard;
  for (const ev of replay.events) {
    if (!ev.set) continue;
    const parsed = parseYardState(player.patched(state, ev));
    if (!('state' in parsed)) continue;
    for (const msg of parsed.adjusted) found.add(`Replay: ${msg}`);
    state = parsed.state;
  }
  const all = [...found];
  return all.length > MAX_REPORTED ? [...all.slice(0, MAX_REPORTED), `…and ${all.length - MAX_REPORTED} more in the replay`] : all;
}

// --- apply --------------------------------------------------------------------

/** Sources in place: an id the run already has keeps its object (see {@link idOf}). */
function applyEmitters(p: VolumeParams, saved: readonly SavedYardEmitter[]): VolumeEmitter[] {
  const have = new Map(p.emitters.map((em) => [idOf(em), em]));
  return saved.map(({ id, ...fields }) => {
    const em = have.get(id) ?? { ...fields };
    Object.assign(em, fields);
    ids.set(em, id);
    nextId = Math.max(nextId, id + 1);
    return em;
  });
}

/**
 * Put `s` (from {@link parseYardState}) on `p`, keeping the device's tier and
 * droplet pool. The caller rebuilds the grid and re-voxelizes as needed.
 * Returns what this device changed.
 */
export function applyYardState(p: VolumeParams, s: SavedYard): string[] {
  const adjusted: string[] = [];
  // A grid this device's tier does not offer becomes its default.
  const tier = VOLUME_TIERS[p.tier];
  const gridId = tier.grids.includes(s.gridId) ? s.gridId : tier.grid;
  if (gridId !== s.gridId) adjusted.push(`Grid ${s.gridId} replaced by ${gridId} on this device (${p.tier} tier)`);
  p.seed = s.seed;
  p.terrain = s.terrain;
  p.terrainRise = s.terrainRise;
  // The same scene keeps its list: nothing is rebuilt for it.
  if (sceneKey(p.scene) !== sceneKey(s.scene)) p.scene = s.scene;
  const target = p as unknown as Record<string, unknown>;
  for (const k of PHYSICS_KEYS) target[k] = s[k];
  for (const k of Object.keys(VIEW_NUMBERS) as NumberViewKey[]) p[k] = s[k];
  for (const k of VIEW_BOOLEANS) p[k] = s[k];
  for (const k of Object.keys(VIEW_ENUMS) as EnumViewKey[]) target[k] = s[k];
  p.gridId = gridId;
  p.emitters = applyEmitters(p, s.emitters);
  assignScales(p.scales, s.scales);
  return adjusted;
}

export function applyCameraPose(camera: YardCamera, p: VolumeParams, pose: YardCameraPose): void {
  camera.mode = pose.mode;
  p.cameraMode = pose.mode;
  camera.target = [...pose.target];
  camera.yaw = pose.yaw;
  camera.pitch = pose.pitch;
  camera.dist = pose.dist;
  camera.walkPos = [...pose.walkPos];
  camera.walkYaw = pose.walkYaw;
  camera.walkPitch = pose.walkPitch;
  camera.walkVel = [0, 0];
}
