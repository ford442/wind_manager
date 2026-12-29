import type { Scene } from '../scene/objects';
import { oneOf } from '../guards';
import { MAX_EMITTERS } from '../sim/emitters';
import { DROP_SIZE_DEFAULTS, clampDropSize, meanDropMassKg, type DropSizeDist } from '../physics/dropsize';
import {
  EXTENDED_PHYSICS_KEYS, ambientHumidity, physicsDefaults, type ExtendedPhysicsKey, type PhysicsParams,
} from '../physics/params';
import { LAYOUT } from '../render/sceneData';
import type { Quality } from './yardUniform';
import { DEFAULT_SEED } from '../sim/seed';
import type { Tier } from '../gpu/tiers';
import { DEFAULT_VOLUME_GRID, VOLUME_DOMAIN, VOLUME_MAX_DROPLETS, gridById, spacing, type VolumeGrid } from './grid';
import type { TerrainKind } from '../sim/terrain';
import { SCALE_FIELD_IDS, type ScaleFieldId, type ScaleSettings } from '../scale/fields';

export { MAX_EMITTERS };

export type VolumeEmitterType = 'water' | 'air';

/**
 * A source in the yard: a horizontal disk of radius `size` (m) at (x, z),
 * `y` above the ground there (src/volume/terrain.ts `emitterWorldY`; on flat
 * ground `y` is the world height), spraying a cone of half-angle `spreadDeg`
 * around a direction tilted `angleDeg` from vertical toward `azimuthDeg`
 * (0 = +x, 90 = +z).
 */
export interface VolumeEmitter {
  type: VolumeEmitterType;
  x: number;
  y: number;
  z: number;
  size: number;
  angleDeg: number;
  azimuthDeg: number;
  spreadDeg: number;
  speed: number;
  /** Parcels (water) or impulses (air) per second for the whole source. */
  rate: number;
  /**
   * Water: real drops per computational parcel. The water flow is
   * `rate * dropsPerParcel` drops per second while the GPU tracks only `rate`
   * parcels, so the droplet cap does not limit how hard a hose sprays.
   */
  dropsPerParcel: number;
  rMinUm: number;
  rMaxUm: number;
  /** Drop-size distribution over [rMinUm, rMaxUm] (src/physics/dropsize.ts). */
  dist: DropSizeDist;
  dScaleUm: number;
  dShape: number;
}

const VIEW_MODES = ['yard', 'side', 'split'] as const;
const CAMERA_MODES = ['orbit', 'walk'] as const;
const SIDE_AXES = ['z', 'x'] as const;
const TONEMAPPERS = ['agx', 'aces', 'clamp'] as const;
export type ViewMode = (typeof VIEW_MODES)[number];
export type CameraMode = (typeof CAMERA_MODES)[number];
export type SideField = ScaleFieldId;
/** The coordinate held constant across the slice. */
export type SideAxis = (typeof SIDE_AXES)[number];
export type Tonemapper = (typeof TONEMAPPERS)[number];
export const isViewMode = oneOf(VIEW_MODES);
export const isCameraMode = oneOf(CAMERA_MODES);
export const isSideField = oneOf(SCALE_FIELD_IDS);
export const isSideAxis = oneOf(SIDE_AXES);
export const isTonemapper = oneOf(TONEMAPPERS);
export const isQuality = oneOf(['low', 'medium', 'high'] satisfies Quality[]);
export type { Quality };

/** The emitter settings that are numbers (the panel's number inputs). */
export type NumericEmitterKey = {
  [K in keyof VolumeEmitter]: VolumeEmitter[K] extends number ? K : never;
}[keyof VolumeEmitter];

/** The shared physics (src/physics/params.ts) plus the yard's grid, sources and view. */
export interface VolumeParams extends PhysicsParams {
  gridId: string;
  /**
   * Ground profile (the slice's, src/sim/terrain.ts, along x) and its total
   * rise (m). A change re-voxelizes and resets like a grid change.
   */
  terrain: TerrainKind;
  terrainRise: number;
  /**
   * The objects in the yard (src/scene/objects.ts): an edit puts a new list
   * here. Null is the default scene, the asset `public/models/yard.glb`.
   */
  scene: Scene | null;
  maxDroplets: number;
  /**
   * Device quality tier (src/volume/tiers.ts): sets `maxDroplets`,
   * `parcelScale`, the grids offered and the starting render quality.
   */
  tier: Tier;
  /** Water parcels emitted per `rate` (1 on the high tier); each carries `dropsPerParcel / parcelScale` drops. */
  parcelScale: number;
  emitters: VolumeEmitter[];
  paused: boolean;
  /** Run seed (src/sim/seed.ts); takes effect at the next reset. */
  seed: number;

  viewMode: ViewMode;
  cameraMode: CameraMode;
  showVolume: boolean;
  showDroplets: boolean;
  showGrass: boolean;
  /**
   * The vertical slice (side view, and in the yard with `sliceInScene`): it
   * cuts at z = `sideZ` or x = `sideX` (m), by `sideAxis`, and shows `sideField`.
   */
  sideAxis: SideAxis;
  sideZ: number;
  sideX: number;
  sideField: SideField;
  sliceInScene: boolean;
  /** Colour ranges of the fields (src/scale/fields.ts). Change in place. */
  scales: ScaleSettings;
  /** Thermal tint in the mist march: temperature deficit (K) that reads fully opaque. */
  volumeContrast: number;
  /** Tint the mist march by temperature (the first volume's view), on top of the light. */
  showThermal: boolean;
  showLeaves: boolean;
  /** 3D tracer streaks carried by the wind; dust lofted from dry ground by the outflow. */
  showTracers: boolean;
  showDust: boolean;
  /** Ground wind (m/s) above which dry ground gives up dust. */
  dustThreshold: number;

  /** Renderer: quality tier, sun, exposure (stops), tonemapper, bloom strength. */
  quality: Quality;
  sunElevationDeg: number;
  sunAzimuthDeg: number;
  exposureEv: number;
  tonemap: Tonemapper;
  bloom: number;
  /** Scales the drops' extinction and the humidity haze (1 = physical). */
  mistGain: number;
  hazeGain: number;
}

export function waterEmitter(x: number, z: number, partial: Partial<VolumeEmitter> = {}): VolumeEmitter {
  return {
    type: 'water',
    x, y: 0.3, z,
    size: 0.12,
    angleDeg: 0,
    azimuthDeg: 0,
    // A wider cone than the slice's 11°: the drops fall back around the
    // rising jet, so the cooled air sinks outside the updraft it drives.
    spreadDeg: 22,
    speed: 14,
    // 40k parcels/s × 40 drops ≈ 220 g/s (13 L/min, a garden hose on full)
    // of 40–650 µm spray. The slice's drop rate is per metre of depth; a point
    // source spreads its outflow over a circle, so it needs far more water
    // for a gust of the same speed.
    rate: 40000,
    dropsPerParcel: 40,
    rMinUm: 40,
    rMaxUm: 650,
    ...DROP_SIZE_DEFAULTS,
    ...partial,
  };
}

export function airEmitter(x: number, z: number, partial: Partial<VolumeEmitter> = {}): VolumeEmitter {
  return {
    type: 'air',
    x, y: 0.4, z,
    size: 0.2,
    angleDeg: 90,
    azimuthDeg: 0,
    spreadDeg: 20,
    speed: 9,
    rate: 20000,
    dropsPerParcel: 1,
    rMinUm: 50,
    rMaxUm: 800,
    ...DROP_SIZE_DEFAULTS,
    ...partial,
  };
}

/** Hero tree (index 4 in the shared layout) in metres. */
export function heroTree(): { x: number; z: number; index: number } {
  const i = LAYOUT.trees.length - 1;
  const t = LAYOUT.trees[i]!;
  return { x: t.xFrac * VOLUME_DOMAIN.w, z: t.zFrac * VOLUME_DOMAIN.d, index: i };
}

/** Default hose: vertical, 4 m in -x of the hero tree, mid-yard in z. */
export function defaultHose(): VolumeEmitter {
  const tree = heroTree();
  return waterEmitter(tree.x - 4.2, VOLUME_DOMAIN.d * 0.5);
}

export function defaultVolumeParams(): VolumeParams {
  return {
    ...physicsDefaults('volume'),
    gridId: DEFAULT_VOLUME_GRID,
    terrain: 'flat',
    terrainRise: 1.5,
    scene: null,
    maxDroplets: VOLUME_MAX_DROPLETS,
    tier: 'high',
    parcelScale: 1,
    emitters: [defaultHose()],
    paused: false,
    seed: DEFAULT_SEED,

    viewMode: 'split',
    cameraMode: 'orbit',
    showVolume: true,
    showDroplets: true,
    showGrass: true,
    sideAxis: 'z',
    sideZ: VOLUME_DOMAIN.d * 0.5,
    sideX: VOLUME_DOMAIN.w * 0.5,
    sideField: 'temp',
    sliceInScene: false,
    scales: {},
    volumeContrast: 8,
    showThermal: false,
    showLeaves: true,
    showTracers: true,
    showDust: false,
    dustThreshold: 0.3,

    quality: 'medium',
    // Late afternoon, low in the −z sky: the default view looks into the light,
    // so the spray forward-scatters it (the hose's sunlit glow).
    sunElevationDeg: 24,
    sunAzimuthDeg: -100,
    exposureEv: -0.7,
    tonemap: 'agx',
    bloom: 0.05,
    mistGain: 1,
    hazeGain: 1,
  };
}

export function volumeGrid(p: VolumeParams): VolumeGrid {
  return gridById(p.gridId);
}

export function volumeSpacing(p: VolumeParams): [number, number, number] {
  return spacing(volumeGrid(p));
}

export function volumeQAmb(p: VolumeParams): number {
  return ambientHumidity(p);
}

/** Keep a source inside the yard and above the ground. */
export function clampVolumeEmitter(em: VolumeEmitter): void {
  const m = 0.4;
  em.x = Math.max(m, Math.min(VOLUME_DOMAIN.w - m, em.x));
  em.z = Math.max(m, Math.min(VOLUME_DOMAIN.d - m, em.z));
  em.y = Math.max(0.1, Math.min(VOLUME_DOMAIN.h - 1, em.y));
  em.size = Math.max(0.02, Math.min(1.5, em.size));
  em.angleDeg = Math.max(0, Math.min(180, em.angleDeg));
  if (Math.abs(em.azimuthDeg) > 180) em.azimuthDeg = ((((em.azimuthDeg + 180) % 360) + 360) % 360) - 180;
  em.spreadDeg = Math.max(0, Math.min(60, em.spreadDeg));
  em.speed = Math.max(0, Math.min(30, em.speed));
  em.dropsPerParcel = Math.max(1, Math.min(500, em.dropsPerParcel));
  em.rate = Math.max(0, Math.min(150000, em.rate));
  em.rMinUm = Math.max(5, Math.min(2000, em.rMinUm));
  em.rMaxUm = Math.max(em.rMinUm, Math.min(2000, em.rMaxUm));
  clampDropSize(em);
}

export interface VolumePreset {
  id: string;
  label: string;
  apply: (p: VolumeParams) => void;
}

/**
 * Hot, dry afternoon (the slice's "strong vertical hose" air) on flat ground.
 * Every extended-physics term is reset to its default (off) unless `extended`
 * sets it, and the ambient wind to calm; `ground` sets the terrain.
 */
const base = (
  p: VolumeParams, emitters: VolumeEmitter[], latentOn = true,
  extended: Partial<Pick<PhysicsParams, ExtendedPhysicsKey>> = {},
  ground: { terrain: TerrainKind; rise: number } = { terrain: 'flat', rise: 1.5 },
): void => {
  p.emitters = emitters;
  p.terrain = ground.terrain;
  p.terrainRise = ground.rise;
  p.latentOn = latentOn;
  p.tAmb = 32;
  p.rhAmb = 18;
  const d = physicsDefaults('volume');
  p.windSpeed = d.windSpeed;
  p.windFromDeg = d.windFromDeg;
  p.solidObstacles = true;
  p.sideZ = emitters[0]?.z ?? VOLUME_DOMAIN.d * 0.5;
  p.sideX = emitters[0]?.x ?? VOLUME_DOMAIN.w * 0.5;
  for (const k of EXTENDED_PHYSICS_KEYS) (p as Record<ExtendedPhysicsKey, number | boolean>)[k] = extended[k] ?? d[k];
};

export const VOLUME_PRESETS: readonly VolumePreset[] = [
  {
    id: 'hose-tree',
    label: 'Vertical hose by the hero tree',
    apply: (p) => base(p, [defaultHose()]),
  },
  {
    id: 'hose-tree-dry',
    label: 'Same hose, latent heat OFF',
    apply: (p) => base(p, [defaultHose()], false),
  },
  {
    id: 'house-spray',
    label: 'Hose aimed at the left house',
    apply: (p) => {
      const h = LAYOUT.houses[0];
      const hx = h.xFrac * VOLUME_DOMAIN.w;
      const hz = h.zFrac * VOLUME_DOMAIN.d;
      base(p, [waterEmitter(hx - 2.2, hz, { angleDeg: 35, azimuthDeg: 0 })]);
    },
  },
  {
    id: 'yard-centre',
    label: 'Hose in the middle of the yard',
    apply: (p) => base(p, [waterEmitter(VOLUME_DOMAIN.w * 0.5, VOLUME_DOMAIN.d * 0.5)]),
  },
  {
    id: 'hose-plus-fan',
    label: 'Hose plus a fan pushing toward the tree',
    apply: (p) => {
      const hose = defaultHose();
      base(p, [hose, airEmitter(hose.x - 1.5, hose.z, { y: 0.35, angleDeg: 88, azimuthDeg: 0 })]);
    },
  },
  // --- Extended physics (docs/physics.md "Extended physics"): one preset per term. ---
  {
    id: 'les-hose',
    label: 'Hose with Smagorinsky LES (eddy mixing)',
    apply: (p) => base(p, [defaultHose()], true, { turbulence: true }),
  },
  {
    id: 'canopy-hose',
    label: 'Hose through the hero crown (canopy drag + wet leaves)',
    apply: (p) => {
      const t = heroTree();
      base(p, [waterEmitter(t.x - 3, t.z, { angleDeg: 30, azimuthDeg: 0, speed: 13 })], true, { canopyDrag: true, canopyLad: 1.5 });
    },
  },
  {
    id: 'sunny-hose',
    label: 'Sunny afternoon: sun-heated lawn vs the hose',
    // The sun is the Light panel's (no preset sets it); raise it for a midday sun.
    apply: (p) => base(p, [defaultHose()], true, { surfaceEnergy: true, sunFlux: 850 }),
  },
  {
    id: 'soil-hose',
    label: 'Sunny lawn over dry soil: the hose soaks a patch',
    // The soil column under the skin starts at 30 % of saturation (below the
    // wilting point: no evaporation until the hose wets it).
    apply: (p) => base(p, [defaultHose()], true, {
      surfaceEnergy: true, sunFlux: 850, soilColumn: true, soilMoisture: 30,
    }),
  },
  {
    id: 'mist-coalescence',
    label: 'Fine Rosin–Rammler mist with coalescence',
    apply: (p) => base(p, [waterEmitter(defaultHose().x, VOLUME_DOMAIN.d * 0.5, {
      rMinUm: 10, rMaxUm: 900, dist: 'rosin-rammler', dScaleUm: 120, dShape: 1.8, spreadDeg: 15,
    })], true, { coalescence: true, coalescenceEff: 1 }),
  },
  // --- Terrain (src/volume/terrain.ts): the slice's profiles across the yard. ---
  {
    id: 'slope-hose',
    label: 'Slope: hose on the hillside (katabatic drain)',
    // The ground rises 2 m toward +x; the hose stands halfway up, so the
    // cooled air drains downhill (−x) farther than it climbs.
    apply: (p) => base(p, [waterEmitter(VOLUME_DOMAIN.w * 0.55, VOLUME_DOMAIN.d * 0.5)], true, {}, { terrain: 'slope', rise: 2 }),
  },
  {
    id: 'hill-house-spray',
    label: 'Hill: hose aimed at the house on the hillside',
    apply: (p) => {
      const h = LAYOUT.houses[0];
      const hx = h.xFrac * VOLUME_DOMAIN.w;
      const hz = h.zFrac * VOLUME_DOMAIN.d;
      base(p, [waterEmitter(hx - 2.2, hz, { angleDeg: 35, azimuthDeg: 0 })], true, {}, { terrain: 'hill', rise: 2.5 });
    },
  },
  {
    id: 'valley-hose',
    label: 'Valley: hose by the hero tree on the far bank',
    apply: (p) => base(p, [defaultHose()], true, {}, { terrain: 'valley', rise: 1.5 }),
  },
];

export const VOLUME_EMITTER_LIMIT = MAX_EMITTERS;

/** Mean drop mass (kg) of the radii `emit` (droplets.wgsl `sample_radius`) draws. */
export function meanDropMass(em: VolumeEmitter): number {
  // Log-uniform in [rMin, rMax] has a closed form; the others integrate the sampler.
  if (em.dist !== 'loguniform') return meanDropMassKg(em);
  const a = em.rMinUm * 1e-6;
  const b = em.rMaxUm * 1e-6;
  const meanR3 = Math.abs(b - a) < 1e-12 ? a ** 3 : (b ** 3 - a ** 3) / (3 * Math.log(b / a));
  return 1000 * (4 / 3) * Math.PI * meanR3;
}

/** Water flow of a source in g/s (0 for air). */
export function waterFlowGs(em: VolumeEmitter): number {
  return em.type === 'water' ? em.rate * em.dropsPerParcel * meanDropMass(em) * 1000 : 0;
}
