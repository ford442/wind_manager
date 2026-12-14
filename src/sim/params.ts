import type { Emitter } from './emitters';
import type { TerrainKind } from './terrain';
import { defaultEmitters } from './emitters';
import { ambientHumidity, physicsDefaults, type PhysicsParams } from '../physics/params';

export { qSat } from '../physics/params';

/**
 * The slice's parameters: the shared physics (src/physics/params.ts: tAmb,
 * rhAmb, latentOn, solidObstacles, dt, substeps, pressureCycles, relax, damp)
 * plus the slice's grid, emitters and view settings.
 */
export interface Params extends PhysicsParams {
  nx: number;
  ny: number;
  domainW: number;
  domainH: number;

  emitters: Emitter[];
  selectedEmitterId: string | null;

  /** Ground profile (src/sim/terrain.ts) and its total rise (m). */
  terrain: TerrainKind;
  terrainRise: number;
  /** Sun direction from the zenith (degrees; negative: sun on the left). */
  sunAngleDeg: number;

  /** Wall-clock burst length when triggered (space / button). */
  burstDuration: number;
  /** Emission-rate multiplier during an active burst. */
  burstMultiplier: number;
  /** Seconds remaining in the current burst (runtime only). */
  burstRemaining: number;

  maxDroplets: number;

  paused: boolean;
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

  /** Composite painterly backyard scene on the physics canvas. */
  stylizedView: boolean;
}

export function defaultParams(): Params {
  const domainW = 32.0;
  const emitters = defaultEmitters(domainW);
  return {
    ...physicsDefaults('slice'),
    nx: 512,
    ny: 128,
    domainW,
    domainH: 8.0,

    emitters,
    selectedEmitterId: emitters[0]?.id ?? null,

    terrain: 'flat',
    terrainRise: 1.5,
    sunAngleDeg: 35,

    burstDuration: 0.5,
    burstMultiplier: 8,
    burstRemaining: 0,

    maxDroplets: 200000,

    paused: false,
    overlay: 2,
    showArrows: true,
    showDroplets: true,

    showTracers: true,
    showTracerStreaks: true,
    tracerDensity: 4500,
    tracerLifetime: 10,

    showGrass: true,
    grassDensity: 120,
    grassStiffness: 0.72,

    showTrees: true,

    showHouses: true,
    showClouds: true,
    showGroundMist: true,
    showWetGround: true,
    showGroundMoisture: true,
    stylizedView: true,
  };
}

export function cellSize(p: Params): number {
  return p.domainW / p.nx;
}

export function qAmb(p: Params): number {
  return ambientHumidity(p);
}
