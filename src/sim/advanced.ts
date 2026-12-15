import { clampEmitterPosition } from './emitters';
import { cellSize, type Params } from './params';
import { clampPhysics, physicsDefaults } from '../physics/params';
import { SLICE_TIERS } from './tiers';

const PHYSICS = physicsDefaults('slice');

/** What "Reset advanced" restores: the solver settings and the grid. */
export const ADVANCED_DEFAULTS = {
  dt: PHYSICS.dt,
  substeps: PHYSICS.substeps,
  pressureCycles: PHYSICS.pressureCycles,
  damp: PHYSICS.damp,
  relax: PHYSICS.relax,
  domainW: 32.0,
  domainH: 8.0,
  nx: 512,
  ny: 128,
} as const;

export type AdvancedKey = keyof typeof ADVANCED_DEFAULTS;

export interface AdvancedSanitizeResult {
  warnings: string[];
  adjusted: string[];
  needsGridRebuild: boolean;
}

/** Largest grid `sanitizeAdvancedParams` allows on any tier (the high tier's; src/sim/tiers.ts). */
export const GRID_MAX_NX = SLICE_TIERS.high.maxNx;
export const GRID_MAX_NY = SLICE_TIERS.high.maxNy;

function snapGrid(n: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, Math.round(n / 8) * 8));
}

/** Restore the solver settings, the domain and the grid; the grid is the tier's default. */
export function resetAdvancedToDefaults(p: Params): void {
  Object.assign(p, ADVANCED_DEFAULTS);
  p.nx = SLICE_TIERS[p.tier].nx;
  p.ny = SLICE_TIERS[p.tier].ny;
}

/**
 * Clamp the grid, domain, shared physics and emitter positions to their
 * ranges, and warn about risky combinations. Unless `nudge` is false it also
 * raises the substeps when the substep looks too long for the grid; a replay
 * passes false, since it must run exactly the values it recorded.
 */
export function sanitizeAdvancedParams(
  p: Params,
  prev?: { nx: number; ny: number },
  { nudge = true }: { nudge?: boolean } = {},
): AdvancedSanitizeResult {
  const warnings: string[] = [];
  const adjusted: string[] = [];
  const prevNx = prev?.nx ?? p.nx;
  const prevNy = prev?.ny ?? p.ny;

  const nxIn = p.nx;
  const nyIn = p.ny;
  // The device's tier caps the grid (src/sim/tiers.ts).
  const cap = SLICE_TIERS[p.tier];
  p.nx = snapGrid(p.nx, 64, cap.maxNx);
  p.ny = snapGrid(p.ny, 64, cap.maxNy);
  const why = (n: number, max: number) => (n === max ? `the ${p.tier} tier's largest` : 'multiple of 8');
  if (p.nx !== nxIn) adjusted.push(`Grid width snapped to ${p.nx} (${why(p.nx, cap.maxNx)})`);
  if (p.ny !== nyIn) adjusted.push(`Grid height snapped to ${p.ny} (${why(p.ny, cap.maxNy)})`);

  p.domainW = Math.max(8, Math.min(40, p.domainW));
  p.domainH = Math.max(4, Math.min(12, p.domainH));

  // Shared physics ranges (src/physics/params.ts): dt, substeps, pressure
  // cycles, relaxation, damping, ambient T and RH.
  adjusted.push(...clampPhysics(p, 'slice'));

  const h = cellSize(p);
  const cflDt = h / 22;
  const effectiveDt = p.dt / p.substeps;
  if (effectiveDt > cflDt * 1.15) {
    warnings.push(
      `Substep dt ${(effectiveDt * 1000).toFixed(1)} ms may exceed advection limit ` +
        `(~${(cflDt * 1000).toFixed(1)} ms for h=${(h * 1000).toFixed(0)} mm)`,
    );
    if (nudge && p.substeps < 4 && p.dt > cflDt * 1.4) {
      p.substeps = Math.min(8, p.substeps + 1);
      adjusted.push(`Substeps raised to ${p.substeps}`);
    }
  }

  if (p.pressureCycles < 2) {
    warnings.push('One pressure cycle — divergence may linger (try 2)');
  }
  if (p.damp > 0.06) {
    warnings.push('High damping — flow may feel sluggish');
  }
  if (p.relax > 0.04) {
    warnings.push('Fast T/q relaxation — perturbations fade quickly');
  }
  if (p.nx * p.ny > 512 * 192) {
    warnings.push(`Large grid (${p.nx}×${p.ny}) — expect lower FPS`);
  }
  if (p.dt * p.substeps > 1 / 45) {
    warnings.push('Large frame timestep — droplet coupling may be stiff');
  }

  for (const em of p.emitters) {
    clampEmitterPosition(em, p);
  }

  const needsGridRebuild = p.nx !== prevNx || p.ny !== prevNy;
  return { warnings, adjusted, needsGridRebuild };
}

export function previewAdvancedWarnings(p: Params): string[] {
  const scratch: Params = {
    ...p,
    emitters: p.emitters.map((e) => ({ ...e })),
  };
  return sanitizeAdvancedParams(scratch, { nx: p.nx, ny: p.ny }).warnings;
}
