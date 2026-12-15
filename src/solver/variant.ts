import { MAX_EMITTERS } from '../sim/emitters';
import {
  PRESSURE_COARSE_SMOOTHS,
  PRESSURE_OMEGA,
  PRESSURE_OVERCORRECT,
  PRESSURE_SMOOTHS,
} from '../sim/pressure';
import {
  VOL_PRESSURE_COARSE_SMOOTHS,
  VOL_PRESSURE_OMEGA,
  VOL_PRESSURE_OVERCORRECT,
  VOL_PRESSURE_SMOOTHS,
} from '../volume/pressure';

/**
 * Where the slice and the yard volume solve differently. Every solver stage is
 * one WGSL source; each difference that is not just the grid dimension is a
 * named policy here, compiled in as a `const` in the generated prelude
 * (`solverPrelude`), so a fix to a stage reaches both apps and a deliberate
 * difference stays visible in one table (also in the README).
 */
export interface SolverPolicies {
  /**
   * A drop that reaches the ground or a wall vaporizes into the cells there
   * and wets the surface (slice: ground rows, wall faces, `apply_wet` and the
   * surface-humidity integral). Otherwise it only wets the floor, which then
   * evaporates toward the wet-bulb temperature (`apply_wet_evaporate`).
   */
  readonly splashVaporizes: boolean;
  /** Relax T/q toward ambient in `advect` (else in `buoyancy`). */
  readonly relaxInAdvect: boolean;
  /** Advect T/q as the weighted mean of the fluid corners (else renormalized fluid weights). */
  readonly advectFluidMean: boolean;
  /** Spread buoyancy [1/4, 1/2, 1/4] over y so the floor row's reaches the pressure. */
  readonly buoyancyYSpread: boolean;
  /** Open edges copy the nearest cell on no edge (else the next cell in, per axis). */
  readonly edgeNearestInterior: boolean;
}

export interface MultigridSettings {
  /** Weighted-Jacobi weight. */
  readonly omega: number;
  /** Scale on each prolongated coarse correction. */
  readonly overcorrect: number;
  /** Aggregation stride (2: keep the centred stencil's sub-grids apart). */
  readonly stride: 1 | 2;
  /** Sweeps before and after each coarse correction (even: ends in p0). */
  readonly smooths: number;
  /** Sweeps on the coarsest level (even). */
  readonly coarseSmooths: number;
}

export interface SolverVariant {
  readonly name: 'slice' | 'volume';
  readonly dim: 2 | 3;
  /** Workgroup size of the grid passes (z = 1 in 2D). */
  readonly workgroup: readonly [number, number, number];
  readonly policies: SolverPolicies;
  /**
   * Pressure discretization: `centred` is the exact collocated GᵀG projection,
   * `face` the approximate face projection (see pressure.wgsl).
   */
  readonly projection: 'centred' | 'face';
  readonly multigrid: MultigridSettings;
}

export const SLICE_VARIANT: SolverVariant = {
  name: 'slice',
  dim: 2,
  workgroup: [8, 8, 1],
  policies: {
    splashVaporizes: true,
    relaxInAdvect: false,
    advectFluidMean: false,
    buoyancyYSpread: false,
    edgeNearestInterior: false,
  },
  projection: 'centred',
  multigrid: {
    omega: PRESSURE_OMEGA,
    overcorrect: PRESSURE_OVERCORRECT,
    stride: 2,
    smooths: PRESSURE_SMOOTHS,
    coarseSmooths: PRESSURE_COARSE_SMOOTHS,
  },
};

export const VOLUME_VARIANT: SolverVariant = {
  name: 'volume',
  dim: 3,
  workgroup: [4, 4, 4],
  policies: {
    splashVaporizes: false,
    relaxInAdvect: true,
    advectFluidMean: true,
    buoyancyYSpread: true,
    edgeNearestInterior: true,
  },
  projection: 'face',
  multigrid: {
    omega: VOL_PRESSURE_OMEGA,
    overcorrect: VOL_PRESSURE_OVERCORRECT,
    stride: 1,
    smooths: VOL_PRESSURE_SMOOTHS,
    coarseSmooths: VOL_PRESSURE_COARSE_SMOOTHS,
  },
};

export const SOLVER_VARIANTS: readonly SolverVariant[] = [SLICE_VARIANT, VOLUME_VARIANT];

/**
 * Storage precision of the multigrid pressure in one pressure module: `level`
 * for the level it smooths, `coarse` for the next coarser level it restricts
 * to and prolongates from. f32 throughout unless the device has `shader-f16`
 * (and the page asked for it, `?f16=1`): then the finest level stays f32 (the
 * divergence, the residual it restricts and the projection are unchanged) and
 * every coarser level stores p and rhs as f16 — a mixed-precision multigrid:
 * coarse levels only compute corrections, which the f32 fine level checks.
 */
export interface PressurePrecision {
  readonly level: 'f32' | 'f16';
  readonly coarse: 'f32' | 'f16';
}

export const F32_PRESSURE: PressurePrecision = { level: 'f32', coarse: 'f32' };
/** The finest level's module with f16 coarse levels. */
export const F16_FINE_PRESSURE: PressurePrecision = { level: 'f32', coarse: 'f16' };
/** The coarse levels' module. */
export const F16_COARSE_PRESSURE: PressurePrecision = { level: 'f16', coarse: 'f16' };

/** A WGSL float literal for `x` (always with a decimal point). */
export function wgslFloat(x: number): string {
  if (!Number.isFinite(x)) throw new Error(`wgslFloat: ${x} is not finite`);
  const s = String(x);
  return /[.eE]/.test(s) ? s : `${s}.0`;
}

/**
 * The generated first part of every solver module (and of the volume's scene
 * module, which shares the grid helpers): emitter capacity, dimension,
 * workgroup size, and the policy constants. WGSL folds the dead branch of
 * each `if (POLICY)`, so a policy costs nothing at run time.
 */
export function solverPrelude(v: SolverVariant, precision: PressurePrecision = F32_PRESSURE): string {
  const { policies: pol, multigrid: mg } = v;
  const [wx, wy, wz] = v.workgroup;
  const bool = (b: boolean) => (b ? 'true' : 'false');
  const f16 = precision.level === 'f16' || precision.coarse === 'f16';
  return [
    // `enable` must precede every declaration: this part is always first.
    ...(f16 ? ['enable f16;'] : []),
    `// generated for the ${v.name} (src/solver/variant.ts)`,
    `const MAX_EMITTERS : u32 = ${MAX_EMITTERS}u;`,
    `const DIM : u32 = ${v.dim}u;`,
    `const WG_X : u32 = ${wx}u;`,
    `const WG_Y : u32 = ${wy}u;`,
    `const WG_Z : u32 = ${wz}u;`,
    `const SPLASH_VAPORIZES : bool = ${bool(pol.splashVaporizes)};`,
    `const RELAX_IN_ADVECT : bool = ${bool(pol.relaxInAdvect)};`,
    `const ADVECT_FLUID_MEAN : bool = ${bool(pol.advectFluidMean)};`,
    `const BUOYANCY_Y_SPREAD : bool = ${bool(pol.buoyancyYSpread)};`,
    `const EDGE_NEAREST_INTERIOR : bool = ${bool(pol.edgeNearestInterior)};`,
    `const MG_OMEGA : f32 = ${wgslFloat(mg.omega)};`,
    `const MG_OVERCORRECT : f32 = ${wgslFloat(mg.overcorrect)};`,
    `const MG_STRIDE : u32 = ${mg.stride}u;`,
    // Pressure storage (pressure.wgsl): this module's level, and the next coarser one.
    `alias LevelScalar = ${precision.level};`,
    `alias CoarseScalar = ${precision.coarse};`,
  ].join('\n');
}
