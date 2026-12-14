import { PHYS } from '../physics/constants';
import { densityCurrentSpeed, latentHeat, wetBulb } from '../analysis/theory';
import { SCALE_Q, type ProbeReading, type RawRecord } from './layout';

/** Geometry and ambient a record is interpreted with. */
export interface DeriveContext {
  dim: 2 | 3;
  /** m³ (slice: per metre of depth). */
  cellVolume: number;
  /** Footprint of one ground column: m² (slice: m per metre of depth, i.e. m²/m). */
  columnArea: number;
  tAmb: number;
  rhAmb: number;
  /** Froude number k of the theory line U = k √(g′h). */
  froudeK: number;
}

/** One frame's diagnostics in physical units (slice: per metre of depth where noted). */
export interface Diagnostics {
  finite: boolean;
  minT: number;
  maxT: number;
  maxSpeed: number;
  /** T_amb − min T (K). */
  maxCooling: number;
  /** Analytic bound: T_amb − T_wet-bulb (K). */
  wetBulbDepression: number;
  /** Strongest horizontal wind in the ground layer (m/s). */
  outflow: number;
  /** Mean depth of the cold pool over its columns (m), 0 without one. */
  poolDepth: number;
  poolMaxDepth: number;
  /** Ground area under cold-pool air (m², slice: m²/m = m of ground). */
  poolArea: number;
  /** Depth-weighted mean reduced gravity g ΔT_v / T_v in the pool (m/s²). */
  gPrime: number;
  /** k √(g′ h) with h = mean pool depth (m/s). */
  theorySpeed: number;
  /** Cold-pool edge / gust front per sector (−x, +x, −z, +z), m from the source, −1 = none. */
  coldFront: [number, number, number, number];
  gustFront: [number, number, number, number];
  /** Furthest cold-pool edge in any sector (m), −1 = none. */
  coldFrontMax: number;
  gustFrontMax: number;
  /** Water the drops evaporated since reset (kg; slice: kg/m). */
  evaporated: number;
  /** Latent heat that took (J; slice: J/m). */
  latent: number;
  /** Sensible heat missing from the domain now: ρ c_p Σ(T_amb − T)V (J; slice: J/m). */
  heatDeficit: number;
  /** Vapour above ambient in the domain now: ρ Σ(q − q_amb)V (kg; slice: kg/m). */
  vaporExcess: number;
  probes: ProbeReading[];
}

export function deriveDiagnostics(r: RawRecord, c: DeriveContext): Diagnostics {
  const rho = PHYS.RHO_AIR;
  const poolDepth = r.coldCols > 0 ? r.sumDepth / r.coldCols : 0;
  const gPrime = r.sumDepth > 0 ? r.sumBuoy / r.sumDepth : 0;
  const evaporated = (rho * c.cellVolume * r.evapRaw) / SCALE_Q;
  return {
    finite: r.bad === 0,
    minT: r.minT,
    maxT: r.maxT,
    maxSpeed: r.maxSpeed,
    maxCooling: Math.max(0, c.tAmb - r.minT),
    wetBulbDepression: c.tAmb - wetBulb(c.tAmb, c.rhAmb),
    outflow: r.outflow,
    poolDepth,
    poolMaxDepth: r.maxDepth,
    poolArea: r.coldCols * c.columnArea,
    gPrime,
    theorySpeed: densityCurrentSpeed(gPrime, poolDepth, c.froudeK),
    coldFront: r.coldFront,
    gustFront: r.gustFront,
    coldFrontMax: Math.max(...r.coldFront),
    gustFrontMax: Math.max(...r.gustFront),
    evaporated,
    latent: latentHeat(evaporated),
    heatDeficit: rho * PHYS.CP_AIR * r.tDeficit,
    vaporExcess: rho * r.qExcess,
    probes: r.probes,
  };
}
