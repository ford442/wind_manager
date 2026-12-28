// The soil column under the ground skin (docs/physics.md "Soil column", src/physics/soil.ts).
// Its values are pinned by the golden table (test/ref/goldens.test.ts); these
// tests check what the GPU relies on and what the model promises: every store
// stays in range at any dt, water and energy budgets close exactly, the
// starting column is at rest, and dry, saturated and spray-wetted ground
// store and recover as they should.
import { describe, expect, it } from 'vitest';
import { PHYS } from '../../src/physics/constants';
import {
  accWetBufferSlots, skinByteOffset, skinInit, soilColumnInit, surfaceInit, surfaceStateKey, wetBufferSlots,
  type CellGrid,
} from '../../src/physics/cellData';
import { ambientHumidity, physicsDefaults, qSat } from '../../src/physics/params';
import {
  SOIL_FIELDS,
  SOIL_LAYERS,
  columnHeat,
  columnWater,
  dampingDepth,
  infiltrationCapacity,
  soilBeta,
  soilConductivity,
  soilDepth,
  soilDiffusivity,
  soilDz,
  soilHeatCapacity,
  soilInitColumn,
  soilSkinEquilibrium,
  soilStep,
  soilSurfaceWetness,
  soilThermalConductivity,
  type SoilColumn,
  type SoilForcing,
} from '../../src/physics/soil';
import { absorbedShortwave, heatTransferCoeff, longwaveNet, skinEquilibrium } from '../../src/physics/surface';
import { EXTENDED_PHYSICS_KEYS, PHYSICS_SCHEMA } from '../../src/physics/params';
import { EXTRA_GROUPS } from '../../src/ui/physicsExtras';

const T_AMB = 30;
const Q_AMB = ambientHumidity({ tAmb: T_AMB, rhAmb: 20 });
/** Midday lawn in full sun (the goldens' SW). */
const SW = absorbedShortwave(800, 0.8, 1, 0.6);
/** The slice's ground cell height at its defaults (32 m / 512). */
const DZ = 32 / 512;
const TH_S = PHYS.SOIL_THETA_S;
const K0 = 273.15;

/** Still air at ambient over the column: an unlimited reservoir. */
const still = (over: Partial<SoilForcing> = {}): SoilForcing => ({
  sw: SW, ta: T_AMB, qa: Q_AMB, speed: 0, tAmb: T_AMB, rain: 0, dz: DZ, dt: 1, ...over,
});

const copy = (c: SoilColumn): SoilColumn => ({ ...c, theta: [...c.theta], temp: [...c.temp] });

/** A deterministic random stream (mulberry32). */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomColumn(r: () => number): SoilColumn {
  return {
    ts: 5 + 60 * r(),
    pond: r() < 0.3 ? 0 : PHYS.SOIL_POND_MAX * r(),
    theta: Array.from({ length: SOIL_LAYERS }, () => (r() < 0.15 ? (r() < 0.5 ? 0 : TH_S) : TH_S * r())),
    temp: Array.from({ length: SOIL_LAYERS }, () => 10 + 40 * r()),
  };
}

function randomForcing(r: () => number, dt: number): SoilForcing {
  const ta = 10 + 30 * r();
  return {
    sw: r() < 0.2 ? 0 : 900 * r(),
    ta,
    qa: qSat(ta) * r(),
    speed: 6 * r(),
    tAmb: 15 + 20 * r(),
    rain: r() < 0.5 ? 0 : (r() < 0.2 ? 5 : 0.1) * r() * Math.min(dt, 60),
    dz: 0.05 + 0.3 * r(),
    dt,
  };
}

/** Run `seconds` of constant forcing (rain as a rate in kg/m²/s); returns the trace every `every` s. */
function run(c0: SoilColumn, seconds: number, dt: number, f: Partial<SoilForcing> & { rainRate?: number } = {}, every = 60) {
  let c = copy(c0);
  const trace: { t: number; c: SoilColumn; e: number; drainage: number }[] = [];
  let evap = 0;
  let drained = 0;
  let infiltrated = 0;
  const steps = Math.round(seconds / dt);
  for (let s = 1; s <= steps; s++) {
    const r = soilStep(c, still({ ...f, dt, rain: (f.rainRate ?? 0) * dt }));
    evap += r.e * dt;
    drained += r.drainage;
    infiltrated += r.infiltration;
    c = r;
    if ((s * dt) % every < dt / 2) trace.push({ t: s * dt, c: copy(r), e: r.e, drainage: r.drainage });
  }
  return { c, trace, evap, drained, infiltrated };
}

describe('soil closures (loam)', () => {
  it('layers are 1, 3, 9 and 27 cm: 40 cm in all', () => {
    expect([0, 1, 2, 3].map(soilDz)).toEqual([0.01, 0.03, 0.09, 0.27].map((v, i) => expect.closeTo(v, 15 - i)));
    expect(soilDepth(3) + soilDz(3) / 2).toBeCloseTo(0.4, 12);
    expect(SOIL_FIELDS).toBe(1 + 2 * SOIL_LAYERS);
  });

  it('conductivity, diffusivity, conductance and heat capacity rise with water; infiltration falls', () => {
    const th = [0, 0.05, 0.15, 0.31, 0.45];
    for (let i = 1; i < th.length; i++) {
      const [a, b] = [th[i - 1]!, th[i]!];
      expect(soilConductivity(b)).toBeGreaterThan(soilConductivity(a));
      expect(soilDiffusivity(b)).toBeGreaterThan(soilDiffusivity(a));
      expect(soilThermalConductivity(b)).toBeGreaterThan(soilThermalConductivity(a));
      expect(soilHeatCapacity(b)).toBeGreaterThan(soilHeatCapacity(a));
      expect(infiltrationCapacity(b)).toBeLessThan(infiltrationCapacity(a));
    }
    expect(soilConductivity(TH_S)).toBeCloseTo(PHYS.SOIL_KSAT, 18);
    expect(infiltrationCapacity(TH_S)).toBeCloseTo(PHYS.SOIL_KSAT, 18);
    expect(soilConductivity(0)).toBe(0);
    expect(soilConductivity(-0.1)).toBe(0);
  });

  it('β is 0 at and below the wilting point and 1 from field capacity', () => {
    expect(soilBeta(0)).toBe(0);
    expect(soilBeta(PHYS.SOIL_THETA_WP)).toBe(0);
    expect(soilBeta(PHYS.SOIL_THETA_FC)).toBe(1);
    expect(soilBeta(TH_S)).toBe(1);
    expect(soilBeta(0.5 * (PHYS.SOIL_THETA_WP + PHYS.SOIL_THETA_FC))).toBeCloseTo(0.5, 12);
  });

  it('the daily wave reaches 10–20 cm into loam', () => {
    for (const th of [0.135, 0.45]) {
      expect(dampingDepth(th)).toBeGreaterThan(0.08);
      expect(dampingDepth(th)).toBeLessThan(0.2);
    }
  });

  it('wetness shows surface water or a top layer above field capacity', () => {
    expect(soilSurfaceWetness(0, 0.135)).toBe(0);
    expect(soilSurfaceWetness(PHYS.SOIL_POND_RET, 0.135)).toBe(1);
    expect(soilSurfaceWetness(0, TH_S)).toBe(1);
    expect(soilSurfaceWetness(0.1, 0.2)).toBeCloseTo(0.2, 12);
  });
});

describe('soil step: bounds and budgets', () => {
  const dts = [1 / 480, 1 / 120, 1 / 40, 1, 60, 3600];

  it('keeps every store in range and every temperature finite, at any dt', () => {
    const r = rng(7);
    for (const dt of dts) {
      for (let i = 0; i < 400; i++) {
        let c = randomColumn(r);
        for (let s = 0; s < 5; s++) {
          const out = soilStep(c, randomForcing(r, dt));
          expect(out.pond).toBeGreaterThanOrEqual(0);
          expect(out.pond).toBeLessThanOrEqual(PHYS.SOIL_POND_MAX);
          for (const th of out.theta) {
            expect(th).toBeGreaterThanOrEqual(0);
            expect(th).toBeLessThanOrEqual(TH_S);
          }
          for (const t of [out.ts, ...out.temp]) {
            expect(Number.isFinite(t)).toBe(true);
            expect(Math.abs(t)).toBeLessThan(200);
          }
          for (const v of [out.e, out.infiltration, out.runoff, out.drainage]) expect(v).toBeGreaterThanOrEqual(0);
          c = out;
        }
      }
    }
  });

  it('closes the water budget: Δstore = rain − E dt − runoff − drainage', () => {
    const r = rng(11);
    for (const dt of dts) {
      for (let i = 0; i < 300; i++) {
        const c = randomColumn(r);
        const f = randomForcing(r, dt);
        const out = soilStep(c, f);
        const d = columnWater(out) - columnWater(c);
        const want = f.rain - out.e * dt - out.runoff - out.drainage;
        expect(Math.abs(d - want), `dt ${dt}`).toBeLessThan(1e-9 * (1 + columnWater(c) + f.rain));
      }
    }
  });

  it('closes the energy budget: Δheat = water heat + dt (SW − LW − H − L E)', () => {
    const r = rng(13);
    for (const dt of dts) {
      for (let i = 0; i < 300; i++) {
        const c = randomColumn(r);
        const f = randomForcing(r, dt);
        const out = soilStep(c, f);
        const lwA = 4 * PHYS.SEB_EMISSIVITY * PHYS.SIGMA_SB * (out.tsMix + K0) ** 3;
        const lw = longwaveNet(out.tsMix, f.tAmb) + lwA * (out.ts - out.tsMix);
        const flux = f.sw - lw - out.h - PHYS.L_VAP * out.e;
        const d = columnHeat(out) - columnHeat(c);
        const want = out.waterHeat + dt * flux;
        // Heat contents are ~1e7 J/m²: compare relative to them.
        const scale = Math.abs(columnHeat(c)) + Math.abs(dt * flux) + 1;
        expect(Math.abs(d - want) / scale, `dt ${dt}`).toBeLessThan(1e-11);
        expect(out.h).toBeCloseTo(heatTransferCoeff(f.speed) * (out.ts - f.ta), 9);
      }
    }
  });

  it('never takes more vapour than the air cell can hold, nor water a store does not have', () => {
    const r = rng(17);
    for (let i = 0; i < 500; i++) {
      const c = randomColumn(r);
      const f = randomForcing(r, 1);
      const out = soilStep(c, f);
      const cap = PHYS.RHO_AIR * f.dz * Math.max(0, qSat(f.ta) - f.qa);
      expect(out.e * f.dt).toBeLessThanOrEqual(cap * (1 + 1e-12) + 1e-18);
      // The air cell after the GPU's update stays at or below saturation.
      const qa = f.qa + (out.e * f.dt) / (PHYS.RHO_AIR * f.dz);
      expect(qa).toBeLessThanOrEqual(Math.max(f.qa, qSat(f.ta)) * (1 + 1e-12));
    }
    // Saturated air takes nothing, however hot and wet the ground.
    const wet = { ts: 45, pond: 1, theta: [TH_S, TH_S, TH_S, TH_S], temp: [40, 38, 35, 31] };
    expect(soilStep(wet, still({ qa: qSat(T_AMB) })).e).toBe(0);
  });
});

describe('soil column: starting state', () => {
  it('with β = 0 the skin equilibrium is the skin-only one; water lowers it', () => {
    for (const sw of [0, 200, SW, 900]) {
      expect(soilSkinEquilibrium(sw, T_AMB, Q_AMB, 0)).toBeCloseTo(skinEquilibrium(sw, T_AMB), 9);
    }
    const dry = soilSkinEquilibrium(SW, T_AMB, Q_AMB, 0);
    const half = soilSkinEquilibrium(SW, T_AMB, Q_AMB, 0.5);
    const wet = soilSkinEquilibrium(SW, T_AMB, Q_AMB, 1);
    expect(half).toBeLessThan(dry - 5);
    expect(wet).toBeLessThan(half);
    expect(wet).toBeGreaterThan(T_AMB);
  });

  it('starts at rest: the skin does not move in its first steps', () => {
    for (const th of [0.135, 0.2, 0.31, TH_S]) {
      const c = soilInitColumn(SW, T_AMB, Q_AMB, th);
      expect(c.theta).toEqual([th, th, th, th]);
      expect(c.pond).toBe(0);
      // Deeper layers relax toward ambient.
      for (let i = 1; i < SOIL_LAYERS; i++) expect(c.temp[i]! - T_AMB).toBeLessThan(c.temp[i - 1]! - T_AMB);
      expect(c.temp[0]).toBeLessThan(c.ts);
      const out = soilStep(c, still({ dt: 1 / 120 }));
      expect(Math.abs(out.ts - c.ts) * 120, `θ ${th}`).toBeLessThan(0.01); // K/s
    }
  });

  it('a slot without a skin starts at ambient', () => {
    const c = soilInitColumn(-1, T_AMB, Q_AMB, 0.2);
    expect([c.ts, ...c.temp]).toEqual([T_AMB, T_AMB, T_AMB, T_AMB, T_AMB]);
  });
});

describe('soil column: storage and recovery trends (still air at ambient, full sun)', () => {
  const dry0 = soilInitColumn(SW, T_AMB, Q_AMB, 0.135);
  const sat0 = soilInitColumn(SW, T_AMB, Q_AMB, TH_S);

  it('dry ground stores its water, never evaporates, and stays hot', () => {
    const r = run(dry0, 4 * 3600, 1);
    expect(r.evap).toBe(0);
    expect(Math.abs(columnWater(r.c) - columnWater(dry0))).toBeLessThan(1e-3);
    expect(r.c.ts).toBeGreaterThan(skinEquilibrium(SW, T_AMB) - 1);
    for (const p of r.trace) expect(p.e).toBe(0);
  });

  it('saturated ground drains and evaporates, staying far cooler than dry ground', () => {
    const r = run(sat0, 2 * 3600, 1);
    const dry = run(dry0, 2 * 3600, 1);
    expect(r.drained).toBeGreaterThan(1);
    expect(r.evap).toBeGreaterThan(0.5);
    expect(columnWater(r.c)).toBeLessThan(columnWater(sat0) - r.drained - r.evap + 1e-6);
    // Water leaves: the top layer and the column dry monotonically.
    let prev = columnWater(sat0);
    for (const p of r.trace) {
      expect(columnWater(p.c)).toBeLessThanOrEqual(prev + 1e-12);
      prev = columnWater(p.c);
    }
    for (let i = 0; i < r.trace.length; i++) {
      expect(r.trace[i]!.c.ts, `t ${r.trace[i]!.t}`).toBeLessThan(dry.trace[i]!.c.ts - 8);
    }
  });

  it('spray soaks dry ground, cools it, and the ground recovers after the spray stops', () => {
    const hose = 0.07; // kg/m²/s, a hose's patch
    const wetting = run(dry0, 60, 1 / 4, { rainRate: hose }, 15);
    const wet = wetting.c;
    // Stored: what fell, minus evaporation and runoff, is in the column.
    expect(wetting.infiltrated).toBeGreaterThan(1);
    expect(wet.theta[0]).toBeGreaterThan(PHYS.SOIL_THETA_FC);
    expect(wet.pond).toBeGreaterThan(PHYS.SOIL_POND_RET);
    expect(columnWater(wet) - columnWater(dry0)).toBeGreaterThan(0.9 * hose * 60 - wetting.evap - 0.5);
    // Cooled: the rain at air temperature and evaporation pull the skin down.
    expect(wet.ts).toBeLessThan(dry0.ts - 10);

    // Recovery: the surface water soaks in and evaporates, the top layer
    // dries, and the skin warms back toward the dry equilibrium.
    const after = run(wet, 4 * 3600, 1, {}, 600);
    const at = (t: number) => after.trace.find((p) => Math.abs(p.t - t) < 1)!.c;
    expect(at(3600).pond).toBe(0); // below what grass holds, the film evaporates within the hour
    expect(at(4 * 3600).theta[0]).toBeLessThan(at(600).theta[0]!);
    expect(at(4 * 3600).ts).toBeGreaterThan(at(600).ts + 3);
    expect(at(4 * 3600).ts).toBeLessThan(dry0.ts);
    expect(after.evap).toBeGreaterThan(1);
    // Evaporation fades as the column dries.
    expect(after.trace.at(-1)!.e).toBeLessThan(after.trace[1]!.e);
  });

  it('a light mist (slice-like rate) stays on the surface and evaporates from there', () => {
    const r = run(dry0, 300, 1 / 8, { rainRate: 1.6e-3 }, 30);
    expect(r.infiltrated).toBe(0); // below what grass holds
    expect(r.evap).toBeGreaterThan(0);
    expect(r.c.pond).toBeLessThan(1.6e-3 * 300);
    expect(r.c.ts).toBeLessThan(dry0.ts - 5);
  });

  it('a step of 1 s tracks steps of 1/120 s', () => {
    const fine = run(dry0, 60, 1 / 120, { rainRate: 0.07 }, 60).c;
    const coarse = run(dry0, 60, 1, { rainRate: 0.07 }, 60).c;
    expect(Math.abs(fine.ts - coarse.ts)).toBeLessThan(0.5);
    expect(Math.abs(fine.pond - coarse.pond)).toBeLessThan(0.05);
    expect(Math.abs(fine.theta[0]! - coarse.theta[0]!)).toBeLessThan(0.01);
  });

  it('wind lowers the wet skin and raises evaporation', () => {
    const calm = soilStep(sat0, still({ dt: 600 }));
    const windy = soilStep(sat0, still({ dt: 600, speed: 3 }));
    expect(windy.ts).toBeLessThan(calm.ts);
    expect(windy.h).toBeGreaterThan(calm.h);
  });
});

describe('wet buffer layout with the soil column', () => {
  const g: CellGrid = { n: [4, 3, 2], h: [1, 1, 1] };
  const S = 8;
  const n = 24;
  const F = 8;

  it('`wet` holds S + n + (1 + SOIL_FIELDS) F slots, `acc_wet` stops after the skin plane', () => {
    expect(wetBufferSlots(g, S)).toBe(S + n + (1 + SOIL_FIELDS) * F);
    expect(accWetBufferSlots(g, S)).toBe(S + n + F);
    expect(skinByteOffset(g, S)).toBe((S + n) * 4);
  });

  it('soilColumnInit writes the skin, then surface water, θ and T planes', () => {
    const sw = new Float32Array([SW, SW, -1, 100, SW, 0, SW, SW]);
    const out = soilColumnInit(sw, T_AMB, Q_AMB, 50);
    expect(out.length).toBe((1 + SOIL_FIELDS) * F);
    for (let f = 0; f < F; f++) {
      const c = soilInitColumn(sw[f]!, T_AMB, Q_AMB, TH_S * 0.5);
      expect(out[f]).toBe(Math.fround(c.ts));
      expect(out[F + f]).toBe(0);
      for (let i = 0; i < SOIL_LAYERS; i++) {
        expect(out[(2 + i) * F + f]).toBe(Math.fround(TH_S * 0.5));
        expect(out[(2 + SOIL_LAYERS + i) * F + f]).toBe(Math.fround(c.temp[i]!));
      }
    }
    expect(out[2]).toBe(T_AMB);
  });

  it('writes the skin alone unless the soil column runs, and keys a rewrite on its settings', () => {
    const sw = new Float32Array([SW, -1]);
    const base = physicsDefaults('slice');
    expect(surfaceInit(sw, { ...base, surfaceEnergy: true }, Q_AMB)).toEqual(skinInit(sw, base.tAmb));
    expect(surfaceInit(sw, { ...base, soilColumn: true }, Q_AMB)).toEqual(skinInit(sw, base.tAmb));
    expect(surfaceInit(sw, { ...base, surfaceEnergy: true, soilColumn: true }, Q_AMB).length).toBe((1 + SOIL_FIELDS) * 2);
    expect(surfaceStateKey(base)).toBe('off');
    expect(surfaceStateKey({ ...base, soilColumn: true })).toBe('off');
    expect(surfaceStateKey({ ...base, surfaceEnergy: true })).toBe('skin');
    expect(surfaceStateKey({ ...base, surfaceEnergy: true, soilColumn: true, soilMoisture: 40 })).toBe('soil|40');
  });
});

describe('soil column settings', () => {
  it('are extended physics, off by default, with a control in the panel', () => {
    expect(EXTENDED_PHYSICS_KEYS).toEqual(expect.arrayContaining(['soilColumn', 'soilMoisture']));
    expect(PHYSICS_SCHEMA.soilColumn.default).toBe(false);
    const group = EXTRA_GROUPS.find((g) => g.toggle === 'soilColumn');
    expect(group?.sliders).toEqual(['soilMoisture']);
    expect(group?.requires).toBe('surfaceEnergy');
    // Every extended toggle and slider appears in the panel.
    const inPanel = new Set(EXTRA_GROUPS.flatMap((g) => [g.toggle, ...g.sliders]));
    for (const k of EXTENDED_PHYSICS_KEYS) expect(inPanel.has(k), k).toBe(true);
  });
});
