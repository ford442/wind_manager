// The shared physics schema: defaults per app, decode of untrusted state,
// range clamping, and the uniform writer both apps use.
import { describe, expect, it } from 'vitest';
import {
  PHYSICS_KEYS,
  PHYSICS_SCHEMA,
  ambientHumidity,
  clampPhysics,
  decodePhysics,
  physicsDefaults,
  physicsPasses,
  qSat,
  writePhysicsUniform,
} from '../../src/physics/params';
import { defaultParams } from '../../src/sim/params';
import { defaultVolumeParams, VOLUME_PRESETS } from '../../src/volume/params';
import { SIM_PRESETS, applyPreset } from '../../src/sim/presets';
import { UniformWriter } from '../../src/sim/uniformWriter';
import { SIM_PARAMS_LAYOUT } from '../../src/sim/simParamsUniform';
import { VOL_PARAMS_LAYOUT } from '../../src/volume/uniforms';

describe('PHYSICS_SCHEMA', () => {
  it('every default lies in its range and on an integer where required', () => {
    for (const app of ['slice', 'volume'] as const) {
      const d = physicsDefaults(app);
      for (const k of PHYSICS_KEYS) {
        const s = PHYSICS_SCHEMA[k];
        if (s.kind !== 'number') continue;
        const v = d[k] as number;
        expect(v, `${app} ${k}`).toBeGreaterThanOrEqual(s.min);
        expect(v, `${app} ${k}`).toBeLessThanOrEqual(s.max);
        if (s.integer) expect(Number.isInteger(v)).toBe(true);
      }
      expect(clampPhysics({ ...d }, app)).toEqual([]);
    }
  });

  it('feeds both apps their defaults (the volume runs a hotter, drier day)', () => {
    const slice = defaultParams();
    const volume = defaultVolumeParams();
    for (const k of PHYSICS_KEYS) {
      expect(slice[k]).toBe(physicsDefaults('slice')[k]);
      expect(volume[k]).toBe(physicsDefaults('volume')[k]);
    }
    expect([slice.tAmb, slice.rhAmb, volume.tAmb, volume.rhAmb]).toEqual([30, 20, 32, 18]);
  });

  it('every preset stays inside the ranges', () => {
    for (const pr of SIM_PRESETS) {
      const p = defaultParams();
      applyPreset(p, pr);
      expect(clampPhysics(p, 'slice'), pr.id).toEqual([]);
    }
    for (const pr of VOLUME_PRESETS) {
      const p = defaultVolumeParams();
      pr.apply(p);
      expect(clampPhysics(p, 'volume'), pr.id).toEqual([]);
    }
  });
});

describe('decodePhysics', () => {
  it('keeps well-typed values and defaults the rest', () => {
    const d = decodePhysics({ tAmb: 21.5, rhAmb: 'wet', latentOn: false, solidObstacles: 1, dt: Number.NaN }, 'volume');
    const defs = physicsDefaults('volume');
    expect(d).toEqual({ ...defs, tAmb: 21.5, latentOn: false });
  });
  it('leaves ranges to clampPhysics', () => {
    expect(decodePhysics({ tAmb: 500 }, 'slice').tAmb).toBe(500);
  });
});

describe('clampPhysics', () => {
  it('clamps, rounds integers, resets non-finite values, and says what it did', () => {
    const p = { ...physicsDefaults('slice'), tAmb: 500, rhAmb: -3, substeps: 2.6, pressureCycles: Number.NaN };
    const msgs = clampPhysics(p, 'slice');
    expect(p).toMatchObject({ tAmb: 45, rhAmb: 5, substeps: 3, pressureCycles: 2 });
    expect(msgs).toEqual([
      'Ambient temperature capped at 45 °C',
      'Ambient humidity raised to 5 %',
      'Substeps set to 3',
      'Pressure cycles reset to 2',
    ]);
  });
});

describe('writePhysicsUniform', () => {
  it('writes the same fields into both apps’ Params layouts', () => {
    for (const [layout, p] of [[SIM_PARAMS_LAYOUT, defaultParams()], [VOL_PARAMS_LAYOUT, defaultVolumeParams()]] as const) {
      const w = new UniformWriter(layout.BYTE_LENGTH);
      writePhysicsUniform(w, 0, layout, p);
      const f = new DataView(w.buffer);
      const at = (o: number) => f.getFloat32(o, true);
      expect(at(layout.dt)).toBe(Math.fround(p.dt));
      expect(at(layout.tAmb)).toBe(Math.fround(p.tAmb));
      expect(at(layout.qAmb)).toBe(Math.fround(ambientHumidity(p)));
      expect(at(layout.latentOn)).toBe(1);
      expect(at(layout.relax)).toBe(Math.fround(p.relax));
      expect(at(layout.damp)).toBe(Math.fround(p.damp));
      // Extended physics: off by default, so every coefficient is 0.
      for (const o of [layout.lesCs, layout.vortEps, layout.canopyCd, layout.coalEff, layout.sebOn, layout.soilOn]) {
        expect(at(o)).toBe(0);
      }
    }
  });
  it('writes each extended term’s coefficient only when its toggle is on', () => {
    const p = {
      ...defaultParams(), turbulence: true, vortConfinement: true, canopyDrag: true, coalescence: true, surfaceEnergy: true,
    };
    const w = new UniformWriter(SIM_PARAMS_LAYOUT.BYTE_LENGTH);
    writePhysicsUniform(w, 0, SIM_PARAMS_LAYOUT, p);
    const f = new DataView(w.buffer);
    const at = (o: number) => f.getFloat32(o, true);
    expect(at(SIM_PARAMS_LAYOUT.lesCs)).toBe(Math.fround(p.smagorinskyCs));
    expect(at(SIM_PARAMS_LAYOUT.vortEps)).toBe(Math.fround(p.vortEps));
    expect(at(SIM_PARAMS_LAYOUT.canopyCd)).toBe(Math.fround(p.canopyCd));
    expect(at(SIM_PARAMS_LAYOUT.coalEff)).toBe(Math.fround(p.coalescenceEff));
    expect(at(SIM_PARAMS_LAYOUT.sebOn)).toBe(1);
    expect(at(SIM_PARAMS_LAYOUT.soilOn)).toBe(0);
    expect(physicsPasses(p)).toEqual({ eddy: true, coalescence: true, canopy: true, surfaceEnergy: true, soil: false });
    expect(physicsPasses(defaultParams())).toEqual({
      eddy: false, coalescence: false, canopy: false, surfaceEnergy: false, soil: false,
    });
  });
  it('runs the soil column in place of the skin, and only under it', () => {
    for (const [layout, base] of [[SIM_PARAMS_LAYOUT, defaultParams()], [VOL_PARAMS_LAYOUT, defaultVolumeParams()]] as const) {
      const soilOn = (p: typeof base) => {
        const w = new UniformWriter(layout.BYTE_LENGTH);
        writePhysicsUniform(w, 0, layout, p);
        return new DataView(w.buffer).getFloat32(layout.soilOn, true);
      };
      // Without the skin the soil column has nothing to run under.
      const alone = { ...base, soilColumn: true };
      expect(soilOn(alone)).toBe(0);
      expect(physicsPasses(alone)).toMatchObject({ surfaceEnergy: false, soil: false });
      const both = { ...base, surfaceEnergy: true, soilColumn: true };
      expect(soilOn(both)).toBe(1);
      expect(physicsPasses(both)).toMatchObject({ surfaceEnergy: false, soil: true });
    }
    // Both apps' Params carry soil_on at the same offset (the former _ext0).
    expect(SIM_PARAMS_LAYOUT.soilOn).toBe(84);
    expect(VOL_PARAMS_LAYOUT.soilOn).toBe(84);
  });
  it('q_amb is RH times q_sat(T_amb)', () => {
    expect(ambientHumidity({ tAmb: 30, rhAmb: 20 })).toBeCloseTo(0.2 * qSat(30), 15);
  });
});
