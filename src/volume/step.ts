import { MAX_EMITTERS } from '../sim/emitters';
import { passTimestamps, type PassTiming } from '../gpu/profiler';
import { physicsPasses } from '../physics/params';
import { createSolver, type SolverBudget, type SubstepDispatch } from '../solver/solver';
import { VOLUME_VARIANT } from '../solver/variant';
import { dispatchSeedBase } from '../sim/seed';
import type { VolumeFields } from './fields';
import type { VolumeParams } from './params';
import { emitterWorldY } from './terrain';
import {
  VOL_EMITTER_ARRAY_BYTES,
  VOL_PARAMS_LAYOUT,
  VOL_SUBSTEP_LAYOUT,
  packVolSubstep,
  type VolEmitterDispatch,
} from './uniforms';

export interface VolumeSim {
  time: number;
  frame: number;
  /** The uniform the solver kernels read (scene passes may bind it too). */
  params: GPUBuffer;
  setFields: (f: VolumeFields) => void;
  reset: (p: VolumeParams) => void;
  /**
   * Record one frame's substeps into `enc`; uploads are queued before return.
   * `timing` (optional) gets a timestamp at the start of the first substep
   * pass (`begin`) and the end of the last (`end`).
   */
  step: (p: VolumeParams, enc: GPUCommandEncoder, timing?: PassTiming) => void;
  /** Release the solver's own buffers (not the fields). */
  destroy: () => void;
}

/**
 * The yard-volume solver: the shared solver (src/solver) built for the volume
 * variant, on an `nx × ny × nz` grid, plus the volume's emitter planning
 * (fractional emission carried between substeps). Recording model as in
 * `src/sim/step.ts`.
 */
export async function createVolumeSim(device: GPUDevice, fields: VolumeFields, budget?: () => SolverBudget): Promise<VolumeSim> {
  const solver = await createSolver(device, {
    label: 'vol',
    variant: VOLUME_VARIANT,
    paramsBytes: VOL_PARAMS_LAYOUT.BYTE_LENGTH,
    emitterBytes: VOL_EMITTER_ARRAY_BYTES,
    upload: VOL_SUBSTEP_LAYOUT,
  });
  const bind = (f: VolumeFields): void =>
    solver.setFields(f, { pool: f.drops, counter: f.dropCounter, partner: f.partner }, budget?.());
  bind(fields);

  let time = 0;
  let frame = 0;
  let seed = 1;
  /** Parcels emitted since reset: the pool slot of the next one (mod the pool). */
  let emitted = 0;
  /** Fractional emission carried between substeps so low rates still emit. */
  const carry = new Map<VolumeParams['emitters'][number], number>();

  function plan(p: VolumeParams): { list: VolEmitterDispatch[]; dispatch: SubstepDispatch } {
    const list: VolEmitterDispatch[] = [];
    let maxWater = 0;
    let maxAir = 0;
    for (const em of p.emitters) {
      if (list.length >= MAX_EMITTERS) break;
      const water = em.type === 'water';
      // A smaller droplet pool (lower tier) emits fewer parcels of more drops
      // each: the same water flow (src/volume/tiers.ts).
      const scale = water ? p.parcelScale : 1;
      const exact = em.rate * scale * p.dt + (carry.get(em) ?? 0);
      const count = Math.max(0, Math.floor(exact));
      carry.set(em, exact - count);
      if (count <= 0) continue;
      list.push({
        emitter: em, count, seed: seed++, slot: water ? emitted % p.maxDroplets : 0,
        mult: water ? em.dropsPerParcel / scale : 1,
        y: emitterWorldY(fields.ground, em),
      });
      if (water) {
        emitted += count;
        maxWater = Math.max(maxWater, count);
      } else {
        maxAir = Math.max(maxAir, count);
      }
    }
    return {
      list,
      dispatch: {
        entries: list.length, maxWater, maxAir,
        maxDroplets: p.maxDroplets, pressureCycles: p.pressureCycles,
        physics: physicsPasses(p),
      },
    };
  }

  const sim: VolumeSim = {
    time: 0,
    frame: 0,
    params: solver.params,
    setFields(f) {
      fields = f;
      bind(f);
    },
    reset(p) {
      time = 0;
      frame = 0;
      seed = dispatchSeedBase(p.seed);
      emitted = 0;
      carry.clear();
      fields.reset(device.queue, p);
      sim.time = 0;
      sim.frame = 0;
    },
    step(p, enc, timing) {
      // Canopy and sun changes land before this frame's substeps.
      fields.sync(device.queue, p);
      const n = p.substeps;
      const w = solver.staging(n);
      const plans: SubstepDispatch[] = [];
      // Each substep advances dt; a frame covers substeps * dt of sim time.
      for (let s = 0; s < n; s++) {
        const pl = plan(p);
        packVolSubstep(w, s * VOL_SUBSTEP_LAYOUT.STRIDE, p, time + s * p.dt, seed++, pl.list);
        plans.push(pl.dispatch);
      }
      solver.upload(n);
      for (let s = 0; s < n; s++) {
        solver.recordSubstep(enc, s, plans[s]!, passTimestamps(timing, s === 0, s === n - 1));
      }
      time += n * p.dt;
      sim.time = time;
      sim.frame = ++frame;
    },
    destroy() {
      solver.destroy();
    },
  };
  return sim;
}
