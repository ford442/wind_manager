import { effectiveEmitRate } from './burst';
import type { Params } from './params';
import { MAX_EMITTERS } from './emitters';
import type { Fields } from './fields';
import type { Droplets } from './droplets';
import type { TracerSystem } from './tracers';
import {
  EMITTER_ARRAY_BYTES,
  SIM_PARAMS_LAYOUT,
  SUBSTEP_UPLOAD_LAYOUT,
  packSubstepUpload,
  type EmitterDispatch,
} from './simParamsUniform';
import { passTimestamps, type PassTiming } from '../gpu/profiler';
import { physicsPasses } from '../physics/params';
import { createSolver, type SolverBudget, type SubstepDispatch } from '../solver/solver';
import { SLICE_VARIANT } from '../solver/variant';
import { dispatchSeedBase } from './seed';

export interface Sim {
  time: number;
  frame: number;
  /** The live `Params` uniform the solver kernels read (the instruments bind it too). */
  readonly params: GPUBuffer;
  getFields: () => Fields;
  rebuildBindGroups: () => void;
  setFields: (f: Fields) => void;
  reset: (p: Params) => void;
  /**
   * Record every substep of one frame into `enc` (nothing is submitted here).
   * Uniform/staging uploads are issued with `queue.writeBuffer` before return,
   * so the caller just finishes and submits `enc` once. `timing` (optional)
   * gets a timestamp at the start of the first substep pass and the end of
   * the last.
   */
  step: (p: Params, enc: GPUCommandEncoder, timing?: PassTiming) => void;
  /** Release the solver's own buffers (not the fields, drops or tracers). */
  destroy: () => void;
}

/**
 * The slice simulation: the shared solver (src/solver) built for the slice
 * variant, plus what only the slice has: burst-aware emitter planning, and
 * tracers that ride each substep's velocity.
 *
 * ## Recording model
 *
 * Uniform data is uploaded **inside the command encoder**, never with
 * `queue.writeBuffer` on a live binding while a pass is being recorded (queue
 * writes all land before `submit`, so every dispatch in the pass would see the
 * last value written). Each simulation frame:
 *
 * 1. Every substep's global `Params` and its full emitter array are packed into
 *    one slot of a staging buffer, and the staging buffer is written once.
 * 2. Each substep starts with `copyBufferToBuffer` from its slot into the live
 *    `Params` uniform and the live `EmitterParams` array. All substeps (and the
 *    tracer passes) are recorded into the caller's encoder. The caller submits
 *    it before it steps again: the next frame's write replaces the staging
 *    buffer, so two frames in one command buffer would both read the second's.
 * 3. All water emitters emit in **one** `emit` dispatch and all air emitters in
 *    one `air_inject` dispatch; `workgroup_id.y` selects the emitter row.
 *
 * Bind groups for both halves of the vel/T/q ping-pong and every multigrid
 * level are built when the buffer set changes (`setFields`); no GPU
 * resources are allocated inside the substep loop.
 */
export async function createSim(
  device: GPUDevice,
  fields: Fields,
  drops: Droplets,
  tracers: TracerSystem | null,
  initial: Params,
  budget?: () => SolverBudget,
): Promise<Sim> {
  const solver = await createSolver(device, {
    label: 'sim',
    variant: SLICE_VARIANT,
    paramsBytes: SIM_PARAMS_LAYOUT.BYTE_LENGTH,
    emitterBytes: EMITTER_ARRAY_BYTES,
    upload: SUBSTEP_UPLOAD_LAYOUT,
  });
  const rebuildBindGroups = (): void => solver.setFields(fields, drops, budget?.());
  rebuildBindGroups();

  let time = 0;
  let frame = 0;
  let seed = dispatchSeedBase(initial.seed);
  /** Drops emitted since reset: the pool slot of the next one (mod the pool). */
  let emitted = 0;

  /** Per-substep emitter list and dispatch sizes (drop counts rounded per substep). */
  function planEmitters(p: Params): { list: EmitterDispatch[]; dispatch: SubstepDispatch } {
    const list: EmitterDispatch[] = [];
    let maxWater = 0;
    let maxAir = 0;
    for (const em of p.emitters) {
      if (list.length >= MAX_EMITTERS) break;
      const count = Math.max(0, Math.round((effectiveEmitRate(p, em) * p.dt) / p.substeps));
      if (count <= 0) continue;
      const water = em.type === 'water';
      list.push({ emitter: em, count, seed: seed++, slot: water ? emitted % p.maxDroplets : 0 });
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

  const sim: Sim = {
    time: 0,
    frame: 0,
    params: solver.params,
    getFields: () => fields,
    rebuildBindGroups,

    setFields(f: Fields): void {
      fields = f;
      rebuildBindGroups();
    },

    reset(p: Params): void {
      time = 0;
      frame = 0;
      seed = dispatchSeedBase(p.seed);
      emitted = 0;
      p.burstRemaining = 0;
      fields.reset(device.queue, p);
      drops.reset(device.queue);
      tracers?.reset(device.queue);
      if (tracers && p.showTracers) {
        tracers.seedBurst(device, fields.vel0, fields.solid, p, seed++);
      }
    },

    step(p: Params, enc: GPUCommandEncoder, timing?: PassTiming): void {
      // Terrain, sun or canopy changes land before this frame's substeps.
      fields.sync(device.queue, p);
      const substeps = p.substeps;
      const writer = solver.staging(substeps);
      const plans: SubstepDispatch[] = [];
      let t = time;
      for (let s = 0; s < substeps; s++) {
        const { list, dispatch } = planEmitters(p);
        packSubstepUpload(writer, s * SUBSTEP_UPLOAD_LAYOUT.STRIDE, {
          params: p,
          simTime: t,
          seed: seed++,
          emitters: list,
        });
        plans.push(dispatch);
        t += p.dt;
      }
      solver.upload(substeps);

      tracers?.begin();
      for (let s = 0; s < substeps; s++) {
        // Swaps the vel/T/q halves: fields.vel0 is now this substep's result.
        solver.recordSubstep(enc, s, plans[s]!, passTimestamps(timing, s === 0, s === substeps - 1));
        // Tracers ride the velocity this substep produced.
        if (tracers && p.showTracers) {
          tracers.step(enc, fields.vel0, fields.solid, p, seed++);
        }
        time += p.dt;
      }
      tracers?.flush();
      sim.time = time;
      sim.frame = ++frame;
    },

    destroy(): void {
      solver.destroy();
    },
  };

  return sim;
}
