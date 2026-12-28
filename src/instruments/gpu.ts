import { createReadbackBuffer } from '../gpu/readback';
import { solverModule } from '../shaders/modules';
import { compilePasses, PassScheduler, type ComputePass } from '../solver/graph';
import type { SolverBudget } from '../solver/solver';
import type { SolverVariant } from '../solver/variant';
import {
  INSTRUMENT_PARAMS, INSTRUMENT_WG, OUT_BYTES, OUT_WORDS, decodeRecord, packInstrumentParams, partialsBytes,
  type InstrumentSettings, type ProbeDef, type RawRecord,
} from './layout';

/** The field buffers the instruments read (both apps' field sets have this shape). */
export interface InstrumentFields {
  readonly n: number;
  readonly floorSlots: number;
  readonly vel0: GPUBuffer;
  readonly vel1: GPUBuffer;
  readonly T0: GPUBuffer;
  readonly T1: GPUBuffer;
  readonly q0: GPUBuffer;
  readonly q1: GPUBuffer;
  readonly solid: GPUBuffer;
}

/** When a record was taken. */
export interface SampleMeta {
  /** Sim time (s) after the frame's substeps. */
  time: number;
  /** Sim frames since reset. */
  frame: number;
}

export interface InstrumentSample extends SampleMeta {
  raw: RawRecord;
}

/** Staging buffers in the readback ring (640 B each). */
export const RING_SLOTS = 16;

export interface Instruments {
  /** For `Solver.setFields`: the buffers its per-substep budget writes (after {@link Instruments.allocate}). */
  readonly budget: SolverBudget;
  /** Size `partials` for a grid (before the sim binds {@link Instruments.budget}). */
  allocate: (f: Pick<InstrumentFields, 'n' | 'floorSlots'>) => void;
  /** (Re)bind to a field set; reallocates `partials` for a new grid. */
  setFields: (f: InstrumentFields, params: GPUBuffer) => void;
  /** Probes, source and thresholds (queued; the next submit uses them). */
  configure: (source: readonly [number, number, number] | null, s: InstrumentSettings, probes: readonly ProbeDef[]) => void;
  /**
   * Record the frame passes into `enc` and copy the record into a free ring
   * slot. False when every slot is still in flight: that frame is not sampled
   * (counted in `dropped`) and nothing waits.
   */
  record: (enc: GPUCommandEncoder, f: InstrumentFields, meta: SampleMeta) => boolean;
  /** After the frame is submitted: start mapping what `record` copied. */
  collect: () => void;
  /** Resolves when every sample in flight has been delivered (harness). */
  drain: () => Promise<void>;
  /** Zero the evaporation total and drop samples of the previous run. */
  reset: (queue: GPUQueue) => void;
  /** Delivered in frame order. */
  onSample: ((s: InstrumentSample) => void) | null;
  /** Frames not sampled because the ring was full. */
  readonly dropped: number;
  destroy: () => void;
}

interface View {
  readonly params: GPUBuffer;
  readonly vel: GPUBuffer;
  readonly T: GPUBuffer;
  readonly q: GPUBuffer;
  readonly solid: GPUBuffer;
  readonly partials: GPUBuffer;
  readonly out: GPUBuffer;
  readonly settings: GPUBuffer;
}

interface Grid {
  readonly cells: number;
  readonly columns: number;
}

type Slot = { buffer: GPUBuffer; state: 'free' | 'copied' | 'mapping' | 'ready'; meta: SampleMeta; run: number; words: Uint32Array | null; probes: number };

/**
 * GPU probes and diagnostics (src/shaders/instruments.wgsl): three small
 * dispatches per simulation frame reduce the fields to a 640-byte record, which is
 * copied into a ring of `MAP_READ` buffers and mapped asynchronously. The
 * frame never waits on a map; a sample arrives a frame or two later, in
 * order, through `onSample`.
 */
export async function createInstruments(device: GPUDevice, variant: SolverVariant, label: string): Promise<Instruments> {
  const module = solverModule(variant, 'instruments');
  type P = ComputePass<View, Grid>;
  const wg = (n: number) => Math.max(1, Math.ceil(n / INSTRUMENT_WG));
  const passes = await compilePasses(device, `${label} instruments`, {
    cells: {
      name: 'cells_partial', module, entry: 'cells_partial',
      bindings: (b) => ({ 0: b.params, 1: b.vel, 2: b.T, 3: b.q, 5: b.solid, 6: b.partials }),
      dispatch: (g) => [wg(g.cells)],
    } satisfies P,
    columns: {
      name: 'columns_partial', module, entry: 'columns_partial',
      bindings: (b) => ({ 0: b.params, 1: b.vel, 2: b.T, 3: b.q, 5: b.solid, 6: b.partials, 8: b.settings }),
      dispatch: (g) => [wg(g.columns)],
    } satisfies P,
    finalize: {
      name: 'finalize', module, entry: 'finalize',
      bindings: (b) => ({ 0: b.params, 1: b.vel, 2: b.T, 3: b.q, 5: b.solid, 6: b.partials, 7: b.out, 8: b.settings }),
      dispatch: () => [1],
    } satisfies P,
  });

  const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const out = device.createBuffer({ label: `${label} instruments out`, size: OUT_BYTES, usage: storage });
  const settings = device.createBuffer({
    label: `${label} instruments params`,
    size: INSTRUMENT_PARAMS.BYTE_LENGTH,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const settingsData = new ArrayBuffer(INSTRUMENT_PARAMS.BYTE_LENGTH);
  let partials: GPUBuffer | null = null;
  let probeCount = 0;

  const scheduler = new PassScheduler(device);
  let views: [View, View] | null = null;
  let parity0: GPUBuffer | null = null;
  let grid: Grid = { cells: 0, columns: 0 };

  const ring: Slot[] = Array.from({ length: RING_SLOTS }, (_, i): Slot => {
    const buffer = createReadbackBuffer(device, OUT_BYTES);
    buffer.label = `${label} instruments ring ${i}`;
    return { buffer, state: 'free', meta: { time: 0, frame: 0 }, run: 0, words: null, probes: 0 };
  });
  /** Slots in record order, oldest first: delivered strictly from the head. */
  const queue: Slot[] = [];
  let run = 0;
  let dropped = 0;
  let destroyed = false;
  let drainWaiters: (() => void)[] = [];

  const api: Instruments = {
    get budget(): SolverBudget {
      if (!partials) throw new Error('instruments: setFields first');
      return { partials, out };
    },
    get dropped() {
      return dropped;
    },
    onSample: null,

    allocate(f) {
      const bytes = partialsBytes(f.n, f.floorSlots);
      if (!partials || partials.size < bytes) {
        partials?.destroy();
        partials = device.createBuffer({ label: `${label} instruments partials`, size: bytes, usage: storage });
      }
    },

    setFields(f, params) {
      api.allocate(f);
      grid = { cells: f.n, columns: f.floorSlots };
      scheduler.reset();
      const view = (vel: GPUBuffer, T: GPUBuffer, q: GPUBuffer): View =>
        ({ params, vel, T, q, solid: f.solid, partials: partials!, out, settings });
      views = [view(f.vel0, f.T0, f.q0), view(f.vel1, f.T1, f.q1)];
      parity0 = f.vel0;
      for (const v of views) {
        for (const p of [passes.cells, passes.columns, passes.finalize]) scheduler.bindGroup(p, v);
      }
    },

    configure(source, s, probes) {
      packInstrumentParams(new DataView(settingsData), source, s, probes);
      probeCount = Math.min(probes.length, 16);
      device.queue.writeBuffer(settings, 0, settingsData);
    },

    record(enc, f, meta) {
      if (!views) throw new Error('instruments: setFields first');
      const v = f.vel0 === parity0 ? views[0] : views[1];
      const slot = ring.find((s) => s.state === 'free');
      if (!slot) {
        dropped++;
        return false;
      }
      const pass = enc.beginComputePass({ label: `${label} instruments` });
      scheduler.run(pass, passes.cells, v, grid);
      scheduler.run(pass, passes.columns, v, grid);
      scheduler.run(pass, passes.finalize, v, grid);
      pass.end();
      enc.copyBufferToBuffer(out, 0, slot.buffer, 0, OUT_BYTES);
      slot.state = 'copied';
      slot.meta = { ...meta };
      slot.run = run;
      slot.probes = probeCount;
      queue.push(slot);
      return true;
    },

    collect() {
      for (const slot of queue) {
        if (slot.state !== 'copied') continue;
        slot.state = 'mapping';
        slot.buffer.mapAsync(GPUMapMode.READ).then(
          () => {
            slot.words = new Uint32Array(slot.buffer.getMappedRange().slice(0));
            slot.buffer.unmap();
            slot.state = 'ready';
            deliver();
          },
          () => {
            // Device lost or destroyed: the sample is gone, the slot is not.
            slot.words = null;
            slot.state = 'ready';
            deliver();
          },
        );
      }
    },

    drain() {
      if (queue.length === 0) return Promise.resolve();
      return new Promise((resolve) => drainWaiters.push(resolve));
    },

    reset(q) {
      q.writeBuffer(out, 0, new Uint32Array(OUT_WORDS));
      run++;
    },

    destroy() {
      destroyed = true;
      for (const s of ring) s.buffer.destroy();
      out.destroy();
      settings.destroy();
      partials?.destroy();
      queue.length = 0;
      for (const w of drainWaiters.splice(0)) w();
    },
  };

  function deliver(): void {
    while (queue.length > 0 && queue[0]!.state === 'ready') {
      const slot = queue.shift()!;
      const words = slot.words;
      slot.words = null;
      slot.state = 'free';
      if (!destroyed && words && slot.run === run) {
        api.onSample?.({ ...slot.meta, raw: decodeRecord(words, slot.probes) });
      }
    }
    if (queue.length === 0) {
      for (const w of drainWaiters.splice(0)) w();
    }
  }

  return api;
}
