import { ReadbackRing } from '../gpu/readbackRing';
import { solverModule } from '../shaders/modules';
import { compilePasses, PassScheduler, type ComputePass } from '../solver/graph';
import type { SolverVariant } from '../solver/variant';
import type { InstrumentFields } from './gpu';
import {
  DEFAULT_INSTRUMENT_SETTINGS, INSTRUMENT_PARAMS, OUT_BYTES, OUT_PROBE, PROBE_WORDS, decodeRecord, packInstrumentParams,
  type ProbeReading,
} from './layout';

/** A point to sample (m; the slice ignores z). */
export interface ReadoutPoint {
  x: number;
  y: number;
  z: number;
}

/**
 * The fields at one point, for the hover / tap readout: the probes' own
 * sampling (`sample_hover` in instruments.wgsl calls `sample_probe`), so it
 * matches a probe there exactly. One dispatch and a small copy per request,
 * in its own command buffer: it works while the sim is paused and the page
 * never waits for it.
 */
export interface Readout {
  /** The solver's live params uniform (again after the fields are rebuilt). */
  bind: (params: GPUBuffer) => void;
  /**
   * Sample at `p` from the fields' current half and hand it to `onReading`
   * when it arrives. While every buffer is in flight the newest point waits,
   * and older waiting ones are dropped.
   */
  request: (f: InstrumentFields, p: ReadoutPoint) => void;
  /** One sample, awaited (harness and checks). */
  read: (f: InstrumentFields, p: ReadoutPoint) => Promise<ProbeReading>;
  onReading: ((p: ReadoutPoint, r: ProbeReading) => void) | null;
  destroy: () => void;
}

interface View {
  readonly params: GPUBuffer;
  readonly vel: GPUBuffer;
  readonly T: GPUBuffer;
  readonly q: GPUBuffer;
  readonly solid: GPUBuffer;
}

/** Bytes of one probe record, and where it starts in `out`. */
const RECORD_BYTES = PROBE_WORDS * 4;
const RECORD_OFFSET = OUT_PROBE * 4;

function decodeProbe(data: ArrayBuffer): ProbeReading {
  // decodeRecord reads a whole record: put the one probe where it belongs.
  const words = new Uint32Array(OUT_BYTES / 4);
  words.set(new Uint32Array(data), OUT_PROBE);
  return decodeRecord(words, 1).probes[0]!;
}

export async function createReadout(device: GPUDevice, variant: SolverVariant, label: string): Promise<Readout> {
  const module = solverModule(variant, 'instruments');
  type P = ComputePass<View, null>;
  const passes = await compilePasses(device, `${label} readout`, {
    hover: {
      name: 'sample_hover', module, entry: 'sample_hover',
      bindings: (b) => ({ 0: b.params, 1: b.vel, 2: b.T, 3: b.q, 5: b.solid, 7: out, 8: settings }),
      dispatch: () => [1],
    } satisfies P,
  });

  const out = device.createBuffer({
    label: `${label} readout out`, size: OUT_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const settings = device.createBuffer({
    label: `${label} readout params`,
    size: INSTRUMENT_PARAMS.BYTE_LENGTH,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const settingsData = new ArrayBuffer(INSTRUMENT_PARAMS.BYTE_LENGTH);
  const scheduler = new PassScheduler(device);
  let params: GPUBuffer | null = null;
  let views = new Map<GPUBuffer, View>();
  const ring = new ReadbackRing<{ point: ReadoutPoint; done: ((r: ProbeReading) => void) | null }>(
    device, RECORD_BYTES, 3, `${label} readout`,
  );
  let waiting: { f: InstrumentFields; p: ReadoutPoint } | null = null;

  /** Record and submit one sample; false when no buffer is free. */
  function submit(f: InstrumentFields, p: ReadoutPoint, done: ((r: ProbeReading) => void) | null): boolean {
    if (!params || !ring.free) return false;
    packInstrumentParams(new DataView(settingsData), null, DEFAULT_INSTRUMENT_SETTINGS, [
      { id: 'hover', kind: 'anemometer', x: p.x, y: p.y, z: p.z },
    ]);
    device.queue.writeBuffer(settings, 0, settingsData);
    // The solver swaps vel, T and q together, so two views cover both halves.
    let view = views.get(f.vel0);
    if (!view || view.T !== f.T0 || view.solid !== f.solid) {
      views.set(f.vel0, (view = { params, vel: f.vel0, T: f.T0, q: f.q0, solid: f.solid }));
    }
    const enc = device.createCommandEncoder({ label: `${label} readout` });
    const pass = enc.beginComputePass({ label: `${label} readout` });
    scheduler.run(pass, passes.hover, view, null);
    pass.end();
    ring.copy(enc, out, { point: { ...p }, done }, RECORD_OFFSET);
    device.queue.submit([enc.finish()]);
    ring.collect((data, meta) => {
      const reading = decodeProbe(data);
      if (meta.done) meta.done(reading);
      else api.onReading?.(meta.point, reading);
      const next = waiting;
      waiting = null;
      if (next) api.request(next.f, next.p);
    });
    return true;
  }

  const api: Readout = {
    onReading: null,
    bind(live) {
      scheduler.reset();
      views = new Map();
      params = live;
      waiting = null;
    },
    request(f, p) {
      waiting = submit(f, p, null) ? null : { f, p: { ...p } };
    },
    read(f, p) {
      return new Promise((resolve, reject) => {
        if (!submit(f, p, resolve)) reject(new Error('readout: no free buffer'));
      });
    },
    destroy() {
      waiting = null;
      ring.destroy();
      out.destroy();
      settings.destroy();
    },
  };
  return api;
}
