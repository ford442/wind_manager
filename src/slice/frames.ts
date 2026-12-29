import type { Params } from '../sim/params';
import { serializeState } from '../sim/state';
import { tickBurst } from '../sim/burst';
import { sampleFieldDiagnostics } from '../render/fieldDiagnostics';
import { windVector } from '../physics/wind';
import { deriveDiagnostics } from '../instruments/derive';
import type { FrameContext, GpuApp, StepContext } from '../gpu/app';
import { CountInterval } from '../gpu/frameClock';
import { describeRenderScale, describeSpeed } from '../gpu/loopControls';
import { formatSpanTimes, spanPart } from '../gpu/profiler';
import { syncBurstUI } from '../ui/burst';
import { $, setText, setTextClass } from '../ui/dom';
import type { ScenarioGpu, ScenarioId, SliceGpu } from './gpu';
import type { ReplayController } from './replay';
import type { SliceScales } from './scale';
import { instrumentSource, type SliceSession } from './session';

/**
 * A simulation frame ({@link SliceFrames.step}) steps the sim a fixed
 * `dt × substeps` and with it everything that belongs to the run: replay,
 * bursts, instruments, the environment's sway. A displayed frame
 * ({@link SliceFrames.draw}) only shows the state they left.
 */
export interface SliceFrames {
  step: (r: SliceGpu, s: StepContext) => void;
  draw: (r: SliceGpu, f: FrameContext) => void;
  /** After a displayed frame: the status panel, and now and then the field readback. */
  updateHud: (r: SliceGpu) => void;
  /** Route each scenario's instrument samples into its log. */
  bindSamples: (r: SliceGpu) => void;
}

/** Simulation frames between two readbacks for the status panel. */
const DIAG_INTERVAL = 30;
/** Samples between two refreshes of the charts and the table. */
const TOOL_INTERVAL = 6;

export function createFrames(
  session: SliceSession,
  app: GpuApp<SliceGpu>,
  deps: {
    /** Scenario B's canvas and its size keeper (null: offscreen). */
    canvasB: HTMLCanvasElement;
    sizerB: { apply: () => void } | null;
    replay: ReplayController;
    scales: SliceScales;
    refreshTool: () => void;
    notifyInstability: (message: string) => void;
  },
): SliceFrames {
  const { params, settings } = session;
  const { replay } = deps;

  function step(r: SliceGpu, s: StepContext): void {
    stepScenario(r, 'A', r.a, s.width, s.height, s);
    if (session.compare && r.b) {
      const { width, height } = r.targetB.texture ?? deps.canvasB;
      stepScenario(r, 'B', r.b, width, height, s);
    }
  }

  function stepScenario(
    r: SliceGpu, id: ScenarioId, g: ScenarioGpu, canvasW: number, canvasH: number, f: StepContext,
  ): void {
    const p = session.paramsOf(id);
    // Startup benchmark frames (GpuApp) only cost what a frame costs: they
    // neither replay, record nor measure, and the run resets after them.
    if (!f.benchmark) {
      if (id === 'A') replay.advance(r, g, p);
      session.scenarios[id].recorder.observe(g.sim.frame, serializeState(p));
      tickBurst(p, p.dt * p.substeps);
    }
    // One span over both scenarios.
    g.sim.step(p, f.enc, spanPart(f.timing, id === 'A', id === 'B' || !session.compare || !r.b));
    const fields = g.sim.getFields();
    if (!f.benchmark) {
      g.instruments.configure(instrumentSource(p), settings, session.probes.list);
      g.instruments.record(f.enc, fields, { time: g.sim.time, frame: g.sim.frame });
    }
    g.env.step(f.enc, p, fields, { simTime: g.sim.time, canvasW, canvasH }, p.dt * p.substeps);
  }

  /** Per scenario, its field + environment render pass. */
  function draw(r: SliceGpu, f: FrameContext): void {
    deps.sizerB?.apply();
    deps.scales.beginFrame();
    const t = r.targetB;
    const texB = session.compare && r.b ? t.texture ?? t.context?.getCurrentTexture() : undefined;
    drawScenario('A', r.a, r.device.queue, f.view, f.width, f.height, f, !texB);
    if (r.b && texB) drawScenario('B', r.b, r.device.queue, texB.createView(), texB.width, texB.height, f, true);
  }

  function drawScenario(
    id: ScenarioId, g: ScenarioGpu, queue: GPUQueue, view: GPUTextureView, width: number, height: number, f: FrameContext, last: boolean,
  ): void {
    const s = session.scenarios[id];
    const p: Params = session.paramsOf(id);
    if (id === session.editing) {
      const bursting = p.burstRemaining > 0;
      if (bursting || s.wasBursting) syncBurstUI(p);
      s.wasBursting = bursting;
    }
    const fields = g.sim.getFields();
    // An edited scene shows at once, also while paused.
    fields.show(queue, p);
    g.renderer.rebuildBindGroups(fields);
    g.env.prepare(p, fields, { simTime: g.sim.time, canvasW: width, canvasH: height });
    const env = g.env;
    g.renderer.draw(
      f.enc, view, p, fields, width, height, g.sim.time,
      deps.scales.overlayScale(id, p),
      (pass) => env.draw(pass, p),
      spanPart(f.timing('render'), id === 'A', last),
    );
  }

  function bindSamples(r: SliceGpu): void {
    const bind = (id: ScenarioId, g: ScenarioGpu | null) => {
      if (!g) return;
      g.instruments.onSample = (sample) => {
        const s = session.scenarios[id];
        const p = session.paramsOf(id);
        s.lastRaw = sample.raw;
        s.log.add(sample.time, sample.frame, deriveDiagnostics(sample.raw, {
          dim: 2,
          cellVolume: (p.domainW / p.nx) * (p.domainH / p.ny),
          columnArea: p.domainW / p.nx,
          tAmb: p.tAmb,
          rhAmb: p.rhAmb,
          froudeK: settings.froudeK,
        }));
      };
    };
    bind('A', r.a);
    bind('B', r.b);
  }

  let diagBusy = false;
  const diagDue = new CountInterval(DIAG_INTERVAL);
  const toolDue = new CountInterval(TOOL_INTERVAL);

  function updateHud(r: SliceGpu): void {
    const g = session.gpuOf(session.editing) ?? r.a;
    setText('fps', app.stats.fps.toFixed(0));
    setText('sim-time', `${g.sim.time.toFixed(1)} s`);
    setText('sim-rate', describeSpeed(app.clock, params.paused));
    setText('render-size', describeRenderScale(app));
    setText('gpu-time', formatSpanTimes(app.profiler));
    // Eager while paused: a single step shows its numbers at once.
    if (!diagBusy && diagDue.due(g.sim.frame, params.paused)) {
      diagBusy = true;
      runDiagnostics(r, g)
        // Released while it was read (page closed, device lost): nothing to report.
        .catch((error: unknown) => { if (app.resources === r) console.error('diagnostics failed', error); })
        .finally(() => { diagBusy = false; });
    }
    if (toolDue.due(session.scenarios[session.editing].log.store.length, params.paused)) deps.refreshTool();
  }

  async function runDiagnostics(r: SliceGpu, g: ScenarioGpu): Promise<void> {
    const sample = await sampleFieldDiagnostics(
      r.device, g.diagnostics, g.sim.getFields(), g.drops, windVector(params).x,
    );
    const nanEl = $('nan-status');
    if (sample.hasNaN) {
      nanEl.textContent = 'NaN DETECTED';
      nanEl.classList.add('bad');
      deps.notifyInstability('Non-finite field values detected.');
    } else {
      nanEl.textContent = 'fields finite';
      nanEl.classList.remove('bad');
      setText('t-range', `${sample.minTemperature.toFixed(2)} … ${sample.maxTemperature.toFixed(2)} °C`);
      setText('max-speed', `${Math.sqrt(sample.maxSpeedSquared).toFixed(2)} m/s`);
      setTextClass('max-speed', 'bad', sample.maxSpeedSquared > 3600);
      setText('max-divergence', `${sample.maxDivergence.toExponential(2)} /s`);
    }
    setText('emitted', sample.emitted.toLocaleString());
  }

  return { step, draw, updateHud, bindSamples };
}
