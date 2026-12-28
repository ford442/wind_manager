import { instrumentsCpu } from '../instruments/cpu';
import { windVector } from '../physics/wind';
import { triggerBurst } from '../sim/burst';
import type { GpuApp } from '../gpu/app';
import { textureToPngDataUrl } from '../gpu/readback';
import { syncBurstUI } from '../ui/burst';
import type { SliceToolHarness } from '../sliceHarness';
import type { SliceExports } from './exports';
import type { SliceGpu } from './gpu';
import type { SlicePanel } from './panel';
import type { ReplayController } from './replay';
import type { ScenarioControl } from './scenarios';
import { instrumentSource, type SliceSession } from './session';

/** The measure & compare tool as `?harness` scripts drive it (`window.__wmSlice.tool`). */
export function createToolHarness(deps: {
  session: SliceSession;
  app: GpuApp<SliceGpu>;
  scenarios: ScenarioControl;
  panel: SlicePanel;
  replay: ReplayController;
  exports: SliceExports;
  /** A burst was triggered on the edited scenario: the replay log needs the frame. */
  recordBurst: () => void;
}): SliceToolHarness {
  const { session, app, scenarios, panel, replay, exports, recordBurst } = deps;
  const { params, probes, settings } = session;
  return {
    setProbes: (defs) => probes.set(defs),
    async drain() {
      const r = app.resources;
      if (!r) return;
      await Promise.all([r.a.instruments.drain(), r.b?.instruments.drain()]);
      panel.refresh();
    },
    csv: (id = 'A') => session.scenarios[id].log.store.toCsv(),
    columns: (id = 'A') => session.scenarios[id].log.store.columns().map((c) => c.key),
    chart: (name) => panel.chart(name),
    setProbeQuantity: (q) => panel.setProbeQuantity(q),
    compare: (on) => scenarios.setCompare(on),
    edit: (id) => scenarios.setEditing(id),
    replayLink: (id) => replay.link(id),
    latestRaw: (id = 'A') => session.scenarios[id].lastRaw,
    async cpuRecord(id = 'A') {
      const d = await exports.readDump(id);
      const p = session.paramsOf(id);
      return instrumentsCpu(
        { dim: 2, n: d.n, h: d.h, vel: d.vel, T: d.T, q: d.q, mask: d.mask, groundRow: d.groundRow, tAmb: d.tAmb, qAmb: d.qAmb, wind: windVector(p) },
        instrumentSource(p), settings, probes.list,
      );
    },
    async snapshotB() {
      const r = app.resources;
      if (!r?.targetB.texture) throw new Error('scenario B is not running');
      return textureToPngDataUrl(r.device, r.targetB.texture);
    },
    replayRemaining: () => replay.remaining,
    burst() {
      if (!triggerBurst(params)) return;
      recordBurst();
      syncBurstUI(params);
    },
  };
}
