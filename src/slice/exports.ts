import type { GpuApp } from '../gpu/app';
import { ambientHumidity } from '../physics/params';
import { downloadText, exportName, type CompositePanel } from '../tool/capture';
import { setupExportPanel, type ExportPanel } from '../tool/exportPanel';
import { readFieldDump, type SimDump } from '../tool/fieldDump';
import type { ScenarioId, SliceGpu } from './gpu';
import type { SliceScales } from './scale';
import type { SliceSession } from './session';

/** The slice's side of the export row: both scenarios stacked, probes marked. */
export interface SliceExports extends ExportPanel {
  /** Read the fields of a scenario back from the GPU. */
  readDump: (id: ScenarioId) => Promise<SimDump>;
}

export function setupSliceExports(
  session: SliceSession,
  app: GpuApp<SliceGpu>,
  opts: { canvases: Record<ScenarioId, HTMLCanvasElement>; harness: boolean; scales: SliceScales },
): SliceExports {
  const time = (): number => {
    const g = session.gpuOf(session.editing) ?? app.resources?.a;
    return g?.sim.time ?? 0;
  };

  function panels(): CompositePanel[] {
    return session.active().map((id) => {
      const c = opts.canvases[id];
      const p = session.paramsOf(id);
      return {
        source: c,
        label: session.compare ? `Scenario ${id}` : undefined,
        color: session.scenarios[id].color,
        marks: session.probes.list.map((pr) => ({
          x: (pr.x / p.domainW) * c.width,
          y: (1 - pr.y / p.domainH) * c.height,
          label: pr.id.toUpperCase(),
        })),
      };
    });
  }

  function csv(): string {
    const ids = session.active();
    for (const id of ids) {
      const s = session.scenarios[id];
      if (s.log.store.length === 0) continue;
      downloadText(s.log.store.toCsv(), exportName(`probes-${id}`, session.gpuOf(id)?.sim.time ?? 0, 'csv'));
    }
    return `CSV: ${ids.map((id) => `${id} ${session.scenarios[id].log.store.length} rows`).join(', ')}.`;
  }

  async function readDump(id: ScenarioId): Promise<SimDump> {
    const r = app.resources;
    const g = session.gpuOf(id);
    if (!r || !g) throw new Error('No GPU fields to export yet.');
    const p = session.paramsOf(id);
    const f = g.sim.getFields();
    return readFieldDump(r.device, f, f.p0, 2, () => ({
      n: [p.nx, p.ny, 1],
      h: [p.domainW / p.nx, p.domainH / p.ny, 1],
      tAmb: p.tAmb,
      qAmb: ambientHumidity(p),
      time: g.sim.time,
    }));
  }

  const exports = setupExportPanel({
    panels,
    legends: opts.scales.legends,
    footer: () => `wind_manager · t = ${time().toFixed(2)} s · seed ${session.params.seed}`,
    time,
    name: () => (session.compare ? 'AB' : 'A'),
    csv,
    vtk: async () => {
      const dump = await readDump(session.editing);
      return { dump, title: `wind_manager slice scenario ${session.editing}`, name: `fields-${session.editing}` };
    },
    stills: !opts.harness,
    stillStatus: () => (app.state === 'running' ? 'Capturing the next frame…' : 'The PNG is taken at the next rendered frame.'),
    recordingNote: 'frames are captured as they render',
  });

  return {
    get recording() {
      return exports.recording;
    },
    capture: exports.capture,
    readDump,
  };
}
