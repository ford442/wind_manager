import type { Params } from '../sim/params';
import { GRID_KEYS, type SavedState } from '../sim/state';
import { ReplayRecorder } from '../sim/replay';
import { DEFAULT_INSTRUMENT_SETTINGS, type InstrumentSettings, type RawRecord } from '../instruments/layout';
import { InstrumentLog } from '../instruments/log';
import { SCENARIO_COLORS } from '../tool/charts';
import { ProbeSet } from '../tool/probesUi';
import type { ScaleSettings } from '../scale/fields';
import type { ScenarioGpu, ScenarioId, SliceGpu } from './gpu';

/** CPU-side state of a scenario: survives device rebuilds. */
export class ScenarioState {
  readonly log: InstrumentLog;
  readonly recorder = new ReplayRecorder<SavedState>(GRID_KEYS);
  /** The state at the last reset: the start of the run a replay link reproduces. */
  base: SavedState | null = null;
  lastRaw: RawRecord | null = null;
  wasBursting = false;
  constructor(readonly id: ScenarioId, readonly color: string, froudeK: () => number) {
    this.log = new InstrumentLog(2, froudeK);
  }
}

/**
 * What the slice page is running, apart from the GPU: one scenario, or two side
 * by side. The panel edits one at a time: `params` holds the edited one and the
 * other waits in `stash`.
 */
export interface SliceSession {
  readonly params: Params;
  stash: Params;
  compare: boolean;
  editing: ScenarioId;
  readonly settings: InstrumentSettings;
  readonly probes: ProbeSet;
  /** Colour ranges, per field: one set for both scenarios. Change in place. */
  readonly scales: ScaleSettings;
  readonly scenarios: Record<ScenarioId, ScenarioState>;
  paramsOf: (id: ScenarioId) => Params;
  /** The scenarios that run. */
  active: () => ScenarioId[];
  gpuOf: (id: ScenarioId) => ScenarioGpu | null;
}

export function createSession(params: Params, resources: () => SliceGpu | null): SliceSession {
  const settings: InstrumentSettings = { ...DEFAULT_INSTRUMENT_SETTINGS };
  const s: SliceSession = {
    params,
    stash: structuredClone(params),
    compare: false,
    editing: 'A',
    settings,
    probes: new ProbeSet(),
    scales: {},
    scenarios: {
      A: new ScenarioState('A', SCENARIO_COLORS.A, () => settings.froudeK),
      B: new ScenarioState('B', SCENARIO_COLORS.B, () => settings.froudeK),
    },
    paramsOf: (id) => (id === s.editing ? params : s.stash),
    active: () => (s.compare ? ['A', 'B'] : ['A']),
    gpuOf(id) {
      const r = resources();
      if (!r) return null;
      return id === 'A' ? r.a : r.b;
    },
  };
  return s;
}

/** Fronts are measured from the first water emitter. */
export function instrumentSource(p: Params): [number, number, number] | null {
  const em = p.emitters.find((e) => e.type === 'water');
  return em ? [em.x, em.y, 0] : null;
}
