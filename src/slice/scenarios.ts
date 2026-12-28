import { createFields } from '../sim/fields';
import { SLICE_TIERS, applySliceTier } from '../sim/tiers';
import { serializeState, type ApplyStateResult } from '../sim/state';
import type { Tier } from '../gpu/tiers';
import { syncBurstUI } from '../ui/burst';
import { syncEmitterPanelUI } from '../ui/emitterPanel';
import { $, $button, $input } from '../ui/dom';
import { attachScenarioB, buildScenarioGpu, destroyScenarioGpu, detachScenarioB, type ScenarioId, type SliceGpu, type TargetB } from './gpu';
import type { ReplayController } from './replay';
import type { SliceSession } from './session';

/**
 * Running the scenarios: A/B on and off, which one the panel edits, grid
 * rebuilds, and resets. Both scenarios restart together so their clocks match.
 */

/** What the rest of the page does when the scenarios change. */
export interface ScenarioHooks {
  syncAllUI: () => void;
  renderMarkers: () => void;
  refreshTool: () => void;
  /** Route a new scenario's instrument samples into its log. */
  bindSamples: (r: SliceGpu) => void;
  /** The edited state changed: the share link follows. */
  notifyShare: () => void;
}

export interface ScenarioControl {
  /** Build scenario B on `r`; false if a later A/B switch overtook the build. */
  attachB: (r: SliceGpu) => Promise<boolean>;
  setCompare: (on: boolean) => Promise<void>;
  setEditing: (id: ScenarioId) => void;
  /** Copy the edited scenario's settings into the other one (same seed included), restart both. */
  copyToOther: () => void;
  /** Rebuild the edited scenario's grid if needed, then reset. No-op without a device. */
  applySimulationChanges: (result?: ApplyStateResult) => void;
  /** Restart every running scenario from t = 0 (they stay in step). */
  resetSim: () => void;
  pauseSim: () => void;
  /** Both scenarios on the device's tier; the advanced panel's grid sliders stop at its largest grid. */
  applyTier: (tier: Tier) => void;
}

export function createScenarios(
  session: SliceSession,
  deps: {
    resources: () => SliceGpu | null;
    target: TargetB;
    wraps: Record<ScenarioId, HTMLElement>;
    replay: ReplayController;
    hooks: ScenarioHooks;
  },
): ScenarioControl {
  const { params } = session;
  const { resources, wraps, replay, hooks } = deps;
  /** Counts builds of scenario B: only the latest one may be attached. */
  let builds = 0;

  async function attachB(r: SliceGpu): Promise<boolean> {
    const build = ++builds;
    const b = await buildScenarioGpu(r.device, r.format, session.paramsOf('B'), 'B');
    // Switched off (or off and on again) while it was being built.
    if (build !== builds || !session.compare || r.b) {
      destroyScenarioGpu(b);
      return false;
    }
    attachScenarioB(r, b, deps.target);
    return true;
  }

  async function setCompare(on: boolean): Promise<void> {
    if (on === session.compare) return;
    if (!on && session.editing === 'B') setEditing('A');
    if (on) {
      // B starts as a copy of A.
      session.stash = structuredClone(params);
      session.stash.paused = params.paused;
    }
    session.compare = on;
    wraps.B.hidden = !on;
    $('canvases').classList.toggle('comparing', on);
    $button('edit-b').disabled = !on;
    $button('ab-copy').disabled = !on;
    $input('ab-toggle').checked = on;
    const r = resources();
    if (on && r && !r.b) {
      if (!(await attachB(r))) return;
      hooks.bindSamples(r);
    } else if (!on && r) {
      detachScenarioB(r);
    }
    resetSim();
    hooks.renderMarkers();
    hooks.refreshTool();
  }

  function setEditing(id: ScenarioId): void {
    if (id === session.editing || (id === 'B' && !session.compare)) return;
    const paused = params.paused;
    const edited = structuredClone(params);
    Object.assign(params, structuredClone(session.stash));
    session.stash = edited;
    params.paused = paused;
    session.stash.paused = paused;
    session.editing = id;
    $button('edit-a').classList.toggle('active', id === 'A');
    $button('edit-b').classList.toggle('active', id === 'B');
    wraps.A.classList.toggle('editing', id === 'A');
    wraps.B.classList.toggle('editing', id === 'B');
    hooks.syncAllUI();
    hooks.notifyShare();
  }

  /** Rebuild a scenario's grid buffers if its nx×ny changed (or `force`). */
  function syncGrid(id: ScenarioId, force: boolean): void {
    const r = resources();
    const g = session.gpuOf(id);
    if (!r || !g) return;
    const p = session.paramsOf(id);
    const fields = g.sim.getFields();
    if (!force && fields.n === p.nx * p.ny) return;
    fields.destroy();
    const next = createFields(r.device, p);
    g.instruments.setFields(next, g.sim.params);
    g.readout.bind(g.sim.params);
    g.sim.setFields(next);
    g.renderer.rebuildBindGroups(next);
    g.diagnostics.resize(r.device, p.nx * p.ny);
  }

  function copyToOther(): void {
    session.stash = structuredClone(params);
    syncGrid(session.editing === 'A' ? 'B' : 'A', false);
    resetSim();
  }

  function applySimulationChanges(result?: ApplyStateResult): void {
    if (!resources()) return;
    syncGrid(session.editing, Boolean(result?.needsGridRebuild));
    resetSim();
    syncEmitterPanelUI(params);
    syncBurstUI(params);
    hooks.renderMarkers();
  }

  function resetSim(): void {
    const r = resources();
    replay.endIfBegun();
    for (const id of session.active()) {
      const s = session.scenarios[id];
      const g = session.gpuOf(id);
      const p = session.paramsOf(id);
      s.log.clear();
      s.log.setProbes(session.probes.list);
      s.lastRaw = null;
      s.base = serializeState(p);
      s.recorder.restart(s.base);
      if (!g || !r) continue;
      g.sim.reset(p);
      g.env.reset();
      g.instruments.reset(r.device.queue);
    }
    hooks.refreshTool();
  }

  function pauseSim(): void {
    params.paused = true;
    session.stash.paused = true;
    $button('pause').textContent = 'Resume';
  }

  function applyTier(tier: Tier): void {
    applySliceTier(params, tier);
    applySliceTier(session.stash, tier);
    $input('adv-nx').max = String(SLICE_TIERS[tier].maxNx);
    $input('adv-ny').max = String(SLICE_TIERS[tier].maxNy);
  }

  return { attachB, setCompare, setEditing, copyToOther, applySimulationChanges, resetSim, pauseSim, applyTier };
}
