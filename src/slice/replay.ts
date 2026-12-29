import type { Params } from '../sim/params';
import { applySavedState, parseSavedState, serializeState, shareableUrl, type SavedState } from '../sim/state';
import type { ReplayEvent, ReplayPlayer } from '../sim/replay';
import { triggerBurst } from '../sim/burst';
import { savedScales } from '../scale/fields';
import { $button, asyncListener, setText } from '../ui/dom';
import type { ScenarioGpu, ScenarioId, SliceGpu } from './gpu';
import type { SliceSession } from './session';

/**
 * The slice's replay links: playing the one the page was opened with (into
 * scenario A) and copying the current run's.
 */
export interface ReplayController {
  /** A replay link was loaded and has not been ended by a reset. */
  readonly playing: boolean;
  /** Recorded changes still to replay (null: not replaying). */
  readonly remaining: number | null;
  /** A reset after the replay started ends it: what follows is a new run. */
  endIfBegun: () => void;
  /** Apply the recorded changes due before scenario A's next frame. */
  advance: (r: SliceGpu, g: ScenarioGpu, p: Params) => void;
  /** The replay link of a scenario's current run. */
  link: (id?: ScenarioId) => string | null;
}

export function setupReplay(
  session: SliceSession,
  loaded: ReplayPlayer<SavedState> | null,
  hooks: { syncAllUI: () => void },
): ReplayController {
  let player = loaded;

  function setStatus(msg?: string): void {
    const text = msg ?? (player
      ? `Replaying ${player.log.events.length} recorded change(s) · ${player.remaining} to go`
      : '');
    setText('replay-status', text);
  }

  function applyEvent(r: SliceGpu, g: ScenarioGpu, p: Params, ev: ReplayEvent): void {
    if (ev.set && player) {
      const parsed = parseSavedState(player.patched(serializeState(p), ev));
      if ('state' in parsed) {
        const solid = p.solidObstacles;
        applySavedState(p, parsed.state, { exact: true });
        if (p.solidObstacles !== solid) g.sim.getFields().writeSolids(r.device.queue, p);
        if (p === session.params) hooks.syncAllUI();
      }
    }
    if (ev.burst) triggerBurst(p);
  }

  function link(id: ScenarioId = session.editing): string | null {
    const s = session.scenarios[id];
    const g = session.gpuOf(id);
    if (!s.base || !g) return null;
    // The colour ranges as they are now: how the run is looked at, not part of it.
    const scales = savedScales(session.scales);
    return shareableUrl({ ...s.base, ...(scales && { scales }), replay: s.recorder.log(g.sim.frame) });
  }

  const copyLink = async (): Promise<void> => {
    const url = link();
    if (!url) return;
    const s = session.scenarios[session.editing];
    try {
      await navigator.clipboard.writeText(url);
      setStatus(`Copied: seed ${session.params.seed}, ${s.recorder.count} change(s) over ${session.gpuOf(session.editing)?.sim.frame ?? 0} frames` +
        (s.recorder.truncated ? ' (log full: later changes are missing)' : ''));
    } catch {
      setStatus('Clipboard unavailable: copy the link from the prompt.');
      window.prompt('Replay link', url);
    }
  };
  $button('replay-link').addEventListener('click', asyncListener(copyLink, (e) => {
    console.error('replay link failed', e);
    setStatus(`Could not make the replay link: ${e instanceof Error ? e.message : String(e)}`);
  }));
  setStatus();

  return {
    get playing() {
      return player !== null;
    },
    get remaining() {
      return player?.remaining ?? null;
    },
    endIfBegun() {
      if (!player?.begun) return;
      player = null;
      setStatus();
    },
    advance(r, g, p) {
      if (!player) return;
      for (const ev of player.take(g.sim.frame)) applyEvent(r, g, p, ev);
      if (player?.remaining === 0) setStatus();
    },
    link,
  };
}
