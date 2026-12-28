import { ReplayPlayer, ReplayRecorder, type ReplayLog } from '../sim/replay';
import type { YardCamera } from './camera';
import type { VolumeParams } from './params';
import {
  YARD_REPLAY_IGNORE, applyYardState, cameraPose, parseYardState, serializeYard, type SavedYard,
} from './state';

/**
 * The yard's run as a replay log: every run is recorded from its reset, and a
 * loaded log is played back into the parameters, both keyed by sim frame
 * (src/sim/replay.ts). The camera is the viewer's: a link carries the pose it
 * was copied at, not the path that led there.
 */
export class YardReplay {
  private readonly recorder = new ReplayRecorder<SavedYard>(YARD_REPLAY_IGNORE);
  private player: ReplayPlayer<SavedYard> | null = null;
  private queued: ReplayPlayer<SavedYard> | null = null;
  /** The state at the last reset: the start of the run a replay link reproduces. */
  private base: SavedYard | null = null;

  constructor(private readonly p: VolumeParams, private readonly camera: YardCamera) {}

  /** The log the next reset starts playing (none: a run of its own). */
  load(log: ReplayLog | undefined): void {
    this.queued = log?.events.length ? new ReplayPlayer<SavedYard>(log, YARD_REPLAY_IGNORE) : null;
    this.player = null;
  }

  /** At every sim reset: record from here. A replay that had started ends. */
  restart(): void {
    if (this.player?.begun) this.player = null;
    if (this.queued) {
      this.player = this.queued;
      this.queued = null;
    }
    this.base = serializeYard(this.p, this.camera);
    this.recorder.restart(this.base);
  }

  /** Recorded changes still to play (null: not replaying). */
  get remaining(): number | null {
    return this.player?.remaining ?? null;
  }

  get total(): number {
    return this.player?.log.events.length ?? 0;
  }

  /**
   * Put the changes recorded for `frame` (and earlier) on the parameters.
   * Call before stepping `frame`; false when nothing was due.
   */
  advance(frame: number): boolean {
    const player = this.player;
    if (!player) return false;
    const events = player.take(frame);
    for (const ev of events) {
      if (!ev.set) continue;
      const parsed = parseYardState(player.patched(serializeYard(this.p, this.camera), ev));
      if ('state' in parsed) applyYardState(this.p, parsed.state);
    }
    return events.length > 0;
  }

  /** Log what changed since the last call (call before stepping `frame`). */
  observe(frame: number): void {
    this.recorder.observe(frame, serializeYard(this.p, this.camera));
  }

  /** The current run for a replay link: its start, its changes and the view it is seen from. */
  run(frames: number): { state: SavedYard; changes: number; truncated: boolean } | null {
    if (!this.base) return null;
    return {
      state: { ...this.base, camera: cameraPose(this.camera), replay: this.recorder.log(frames) },
      changes: this.recorder.count,
      truncated: this.recorder.truncated,
    };
  }
}
