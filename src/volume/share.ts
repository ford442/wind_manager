import { bindShareControls, copyText, showShareStatus } from '../ui/share';
import { $button, asyncListener } from '../ui/dom';
import type { YardCamera } from './camera';
import type { VolumeFields } from './fields';
import type { VolumeParams } from './params';
import { YardReplay } from './replay';
import {
  YARD_HASH_PREFIX, applyCameraPose, applyYardState, decodeYardHash, encodeYardHash, importYardJson,
  replayAdjustments, serializeYard, yardJson, type SavedYard,
} from './state';

/**
 * The yard's share panel (*Copy link*, *Copy replay link*, JSON export and
 * import) and the run's replay log. What a link or file holds is in
 * src/volume/state.ts; this module puts it on the running page.
 */
export interface YardShare {
  /** Apply the link the page was opened with, once; false if there is none to apply. */
  startFromLink: () => boolean;
  /** At every sim reset: record from here; a replay that had started ends. */
  restart: () => void;
  /** Before stepping `frame`: play the changes recorded for it. */
  play: (frame: number) => void;
  /** Before stepping `frame`: record what changed. */
  record: (frame: number) => void;
  /** A replay log is loaded and playing. */
  replaying: () => boolean;
  /** The run so far as a replay link; null before there is a run. */
  replayLink: () => { url: string; seed: number; frames: number; changes: number; truncated: boolean } | null;
}

export function setupYardShare(
  params: VolumeParams,
  camera: YardCamera,
  deps: {
    /** The current GPU set's buffers and frame count (null without a device). */
    resources: () => { fields: VolumeFields; sim: { frame: number } } | null;
    reset: () => void;
    /** Reallocate for the selected grid and ground (and reset); false if they do not fit. */
    rebuildGrid: () => boolean;
    /** The buffers were built for another grid or ground than `params` asks for. */
    worldChanged: (f: VolumeFields) => boolean;
    applySolids: () => Promise<void>;
    /** Write the parameters back into the controls. */
    syncUi: () => void;
  },
): YardShare {
  const replay = new YardReplay(params, camera);
  let link = location.hash.startsWith(YARD_HASH_PREFIX) ? decodeYardHash(location.hash) : null;
  /** What loading changed: stays above the replay's progress. */
  let note = '';
  let shownRemaining: number | null = null;

  /** Apply a parsed configuration and restart the run on it; returns what to tell the user. */
  function load(saved: SavedYard, adjusted: string[]): string {
    const f = deps.resources()?.fields ?? null;
    const solids = params.solidObstacles;
    const notes = [...adjusted, ...replayAdjustments(saved), ...applyYardState(params, saved)];
    if (saved.replay && saved.tier !== params.tier) {
      notes.push(`Saved on the ${saved.tier} tier: this device's droplet pool differs, so the replay will not match drop for drop`);
    }
    applyCameraPose(camera, params, saved.camera);
    replay.load(saved.replay);
    shownRemaining = replay.remaining;
    if (f && deps.worldChanged(f)) {
      if (!deps.rebuildGrid()) {
        params.gridId = f.grid.id;
        params.terrain = f.ground.kind;
        deps.reset();
        notes.push('The grid does not fit this GPU; kept the current one');
      }
    } else {
      if (params.solidObstacles !== solids) void deps.applySolids();
      deps.reset();
    }
    camera.standOnGround();
    deps.syncUi();
    note = `Loaded the yard setup.${notes.length ? ` Adjusted: ${notes.join('; ')}.` : ''}`;
    return saved.replay?.events.length
      ? `${note} Replaying ${saved.replay.events.length} recorded change(s) over ${saved.replay.frames} frames.`
      : note;
  }

  const linkFor = (state: SavedYard) => `${location.origin}${location.pathname}${location.search}${encodeYardHash(state)}`;

  bindShareControls({
    fileName: 'wind_manager-yard.json',
    json: () => yardJson(serializeYard(params, camera), true),
    link: () => linkFor(serializeYard(params, camera)),
    linked: (url) => history.replaceState(null, '', url),
    load(text) {
      const parsed = importYardJson(text);
      return 'error' in parsed ? parsed : { message: load(parsed.state, parsed.adjusted) };
    },
  });

  const replayLink: YardShare['replayLink'] = () => {
    const frames = deps.resources()?.sim.frame;
    const run = frames === undefined ? null : replay.run(frames);
    if (frames === undefined || !run) return null;
    return { url: linkFor(run.state), seed: run.state.seed, frames, changes: run.changes, truncated: run.truncated };
  };

  const replayBtn = $button('share-replay');
  replayBtn.addEventListener('click', asyncListener(async () => {
    const run = replayLink();
    if (!run) {
      showShareStatus('No run to replay yet.', true);
      return;
    }
    const ok = await copyText(run.url, replayBtn, 'Link copied!');
    history.replaceState(null, '', run.url);
    showShareStatus(
      ok
        ? `Copied: seed ${run.seed}, ${run.changes} change(s) over ${run.frames} frames` +
          `${run.truncated ? ' (log full: later changes are missing)' : ''}.`
        : 'Copy failed — copy the URL from the address bar.',
      !ok,
    );
  }, (e) => {
    console.error('replay link failed', e);
    showShareStatus(`Could not make the replay link: ${e instanceof Error ? e.message : String(e)}`, true);
  }));

  return {
    startFromLink() {
      const from = link;
      link = null;
      if (!from) return false;
      if ('error' in from) {
        showShareStatus(from.error, true);
        return false;
      }
      showShareStatus(load(from.state, from.adjusted));
      return true;
    },
    restart: () => replay.restart(),
    play(frame) {
      const solids = params.solidObstacles;
      if (!replay.advance(frame)) return;
      if (params.solidObstacles !== solids) void deps.applySolids();
      deps.syncUi();
      if (replay.remaining !== shownRemaining) {
        shownRemaining = replay.remaining;
        showShareStatus(`${note} Replaying ${replay.total} recorded change(s) · ${replay.remaining} to go.`);
      }
    },
    record: (frame) => replay.observe(frame),
    replaying: () => replay.remaining !== null,
    replayLink,
  };
}
