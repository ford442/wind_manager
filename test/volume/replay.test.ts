import { describe, expect, it } from 'vitest';
import { YardCamera } from '../../src/volume/camera';
import { airEmitter, defaultVolumeParams, waterEmitter, type VolumeParams } from '../../src/volume/params';
import { EXAMPLE_SCENES } from '../../src/scene/defaults';
import { normalizeObject } from '../../src/scene/objects';
import { YardReplay } from '../../src/volume/replay';
import { decodeYardHash, encodeYardHash, applyYardState, serializeYard, type SavedYard } from '../../src/volume/state';

/** What the solver and renderer read, without the viewer's camera and the emitter ids. */
function seen(p: VolumeParams): unknown {
  const { camera: _camera, ...rest } = serializeYard(p, new YardCamera());
  return { ...rest, emitters: rest.emitters.map(({ id: _id, ...e }) => e) };
}

/** The edits a user makes, by the frame they land before. */
const EDITS: Record<number, (p: VolumeParams) => void> = {
  0: (p) => { p.sunElevationDeg = 12; },
  3: (p) => { p.windSpeed = 4; p.windFromDeg = 90; },
  4: (p) => { p.emitters[0]!.speed = 9; },
  7: (p) => { p.emitters.push(airEmitter(4, 4)); },
  9: (p) => { p.emitters.splice(0, 1); },
  12: (p) => { p.solidObstacles = false; p.showThermal = true; p.emitters[0]!.x = 6; },
  13: (p) => { p.emitters = [waterEmitter(10, 10)]; },
  14: (p) => { p.scene = EXAMPLE_SCENES[2]!.yard.map(normalizeObject); },
  16: (p) => { p.scene = p.scene!.slice(1); },
  17: (p) => { p.scene = null; },
};
const FRAMES = 20;

function start(): { p: VolumeParams; replay: YardReplay; camera: YardCamera } {
  const p = defaultVolumeParams();
  p.emitters = [waterEmitter(8, 8), airEmitter(5, 5)];
  const camera = new YardCamera();
  return { p, camera, replay: new YardReplay(p, camera) };
}

function record(): { frames: unknown[]; link: SavedYard } {
  const { p, camera, replay } = start();
  replay.restart();
  const frames: unknown[] = [];
  for (let f = 0; f < FRAMES; f++) {
    EDITS[f]?.(p);
    expect(replay.advance(f)).toBe(false);
    replay.observe(f);
    frames.push(seen(p));
  }
  camera.yaw = 1.5;
  return { frames, link: replay.run(FRAMES)!.state };
}

/** A page opened on `link`, as src/volume/share.ts loads it. */
function open(link: SavedYard): { p: VolumeParams; replay: YardReplay } {
  const parsed = decodeYardHash(encodeYardHash(link));
  if ('error' in parsed) throw new Error(parsed.error);
  expect(parsed.adjusted).toEqual([]);
  const p = defaultVolumeParams();
  const replay = new YardReplay(p, new YardCamera());
  applyYardState(p, parsed.state);
  replay.load(parsed.state.replay);
  replay.restart();
  return { p, replay };
}

describe('yard replay', () => {
  it('plays a recorded run back frame for frame', () => {
    const { frames, link } = record();
    expect(link.replay!.frames).toBe(FRAMES);
    expect(link.replay!.events.map((e) => e.f)).toEqual([0, 3, 4, 7, 9, 12, 13, 14, 16, 17]);
    expect(link.camera.yaw).toBe(1.5);
    const { p, replay } = open(link);
    expect(replay.total).toBe(10);
    for (let f = 0; f < FRAMES; f++) {
      replay.advance(f);
      replay.observe(f);
      expect(seen(p), `frame ${f}`).toEqual(frames[f]);
    }
    expect(replay.remaining).toBe(0);
    // Played changes are recorded too: the link of the replayed run is the same run.
    expect(replay.run(FRAMES)!.state.replay).toEqual(link.replay);
  });

  it('changes the sources a run already has in place', () => {
    const { p, replay } = open(record().link);
    // The solver keeps each source's fractional emission by object.
    const [hose, fan] = p.emitters;
    for (let f = 0; f <= 4; f++) replay.advance(f);
    expect(p.emitters[0]).toBe(hose);
    expect(p.emitters[1]).toBe(fan);
    expect(hose!.speed).toBe(9);
    replay.advance(9);
    expect(p.emitters[0]).toBe(fan);
  });

  it('never replays a change of grid, terrain or camera', () => {
    const { p, replay } = open({
      ...record().link,
      replay: { frames: 2, events: [{ f: 0, set: { gridId: 'fine', terrain: 'hill', terrainRise: 3, tier: 'low', camera: null, tAmb: 20 } }] },
    });
    const { gridId, terrain, terrainRise, tier } = p;
    replay.advance(0);
    expect(p).toMatchObject({ gridId, terrain, terrainRise, tier, tAmb: 20 });
  });

  it('ends a started replay at the next reset, and starts a loaded one at it', () => {
    const { link } = record();
    const { replay } = open(link);
    // A second reset before the first frame (a grid rebuild) keeps the log.
    replay.restart();
    expect(replay.remaining).toBe(10);
    replay.advance(0);
    replay.restart();
    expect(replay.remaining).toBeNull();
    replay.load(link.replay);
    expect(replay.remaining).toBeNull();
    replay.restart();
    expect(replay.remaining).toBe(10);
    replay.load(undefined);
    replay.restart();
    expect(replay.remaining).toBeNull();
  });
});
