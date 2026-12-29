import { describe, expect, it } from 'vitest';
import { EXAMPLE_SCENES, defaultSliceScene, defaultYardScene, newObject } from '../../src/scene/defaults';
import {
  BOX_KINDS, MAX_OBJECTS, MAX_YARD_TREES, SIZE_LIMITS, footprintHalf, normalizeObject, objectName, parseScene, sceneKey,
  type BoxObject, type ModelObject,
} from '../../src/scene/objects';

const model: ModelObject = {
  kind: 'model', x: 10, z: 6, yaw: 45, model: '1z-0123456789abcdef', name: 'shed.glb', scale: 0.25, size: [4, 2, 3], solid: [0, 2],
};
const json = (v: unknown): unknown => JSON.parse(JSON.stringify(v));

describe('normalizeObject', () => {
  it('is its own fixed point, and survives JSON exactly', () => {
    let seed = 11;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (let n = 0; n < 500; n++) {
      const raw: BoxObject = {
        kind: BOX_KINDS[n % 5]!, x: rnd() * 60 - 10, z: rnd() * 30 - 5, yaw: rnd() * 1000 - 500,
        w: rnd() * 40, h: rnd() * 10, d: rnd() * 40, y: rnd() * 9 - 1, style: Math.floor(rnd() * 8) - 1,
      };
      const o = normalizeObject(raw);
      expect(normalizeObject(o)).toEqual(o);
      expect(json(o)).toEqual(o);
      if (o.kind !== 'model') for (const k of ['w', 'h', 'd'] as const) {
        expect(o[k]).toBeGreaterThanOrEqual(SIZE_LIMITS[o.kind][k][0]);
        expect(o[k]).toBeLessThanOrEqual(SIZE_LIMITS[o.kind][k][1]);
      }
      expect(o.yaw).toBeGreaterThanOrEqual(0);
      expect(o.yaw).toBeLessThan(360);
    }
    expect(normalizeObject(normalizeObject({ ...model, scale: 1 / 3 }))).toEqual(normalizeObject({ ...model, scale: 1 / 3 }));
  });

  it('keeps a trunk round and only blocks off the ground', () => {
    const t = normalizeObject({ ...newObject('tree', 'yard', 5, 5), w: 0.3, d: 1, y: 2 });
    expect(t).toMatchObject({ w: 0.3, d: 0.3, y: 0 });
    expect(normalizeObject({ ...newObject('block', 'yard', 5, 5), y: 2 })).toMatchObject({ y: 2 });
  });
});

describe('footprintHalf', () => {
  it('swaps the sides exactly at quarter turns', () => {
    const wall = newObject('wall', 'yard', 5, 5);
    expect(footprintHalf(wall)).toEqual([2, 0.2]);
    expect(footprintHalf({ ...wall, yaw: 90 })).toEqual([0.2, 2]);
    expect(footprintHalf({ ...wall, yaw: 45 })[0]).toBeCloseTo(2.2 / Math.SQRT2, 10);
  });
});

describe('parseScene', () => {
  it('gives back every scene of both apps as it was saved', () => {
    for (const s of EXAMPLE_SCENES) {
      for (const app of ['slice', 'yard'] as const) {
        const scene = s[app].map(normalizeObject);
        expect(parseScene(json(scene), app)).toEqual({ scene, notes: [] });
      }
    }
    expect(parseScene(json([normalizeObject(model)]), 'yard')).toEqual({ scene: [normalizeObject(model)], notes: [] });
    expect(parseScene([], 'yard')).toEqual({ scene: [], notes: [] });
  });

  it('reads a state from before there were scenes as the default scene', () => {
    expect(parseScene(undefined, 'slice')).toEqual({ scene: null, notes: [] });
    expect(parseScene(null, 'yard')).toEqual({ scene: null, notes: [] });
  });

  it('drops what is not an object of the scene and says so', () => {
    const good = normalizeObject(newObject('house', 'yard', 8, 8));
    const bad = [
      7, null, 'house', {}, { ...good, kind: 'castle' }, { ...good, x: '8' }, { ...good, w: null }, { ...good, h: Infinity },
      { ...model, model: '../../etc/passwd' }, { ...model, size: [1, 2] }, { ...model, size: [1, 2, -1] }, { ...model, scale: 'big' },
    ];
    const r = parseScene([...bad, good], 'yard');
    expect(r.scene).toEqual([good]);
    expect(r.notes).toEqual([`${bad.length} scene object(s) could not be read and were left out.`]);
    expect(parseScene('houses', 'yard')).toEqual({ scene: null, notes: ['The saved scene is not a list: the default scene was loaded.'] });
    // The slice has no imported models.
    expect(parseScene([model], 'slice')).toMatchObject({ scene: [], notes: [expect.stringMatching(/1 scene object/)] });
  });

  it('caps the number of objects, trees and models, and cleans names', () => {
    const block = normalizeObject(newObject('block', 'yard', 8, 8));
    expect(parseScene(Array(MAX_OBJECTS + 3).fill(block), 'slice')).toMatchObject({ notes: ['3 scene object(s) over the limit were left out.'] });
    const trees = Array(MAX_YARD_TREES + 1).fill(newObject('tree', 'yard', 8, 8));
    expect(parseScene(trees, 'yard').scene).toHaveLength(MAX_YARD_TREES);
    expect(parseScene(trees, 'slice').scene).toHaveLength(MAX_YARD_TREES + 1);
    expect(parseScene(Array(6).fill(model), 'yard').scene).toHaveLength(4);
    const r = parseScene([{ ...model, name: `a\u202e\n${'x'.repeat(200)}`, solid: [3, 1, 1, -2, 1.5, 'x', 1e9] }], 'yard').scene![0] as ModelObject;
    expect(r.name).toBe(`a${'x'.repeat(79)}`);
    expect(r.solid).toEqual([1, 3]);
  });
});

describe('scene keys and names', () => {
  it('compares scenes by content', () => {
    const a = defaultYardScene();
    expect(sceneKey(a)).toBe(sceneKey(defaultYardScene()));
    expect(sceneKey(null)).toBe('');
    expect(sceneKey([])).not.toBe('');
  });
  it('numbers objects among their kind', () => {
    const scene = [...defaultSliceScene(32, 8), model];
    expect(scene.map((_, i) => objectName(scene, i))).toEqual([
      'House 1', 'House 2', 'House 3', 'Tree 1', 'Tree 2', 'Tree 3', 'Tree 4', 'Tree 5', 'Model 1 (shed.glb)',
    ]);
  });
});
