import { DOMAIN, LAYOUT, SOLID_GEOMETRY } from '../render/sceneData';
import type { BoxObject, Scene } from './objects';

/**
 * The built-in layouts as scenes: `LAYOUT` (src/render/sceneData.ts) placed in
 * each app's domain. These are what `scene: null` means, and what the first
 * edit starts from.
 */

/** Trunk diameter (m) of a built-in tree: its distance band's, scaled by its distance. */
export function layoutTrunkWidth(depth: number): number {
  const w = SOLID_GEOMETRY.trunkWidth;
  return (depth > 0.85 ? w.near : depth > 0.7 ? w.mid : w.far) * depth;
}

/**
 * The slice's layout for a domain `W` × `H` m: houses first, then trees, the
 * solid ids they always had. Positions are fractions of the domain, so these
 * are not rounded.
 */
export function defaultSliceScene(W: number, H: number): BoxObject[] {
  const houses = LAYOUT.houses.map((hd, style): BoxObject => ({
    kind: 'house', x: hd.xFrac * W, z: 0, yaw: 0, w: hd.wFrac * W, h: hd.hFrac * H, d: 1, y: 0, style,
  }));
  const trees = LAYOUT.trees.map((td, style): BoxObject => {
    const w = layoutTrunkWidth(td.depth);
    return { kind: 'tree', x: td.xFrac * W, z: 0, yaw: 0, w, h: td.height * td.depth, d: w, y: 0, style };
  });
  return [...houses, ...trees];
}

/** The back fence of the default yard: along z = 1.2 m, clear of the open ends. */
export const YARD_FENCE = { z: 1.2, inset: 1.4, h: 1.8, d: 0.05 } as const;

/** Cells (m) the yard's built-in houses are snapped to: the default grid's. */
const YARD_CELL = 1 / 3;
const YARD_EDGE = 3;

/**
 * The yard's layout: houses (on the default grid's ⅓ m cells), trees and the
 * back fence, in the order `public/models/yard.glb` has them (built from this
 * list by tools/yardAsset.ts), so the solid ids are the same either way.
 */
export function defaultYardScene(): BoxObject[] {
  const { w: W, h: H, d: D } = DOMAIN;
  const span = (centre: number, size: number, length: number): [number, number] => {
    const n = Math.round(length / YARD_CELL);
    const snap = (v: number) => Math.max(YARD_EDGE, Math.min(n - YARD_EDGE, Math.round(v / YARD_CELL)));
    const a = snap(centre - size / 2);
    return [a * YARD_CELL, Math.max(a + 1, snap(centre + size / 2)) * YARD_CELL];
  };
  const maxRows = Math.round(H / YARD_CELL) - YARD_EDGE - 1;
  const houses = LAYOUT.houses.map((hd, style): BoxObject => {
    const [x0, x1] = span(hd.xFrac * W, hd.wFrac * W, W);
    const [z0, z1] = span(hd.zFrac * D, hd.dFrac * D, D);
    const h = Math.max(1, Math.min(maxRows, Math.round((hd.hFrac * H) / YARD_CELL))) * YARD_CELL;
    return { kind: 'house', x: (x0 + x1) / 2, z: (z0 + z1) / 2, yaw: 0, w: x1 - x0, h, d: z1 - z0, y: 0, style };
  });
  const trees = LAYOUT.trees.map((td, style): BoxObject => {
    const w = layoutTrunkWidth(td.depth);
    return { kind: 'tree', x: td.xFrac * W, z: td.zFrac * D, yaw: 0, w, h: td.height * td.depth, d: w, y: 0, style };
  });
  const fence: BoxObject = {
    kind: 'fence', x: W / 2, z: YARD_FENCE.z, yaw: 0,
    w: W - 2 * YARD_FENCE.inset, h: YARD_FENCE.h, d: YARD_FENCE.d, y: 0, style: 0,
  };
  return [...houses, ...trees, fence];
}

/** A new object of `kind` centred at (x, z), sized for the app it is added in. */
export function newObject(kind: BoxObject['kind'], app: 'slice' | 'yard', x: number, z: number): BoxObject {
  const at = { kind, x, z, yaw: 0, y: 0, style: 0 } as const;
  const yard = app === 'yard';
  switch (kind) {
    case 'house': return { ...at, w: 1.6, h: 1.2, d: 2 };
    case 'wall': return yard ? { ...at, w: 4, h: 2, d: 0.4 } : { ...at, w: 0.25, h: 2, d: 1 };
    case 'fence': return yard ? { ...at, w: 6, h: 1.8, d: 0.05 } : { ...at, w: 0.05, h: 1.8, d: 1 };
    case 'tree': return { ...at, w: 0.14, h: 4, d: 0.14 };
    case 'block': return { ...at, w: 1.5, h: 1, d: 1.5 };
  }
}

export interface ExampleScene {
  readonly id: string;
  readonly label: string;
  /** What to look for, shown when it is loaded. */
  readonly note: string;
  readonly slice: Scene;
  readonly yard: Scene;
}

const box = (kind: BoxObject['kind'], x: number, z: number, size: readonly [number, number, number], more: Partial<BoxObject> = {}): BoxObject => ({
  kind, x, z, yaw: 0, w: size[0], h: size[1], d: size[2], y: 0, style: 0, ...more,
});
const tree = (x: number, z: number, h: number, style: number): BoxObject => box('tree', x, z, [0.14, h, 0.14], { style });

export const EXAMPLE_SCENES: readonly ExampleScene[] = [
  {
    id: 'windbreak',
    label: 'Windbreak',
    note: 'A hedge row and a fence upwind of a house. Turn on wind along the yard: the calm behind the fence reaches several times its height.',
    slice: [
      tree(8, 0, 3.6, 0), tree(9.2, 0, 4, 2),
      box('fence', 10.5, 0, [0.1, 1.8, 1]),
      box('house', 16, 0, [2, 1.3, 1], { style: 1 }),
      tree(24, 0, 4.2, 4),
    ],
    yard: [
      ...[2.6, 4.7, 6.8, 8.9, 11, 13.1].map((z, i) => tree(9, z, 3.6 + 0.2 * (i % 3), i % 5)),
      box('fence', 10.5, 8, [11.4, 1.8, 0.05], { yaw: 90 }),
      box('house', 16, 8, [3, 1.4, 3], { style: 1 }),
      tree(24, 5, 4.4, 4),
    ],
  },
  {
    id: 'courtyard',
    label: 'Courtyard',
    note: 'Walls on all sides and one opening. Water sprayed inside keeps the air cool there: the walls hold the cold pool.',
    slice: [
      box('wall', 11, 0, [0.3, 2.2, 1]),
      box('wall', 20, 0, [0.3, 2.2, 1]),
      tree(15.5, 0, 3.6, 2),
      box('house', 25, 0, [2, 1.3, 1]),
    ],
    yard: [
      box('wall', 16, 3.6, [9.4, 2.2, 0.4]),
      box('wall', 11.5, 8, [9.2, 2.2, 0.4], { yaw: 90 }),
      box('wall', 20.5, 8, [9.2, 2.2, 0.4], { yaw: 90 }),
      box('wall', 13, 12.4, [3.4, 2.2, 0.4]),
      box('wall', 19, 12.4, [3.4, 2.2, 0.4]),
      tree(16, 7.5, 3.6, 2),
      box('house', 25.5, 8, [2, 1.3, 2.6]),
    ],
  },
  {
    id: 'canyon',
    label: 'Street canyon',
    note: 'Two rows of tall blocks with a street between them. Wind across the street skims over it and turns a slow vortex below the roofs.',
    slice: [
      box('block', 11, 0, [3, 3.4, 1]),
      box('block', 18, 0, [3, 3.4, 1]),
      box('block', 25, 0, [2.4, 2.4, 1]),
    ],
    yard: [
      ...[4, 8, 12].map((z) => box('block', 11.5, z, [2.6, 3.2, 3.2])),
      ...[4, 8, 12].map((z) => box('block', 18, z, [2.6, 3.2, 3.2])),
      tree(14.75, 6, 2.6, 1), tree(14.75, 10, 2.6, 3),
    ],
  },
];
