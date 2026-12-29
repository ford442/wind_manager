import { defaultYardScene } from '../src/scene/defaults';
import { gridById, spacing } from '../src/volume/grid';
import { YARD_MATERIALS, yardModel, type YardMaterial, type YardPart } from '../src/volume/yardModel';
import { writeGlb, type WriterDocument, type WriterMaterial, type WriterMesh, type WriterNode } from '../src/gltf/writer';

/**
 * Builds `public/models/yard.glb` from the default yard scene
 * (`src/scene/defaults.ts`, from the shared layout in `src/render/sceneData.ts`):
 * `npm run build:yard`. The app loads only the asset until the scene is edited;
 * a test checks the committed file is what this builds, so the two cannot drift
 * silently. Edit the layout and rebuild, or edit the asset in any glTF editor
 * and drop this script.
 *
 * Coordinates: metres, x along the yard, y up, z across from the back fence
 * (the volume's frame). Houses are snapped to the default grid's ⅓ m cells
 * so the mask the voxelizer makes from them is the one the hand-coded boxes
 * made; trunks have a round visual mesh and an invisible cell-sized collider.
 */

/** The asset's material table (node meshes refer to it by position). */
const MATERIALS: readonly YardMaterial[] = [
  'sidingBlue', 'sidingSand', 'sidingWhite', 'shingle', 'terracotta', 'bark', 'fence', 'collider',
];

/** `extras.wind` of a part (src/volume/yardScene.ts). */
function windExtras(p: YardPart, treeName: string): Record<string, unknown> {
  return {
    kind: p.kind,
    ...(p.solid && { solid: p.solid }),
    ...(!p.visible && { visible: false }),
    ...(p.follow && { ground: 'follow' }),
    ...(p.sway && { sway: { tree: treeName, ...p.sway } }),
  };
}

export function yardDocument(): WriterDocument {
  const meshes: WriterMesh[] = [];
  const nodes: WriterNode[] = [];
  const cell = spacing(gridById('yard'));
  const nth = new Map<string, number>();
  for (const o of defaultYardScene()) {
    const i = nth.get(o.kind) ?? 0;
    nth.set(o.kind, i + 1);
    const name = o.kind === 'fence' ? 'fence_back' : `${o.kind}_${i}`;
    const { crown, parts } = yardModel(o, cell);
    if (crown) {
      const { position, height, depth, crownRadius, trunkTau, foliageTau, windAmp, phase, trunkRadius } = crown;
      nodes.push({
        name,
        translation: position,
        extras: { wind: { kind: 'crown', tree: { height, depth, crownRadius, trunkTau, foliageTau, windAmp, phase, trunkRadius } } },
      });
    }
    for (const p of parts) {
      meshes.push({
        name: name + p.suffix,
        primitives: p.meshes.map((m) => ({
          positions: m.positions, normals: m.normals, indices: m.indices, material: MATERIALS.indexOf(m.material),
        })),
      });
      nodes.push({ name: name + p.suffix, mesh: meshes.length - 1, extras: { wind: windExtras(p, name) } });
    }
  }
  return {
    generator: 'wind_manager tools/yardAsset.ts',
    materials: MATERIALS.map((m): WriterMaterial => YARD_MATERIALS[m]),
    meshes,
    nodes,
    roots: nodes.map((_, i) => i),
  };
}

/** The asset's bytes (deterministic: the same layout always gives the same file). */
export function buildYardGlb(): Uint8Array<ArrayBuffer> {
  return writeGlb(yardDocument());
}
