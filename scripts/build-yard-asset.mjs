#!/usr/bin/env node
// @ts-check
// Write public/models/yard.glb from the shared backyard layout (tools/yardAsset.ts).
//
// Run: npm run build:yard   (after editing src/render/sceneData.ts or the builder).
// test/volume/yardAsset.test.ts fails if the committed file differs from what
// this builds, so the asset and the layout cannot drift silently.

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runnerImport } from 'vite';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const OUT = join(ROOT, 'public', 'models', 'yard.glb');

const { module } = await runnerImport(join(ROOT, 'tools', 'yardAsset.ts'), { configFile: false, logLevel: 'silent' });
const bytes = /** @type {{ buildYardGlb: () => Uint8Array }} */ (module).buildYardGlb();
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, bytes);
console.log(`wrote ${OUT} (${bytes.byteLength} bytes)`);
