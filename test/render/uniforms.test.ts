import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { wgslStructOffsets } from '../../src/gpu/wgslLayout';
import {
  EMITTER_VIS_LAYOUT, RENDER_PARAMS_LAYOUT, packEmitterVis, packRenderParams,
} from '../../src/render/renderUniforms';
import { ENV_PARAMS_LAYOUT } from '../../src/render/environment';
import { MAX_EMITTERS, type Emitter } from '../../src/sim/emitters';
import { TRACER_PARAMS_LAYOUT, packTracerParams } from '../../src/sim/tracerParamsUniform';
import { UniformWriter } from '../../src/sim/uniformWriter';

const shader = (name: string) => readFileSync(new URL(`../../src/shaders/${name}`, import.meta.url), 'utf8');
const snake = (k: string) => (k === 'BYTE_LENGTH' ? k : k.replace(/[A-Z]/g, (c) => `_${c.toLowerCase()}`));
/** A layout table with its keys spelled as the WGSL fields are. */
const asWgsl = (layout: Readonly<Record<string, number>>) =>
  Object.fromEntries(Object.entries(layout).map(([k, v]) => [snake(k), v]));
/** WGSL offsets without the explicit padding members. */
const fields = (offsets: Record<string, number>) =>
  Object.fromEntries(Object.entries(offsets).filter(([k]) => !k.startsWith('_pad')));

/** Every 4-byte word of `buffer`, read as the type named for its offset. */
function words(buffer: ArrayBuffer, u32At: readonly number[]): number[] {
  const dv = new DataView(buffer);
  return Array.from({ length: buffer.byteLength / 4 }, (_, i) =>
    u32At.includes(i * 4) ? dv.getUint32(i * 4, true) : dv.getFloat32(i * 4, true));
}

describe('uniform layouts match WGSL', () => {
  it('RParams (render.wgsl)', () => {
    expect(fields(wgslStructOffsets(shader('render.wgsl'), 'RParams'))).toEqual(asWgsl(RENDER_PARAMS_LAYOUT));
  });

  it('EmitterVis (render.wgsl)', () => {
    const { STRIDE, ...offsets } = EMITTER_VIS_LAYOUT;
    expect(fields(wgslStructOffsets(shader('render.wgsl'), 'EmitterVis')))
      .toEqual({ ...offsets, BYTE_LENGTH: STRIDE });
  });

  it('TracerParams (tracers.wgsl)', () => {
    expect(fields(wgslStructOffsets(shader('tracers.wgsl'), 'TracerParams'))).toEqual(asWgsl(TRACER_PARAMS_LAYOUT));
  });

  it('EnvParams (environment.wgsl)', () => {
    expect(fields(wgslStructOffsets(shader('environment.wgsl'), 'EnvParams', { MAX_EMITTERS })))
      .toEqual(asWgsl(ENV_PARAMS_LAYOUT));
  });
});

describe('uniform packers', () => {
  it('writes every RParams field with its type at its offset', () => {
    const w = new UniformWriter(RENDER_PARAMS_LAYOUT.BYTE_LENGTH);
    packRenderParams(w, {
      nx: 512, ny: 128, h: 0.25, mode: 3, tAmb: 32, qAmb: 0.5, canvasW: 800, canvasH: 600,
      showWet: true, time: 12.5, maxTracers: 4096, tracerLife: 10,
      showTracers: false, showStreaks: true, showGroundMoisture: true, cvdPalette: true,
      rangeLo: -5, rangeHi: 7.5, pressureScale: 320,
    });
    const L = RENDER_PARAMS_LAYOUT;
    expect(words(w.buffer, [L.nx, L.ny, L.mode, L.maxTracers, L.palette]))
      .toEqual([512, 128, 0.25, 3, 32, 0.5, 800, 600, 1, 12.5, 4096, 10, 0, 1, 1, 1, -5, 7.5, 320, 0]);
  });

  it('writes one EmitterVis element and leaves its neighbours alone', () => {
    const w = new UniformWriter(2 * EMITTER_VIS_LAYOUT.STRIDE);
    const em = { x: 1.5, y: 0.5, angleDeg: 180, spreadDeg: 90, type: 'air' } as Emitter;
    packEmitterVis(w, 1, em, true);
    const out = words(w.buffer, []);
    expect(out.slice(0, 8)).toEqual(Array(8).fill(0));
    expect(out.slice(8)).toEqual([1.5, 0.5, Math.fround(Math.PI), Math.fround(Math.PI / 2), 1, 1, 0, 0]);
  });

  it('writes a TracerParams slot at its base offset', () => {
    const L = TRACER_PARAMS_LAYOUT;
    const w = new UniformWriter(2 * L.BYTE_LENGTH);
    packTracerParams(w, L.BYTE_LENGTH, {
      maxTracers: 4096, spawnCount: 7, lifetime: 10, dt: 0.5, nx: 512, ny: 128, h: 0.25,
      domainW: 16, domainH: 8, seed: 0xffffffff, margin: 0.5, slotBase: 99,
    });
    const slot = w.buffer.slice(L.BYTE_LENGTH);
    expect(words(slot, [L.maxTracers, L.spawnCount, L.nx, L.ny, L.seed, L.slotBase]))
      .toEqual([4096, 7, 10, 0.5, 512, 128, 0.25, 16, 8, 0xffffffff, 0.5, 99]);
    expect(new Uint8Array(w.buffer, 0, L.BYTE_LENGTH).every((b) => b === 0)).toBe(true);
  });
});
