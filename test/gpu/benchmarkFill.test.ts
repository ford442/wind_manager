// The drops the startup benchmark starts from: as many as a run holds, in the
// shaders' layout, never more than the pool.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { DROPLET_STRIDE, createDroplets } from '../../src/sim/droplets';
import { defaultParams } from '../../src/sim/params';
import { createVolumeFields } from '../../src/volume/fields';
import { VOLUME_DOMAIN, VOL_BYTES } from '../../src/volume/grid';
import { defaultVolumeParams } from '../../src/volume/params';

beforeEach(() => vi.stubGlobal('GPUBufferUsage', { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4 }));
afterEach(() => vi.unstubAllGlobals());

function filled(change: (p: ReturnType<typeof defaultParams>) => void = () => undefined) {
  const p = defaultParams();
  change(p);
  const device = { createBuffer: (d: { label?: string }) => ({ ...d, destroy: () => undefined }) } as unknown as GPUDevice;
  const writeBuffer = vi.fn();
  const queue = { writeBuffer } as unknown as GPUQueue;
  const drops = createDroplets(device, p);
  writeBuffer.mockClear();
  drops.fill(queue, p);
  expect(writeBuffer).toHaveBeenCalledTimes(1);
  const [buffer, offset, data] = writeBuffer.mock.calls[0] as [GPUBuffer, number, Float32Array];
  expect(buffer).toBe(drops.pool);
  expect(offset).toBe(0);
  expect(data.byteLength).toBe(p.maxDroplets * DROPLET_STRIDE);
  const words = DROPLET_STRIDE / 4;
  const flags = new Uint32Array(data.buffer);
  const alive = Array.from({ length: p.maxDroplets }, (_, i) => i).filter((i) => flags[i * words + 5] === 1);
  return { p, alive, drop: (i: number) => Array.from(data.subarray(i * words, i * words + 5)) };
}

describe('slice benchmark fill', () => {
  it('holds what the default run holds (measured: 2500 to 3300 drops), inside the domain', () => {
    const { p, alive, drop } = filled();
    expect(alive.length).toBe(3000);
    for (const i of alive) {
      const [x, y, , , r] = drop(i) as [number, number, number, number, number];
      expect(x >= 0 && x < p.domainW && y >= 0 && y < p.domainH && r > 0).toBe(true);
    }
  });
  it('fits the pool', () => {
    expect(filled((p) => { p.maxDroplets = 1000; }).alive.length).toBe(1000);
  });
  it('is empty without water', () => {
    expect(filled((p) => { p.emitters = []; }).alive).toEqual([]);
  });
});

describe('yard benchmark fill', () => {
  it('holds about what the default run holds, inside the yard, in the pool', () => {
    const p = defaultVolumeParams();
    const writeBuffer = vi.fn();
    const queue = { writeBuffer } as unknown as GPUQueue;
    const device = {
      queue, limits: {}, createBuffer: (d: object) => ({ ...d, destroy: () => undefined }),
    } as unknown as GPUDevice;
    const fields = createVolumeFields(device, p);
    for (const scale of [1, 0.25, 10]) {
      p.parcelScale = scale;
      writeBuffer.mockClear();
      fields.fillDrops(queue, p);
      const [buffer, , data] = writeBuffer.mock.calls[0] as [GPUBuffer, number, Float32Array];
      expect(buffer).toBe(fields.drops);
      expect(data.byteLength).toBe(p.maxDroplets * VOL_BYTES.droplet);
      const words = VOL_BYTES.droplet / 4;
      let alive = 0;
      for (let i = 0; i < p.maxDroplets; i++) {
        const [x, y, z, r, , , , mult] = data.subarray(i * words, (i + 1) * words) as unknown as number[];
        if (!mult) continue;
        alive++;
        if (!(x! >= 0 && x! < VOLUME_DOMAIN.w && y! >= 0 && y! < VOLUME_DOMAIN.h && z! >= 0 && z! < VOLUME_DOMAIN.d && r! > 0)) {
          expect.fail(`drop ${i} is outside: ${[x, y, z, r].join(' ')}`);
        }
      }
      const rate = p.emitters.reduce((sum, em) => sum + (em.type === 'water' ? em.rate : 0), 0);
      expect(alive).toBe(Math.min(p.maxDroplets, Math.ceil(rate * scale * 2)));
    }
  });
});
