import type { Params } from './params';

export const DROPLET_STRIDE = 24;

export interface Droplets {
  max: number;
  pool: GPUBuffer;
  counter: GPUBuffer;
  /** One u32 per drop: its coalescence partner (coalesce.wgsl). */
  partner: GPUBuffer;
  reset: (queue: GPUQueue) => void;
  /** As many drops as a run of `p` keeps in the air, spread over the domain (startup benchmark). */
  fill: (queue: GPUQueue, p: Params) => void;
  destroy: () => void;
}

/** How long a drop stays in the air, roughly (s): the default run holds about this many seconds of spray. */
const FLIGHT_SECONDS = 1;

/** The `i`-th point of an evenly spread (R3) sequence in the unit cube. */
export function spreadPoint(i: number): [number, number, number] {
  return [(0.5 + i * 0.8191725134) % 1, (0.5 + i * 0.6710436067) % 1, (0.5 + i * 0.5497004779) % 1];
}

export function createDroplets(device: GPUDevice, p: Params): Droplets {
  const usage =
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const max = p.maxDroplets;
  const pool = device.createBuffer({ size: max * DROPLET_STRIDE, usage });
  const counter = device.createBuffer({ size: 4, usage });
  const partner = device.createBuffer({ size: max * 4, usage });

  const reset = (queue: GPUQueue): void => {
    queue.writeBuffer(pool, 0, new ArrayBuffer(max * DROPLET_STRIDE));
    queue.writeBuffer(counter, 0, new Uint32Array(1));
  };

  return {
    max,
    pool,
    counter,
    partner,
    reset,
    fill(queue, p) {
      const rate = p.emitters.reduce((sum, em) => sum + (em.type === 'water' ? em.rate : 0), 0);
      // A simulated second emits rate / substeps drops (planEmitters in step.ts).
      const count = Math.min(max, Math.ceil((rate / p.substeps) * FLIGHT_SECONDS));
      const words = DROPLET_STRIDE / 4;
      const data = new Float32Array(max * words);
      const alive = new Uint32Array(data.buffer);
      for (let i = 0; i < count; i++) {
        const [x, y] = spreadPoint(i);
        data.set([x * p.domainW, y * p.domainH, 0, -2, 3e-4], i * words); // Droplet (dim2.wgsl)
        alive[i * words + 5] = 1;
      }
      queue.writeBuffer(pool, 0, data);
    },
    destroy() {
      pool.destroy();
      counter.destroy();
      partner.destroy();
    },
  };
}
