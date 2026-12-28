import { beforeAll, describe, expect, it } from 'vitest';
import { defaultParams } from '../../src/sim/params';
import { attachScenarioB, buildScenarioGpu, destroySliceGpu, detachScenarioB, type SliceGpu } from '../../src/slice/gpu';
import { installGpuConstants, trackingDevice, type Allocation } from '../gpu/trackingDevice';

beforeAll(installGpuConstants);

const live = (all: readonly Allocation[]): Allocation[] => all.filter((a) => !a.destroyed);

/** A slice with scenario A only, as `GpuApp` builds it. */
async function buildSlice() {
  const { device, allocations } = trackingDevice();
  const params = defaultParams();
  const a = await buildScenarioGpu(device, 'bgra8unorm', params, 'A');
  const r: SliceGpu = { device, format: 'bgra8unorm', a, b: null, targetB: { context: null, texture: null } };
  return { r, params, allocations };
}

/** Switch B on, run what creates buffers lazily, and hand it back. */
async function switchOn(r: SliceGpu, params: ReturnType<typeof defaultParams>) {
  const b = await buildScenarioGpu(r.device, r.format, params, 'B');
  attachScenarioB(r, b, { offscreen: { width: 1200, height: 400 } });
  // The solver's and the tracers' upload staging buffers come with the first reset and step.
  b.sim.reset(params);
  b.sim.step(params, r.device.createCommandEncoder());
  return b;
}

describe('slice GPU resources', () => {
  it('releases every buffer and texture of scenario B, however often it is toggled', async () => {
    const { r, params, allocations } = await buildSlice();
    r.a.sim.reset(params);
    r.a.sim.step(params, r.device.createCommandEncoder());
    const before = live(allocations);
    expect(before.length).toBeGreaterThan(20);
    for (let i = 0; i < 3; i++) {
      await switchOn(r, params);
      expect(live(allocations).length).toBeGreaterThan(before.length);
      detachScenarioB(r);
      expect(live(allocations)).toEqual(before);
    }
  });

  it('releases everything when the slice is torn down (tier step-down, page close)', async () => {
    const { r, params, allocations } = await buildSlice();
    r.a.sim.reset(params);
    r.a.sim.step(params, r.device.createCommandEncoder());
    await switchOn(r, params);
    destroySliceGpu(r);
    expect(live(allocations).map((a) => `${a.kind} ${a.label}`)).toEqual([]);
    expect(r.b).toBeNull();
  });
});
