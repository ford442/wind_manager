import type { PhysicsPasses } from '../physics/params';
import { UniformWriter } from '../sim/uniformWriter';
import { solverModule } from '../shaders/modules';
import { compilePasses, PassScheduler, type ComputePass, type Workgroups } from './graph';
import { F16_COARSE_PRESSURE, F16_FINE_PRESSURE, F32_PRESSURE, type SolverVariant } from './variant';

/** One multigrid level (the finest is the simulation grid). */
export interface SolverPressureLevel {
  readonly nx: number;
  readonly ny: number;
  /** Absent in 2D. */
  readonly nz?: number;
  readonly p0: GPUBuffer;
  readonly p1: GPUBuffer;
  readonly rhs: GPUBuffer;
  readonly graph: GPUBuffer;
  readonly uniform: GPUBuffer;
}

/**
 * The buffers the solver works on; both apps' field sets have this shape.
 * `vel0/T0/q0` is the current half of the ping-pong: each substep advects
 * into `vel1/T1/q1` and the solver then swaps the two in place.
 */
export interface SolverFields {
  readonly n: number;
  vel0: GPUBuffer;
  vel1: GPUBuffer;
  T0: GPUBuffer;
  T1: GPUBuffer;
  q0: GPUBuffer;
  q1: GPUBuffer;
  /** Mask, then the static cell data (src/physics/cellData.ts). */
  readonly solid: GPUBuffer;
  readonly accQT: GPUBuffer;
  readonly accM: GPUBuffer;
  /** Wetness slots, then canopy water and skin temperature (src/physics/cellData.ts). */
  readonly wet: GPUBuffer;
  readonly accWet: GPUBuffer;
  /** Wetness slots at the start of `wet` (the `apply_wet*` threads). */
  readonly surfaceSlots: number;
  /** Floor slots (one per ground column). */
  readonly floorSlots: number;
  /** Surface-humidity integral, for `splashVaporizes` variants. */
  readonly qDep?: GPUBuffer;
  /** Per cell (ν_t, |ω|): the eddy-viscosity pass's output. */
  readonly turb: GPUBuffer;
  /** Per cell [parked drop, drop count]: coalescence pairing. */
  readonly coalCells: GPUBuffer;
  readonly pressure: readonly SolverPressureLevel[];
}

/**
 * The instruments' buffers (src/instruments/gpu.ts). When the solver has
 * them, each substep also sums the vapour the drops release (exactly what
 * `apply` adds) into the instruments' running evaporation total.
 */
export interface SolverBudget {
  readonly partials: GPUBuffer;
  readonly out: GPUBuffer;
}

export interface SolverDroplets {
  readonly pool: GPUBuffer;
  readonly counter: GPUBuffer;
  /** One u32 per drop: its coalescence partner. */
  readonly partner: GPUBuffer;
}

/** Byte layout of one substep's upload slot (params, then the emitter array). */
export interface SubstepUploadLayout {
  readonly STRIDE: number;
  readonly params: number;
  readonly emitters: number;
}

export interface SolverOptions {
  readonly label: string;
  readonly variant: SolverVariant;
  readonly paramsBytes: number;
  readonly emitterBytes: number;
  readonly upload: SubstepUploadLayout;
}

/** What a substep dispatches besides the grid passes (from the emitter plan). */
export interface SubstepDispatch {
  /** Rows of the emitter array (the `y` workgroup count of emit / air_inject). */
  readonly entries: number;
  /** Largest drop count of any water row (0: no `emit`). */
  readonly maxWater: number;
  /** Largest parcel count of any air row (0: no `air_inject`). */
  readonly maxAir: number;
  /** Drop pool capacity (`update` threads). */
  readonly maxDroplets: number;
  readonly pressureCycles: number;
  /** The optional extended-physics passes to record (src/physics/params.ts). */
  readonly physics: PhysicsPasses;
}

export interface Solver {
  readonly variant: SolverVariant;
  /** The live `Params` uniform the kernels read. */
  readonly params: GPUBuffer;
  /**
   * Point the solver at a new buffer set (grid rebuild); prebuilds its bind
   * groups. With `budget`, every substep records the evaporation budget.
   */
  setFields: (fields: SolverFields, drops: SolverDroplets, budget?: SolverBudget) => void;
  /**
   * The writer for a frame of `substeps` slots: pack slot s at
   * `s * upload.STRIDE`, then {@link Solver.upload} once.
   */
  staging: (substeps: number) => UniformWriter;
  /** Queue the packed slots: one write per simulation frame, which must be submitted before the next one's. */
  upload: (substeps: number) => void;
  /**
   * Record substep `slot` into `enc`: copy its slot into the live uniforms,
   * then one compute pass with every stage, then swap the ping-pong halves.
   */
  recordSubstep: (
    enc: GPUCommandEncoder,
    slot: number,
    d: SubstepDispatch,
    timestampWrites?: GPUComputePassTimestampWrites,
  ) => void;
  /** Release the buffers the solver made. The fields and drops are the caller's. */
  destroy: () => void;
}

/** Buffers of one ping-pong parity: read `*0`, advect into `*1`. */
interface SubstepView {
  readonly params: GPUBuffer;
  readonly emitters: GPUBuffer;
  readonly drops: GPUBuffer;
  readonly dropCounter: GPUBuffer;
  readonly partner: GPUBuffer;
  readonly vel0: GPUBuffer;
  readonly T0: GPUBuffer;
  readonly q0: GPUBuffer;
  readonly vel1: GPUBuffer;
  readonly T1: GPUBuffer;
  readonly q1: GPUBuffer;
  readonly solid: GPUBuffer;
  readonly accQT: GPUBuffer;
  readonly accM: GPUBuffer;
  readonly wet: GPUBuffer;
  readonly accWet: GPUBuffer;
  readonly qDep: GPUBuffer | undefined;
  readonly turb: GPUBuffer;
  readonly coalCells: GPUBuffer;
  /** Finest pressure level: divergence writes its rhs (and p0), project reads p0. */
  readonly rhs: GPUBuffer;
  readonly p: GPUBuffer;
  /** Instruments (absent: no budget passes). */
  readonly partials: GPUBuffer | undefined;
  readonly out: GPUBuffer | undefined;
}

/** One multigrid level; `pIn`/`pOut` select the smoother's ping-pong. */
interface LevelView {
  readonly level: SolverPressureLevel;
  readonly coarse: SolverPressureLevel | undefined;
  readonly pIn: GPUBuffer;
  readonly pOut: GPUBuffer;
}

interface SubstepGrid extends SubstepDispatch {
  readonly n: readonly [number, number, number];
  readonly cells: number;
  readonly wetSlots: number;
  readonly floorSlots: number;
}

type Dims = readonly [number, number, number];

const wg1 = (count: number, size: number): number => Math.ceil(count / size);

function need<T>(x: T | undefined, what: string): T {
  if (x === undefined) throw new Error(`solver: this pass needs ${what}`);
  return x;
}

const levelDims = (l: SolverPressureLevel): Dims => [l.nx, l.ny, l.nz ?? 1];

/**
 * The substep both apps run, as a pass graph: emit → air_inject → update →
 * [coalescence] → [evaporation budget] → apply → wetness → [canopy evaporation] → [surface energy] →
 * [eddy viscosity] → advect → buoyancy → boundaries → divergence → V-cycles →
 * project. Bracketed passes are the optional extended physics, recorded only
 * when on (`SubstepDispatch.physics`). The variant picks the WGSL build
 * (dimension, policies) and the entry points where the two discretizations
 * differ.
 */
export async function createSolver(device: GPUDevice, opts: SolverOptions): Promise<Solver> {
  const { variant: v, upload: layout } = opts;
  const [wx, wy, wz] = v.workgroup;
  const grid = (n: Dims): Workgroups => [Math.ceil(n[0] / wx), Math.ceil(n[1] / wy), Math.ceil(n[2] / wz)];

  const drops = solverModule(v, 'droplets');
  const scatter = solverModule(v, 'apply_scatter');
  const advect = solverModule(v, 'advect');
  const buoyancy = solverModule(v, 'buoyancy');
  // shader-f16 on the device (requested only with ?f16=1): f16 coarse
  // multigrid levels (src/solver/variant.ts PressurePrecision).
  const f16 = device.features.has('shader-f16');
  const pressure = solverModule(v, 'pressure', f16 ? F16_FINE_PRESSURE : F32_PRESSURE);
  const pressureCoarse = solverModule(v, 'pressure', F16_COARSE_PRESSURE);
  const coalesce = solverModule(v, 'coalesce');
  const instruments = solverModule(v, 'instruments');

  type SP = ComputePass<SubstepView, SubstepGrid>;
  type LP = ComputePass<LevelView, LevelView>;
  const cellsPass = (name: string, module: SP['module'], entry: string, bindings: SP['bindings']): SP =>
    ({ name, module, entry, bindings, dispatch: (g) => grid(g.n) });

  const wetPass: SP = v.policies.splashVaporizes
    ? {
        name: 'apply_wet', module: scatter, entry: 'apply_wet',
        bindings: (b) => ({ 0: b.params, 3: b.q0, 5: b.solid, 7: b.wet, 8: b.accWet, 9: need(b.qDep, 'a qDep buffer') }),
        dispatch: (g) => [wg1(g.wetSlots, 64)],
      }
    : {
        name: 'apply_wet_evaporate', module: scatter, entry: 'apply_wet_evaporate',
        bindings: (b) => ({ 0: b.params, 2: b.T0, 3: b.q0, 5: b.solid, 7: b.wet, 8: b.accWet }),
        dispatch: (g) => [wg1(g.wetSlots, 64)],
      };
  const centred = v.projection === 'centred';

  /** Smoother and transfers of one multigrid level, in `module`. */
  const multigridPasses = (module: LP['module'], tag = '') => ({
    smooth: {
      name: `pressure_smooth${tag}`, module, entry: 'pressure_smooth',
      bindings: (l) => ({ 6: l.level.uniform, 7: l.level.graph, 2: l.level.rhs, 3: l.pIn, 4: l.pOut }),
      dispatch: (l) => grid(levelDims(l.level)),
    } satisfies LP as LP,
    restrict: {
      name: `restrict_residual${tag}`, module, entry: 'restrict_residual',
      bindings: (l) => ({
        6: l.level.uniform, 7: l.level.graph, 2: l.level.rhs, 3: l.level.p0,
        9: need(l.coarse, 'a coarser level').rhs, 10: need(l.coarse, 'a coarser level').p0,
      }),
      dispatch: (l) => grid(levelDims(l.level).map((d) => d / 2) as unknown as Dims),
    } satisfies LP as LP,
    prolong: {
      name: `prolongate${tag}`, module, entry: 'prolongate',
      bindings: (l) => ({ 6: l.level.uniform, 7: l.level.graph, 4: l.level.p0, 8: need(l.coarse, 'a coarser level').p0 }),
      dispatch: (l) => grid(levelDims(l.level)),
    } satisfies LP as LP,
  });
  const fineMg = multigridPasses(pressure);
  const coarseMg = multigridPasses(pressureCoarse, ' (f16 coarse)');

  const passes = await compilePasses(device, `${opts.label} compute`, {
    emit: {
      name: 'emit', module: drops, entry: 'emit',
      bindings: (b) => ({ 0: b.params, 10: b.emitters, 1: b.drops, 2: b.dropCounter }),
      dispatch: (g) => [wg1(g.maxWater, 64), g.entries],
    } satisfies SP,
    air: {
      name: 'air_inject', module: drops, entry: 'air_inject',
      bindings: (b) => ({ 0: b.params, 10: b.emitters, 7: b.solid, 8: b.accM }),
      dispatch: (g) => [wg1(g.maxAir, 64), g.entries],
    } satisfies SP,
    update: {
      name: 'update', module: drops, entry: 'update',
      bindings: (b) => ({
        0: b.params, 1: b.drops, 3: b.vel0, 4: b.T0, 5: b.q0,
        6: b.accQT, 7: b.solid, 8: b.accM, 9: b.accWet,
      }),
      dispatch: (g) => [wg1(g.maxDroplets, 128)],
    } satisfies SP,
    apply: {
      name: 'apply', module: scatter, entry: 'apply',
      bindings: (b) => ({ 0: b.params, 1: b.vel0, 2: b.T0, 3: b.q0, 4: b.accQT, 5: b.solid, 6: b.accM }),
      dispatch: (g) => [wg1(g.cells, 64)],
    } satisfies SP,
    wet: wetPass,
    coalClear: {
      name: 'coal_clear', module: coalesce, entry: 'coal_clear',
      bindings: (b) => ({ 0: b.params, 2: b.coalCells }),
      dispatch: (g) => [wg1(g.cells, 64)],
    } satisfies SP,
    coalPair: {
      name: 'coal_pair', module: coalesce, entry: 'coal_pair',
      bindings: (b) => ({ 0: b.params, 1: b.drops, 2: b.coalCells, 3: b.partner }),
      dispatch: (g) => [wg1(g.maxDroplets, 128)],
    } satisfies SP,
    coalCollide: {
      name: 'coal_collide', module: coalesce, entry: 'coal_collide',
      bindings: (b) => ({ 0: b.params, 1: b.drops, 2: b.coalCells, 3: b.partner }),
      dispatch: (g) => [wg1(g.maxDroplets, 128)],
    } satisfies SP,
    // Evaporation budget: after the drops deposit, before `apply` takes the
    // accumulators (src/shaders/instruments.wgsl).
    budgetPartial: {
      name: 'budget_partial', module: instruments, entry: 'budget_partial',
      bindings: (b) => ({ 0: b.params, 4: b.accQT, 5: b.solid, 6: need(b.partials, 'instrument buffers') }),
      dispatch: (g) => [wg1(g.cells, 128)],
    } satisfies SP,
    budgetTotal: {
      name: 'budget_total', module: instruments, entry: 'budget_total',
      bindings: (b) => ({ 0: b.params, 6: need(b.partials, 'instrument buffers'), 7: need(b.out, 'instrument buffers') }),
      dispatch: () => [1],
    } satisfies SP,
    canopy: {
      name: 'canopy_evaporate', module: scatter, entry: 'canopy_evaporate',
      bindings: (b) => ({ 0: b.params, 1: b.vel0, 2: b.T0, 3: b.q0, 5: b.solid, 7: b.wet, 8: b.accWet }),
      dispatch: (g) => [wg1(g.cells, 64)],
    } satisfies SP,
    surfaceEnergy: {
      name: 'surface_energy', module: scatter, entry: 'surface_energy',
      bindings: (b) => ({ 0: b.params, 1: b.vel0, 2: b.T0, 3: b.q0, 5: b.solid, 7: b.wet }),
      dispatch: (g) => [wg1(g.floorSlots, 64)],
    } satisfies SP,
    // The skin over the soil column (in place of surface_energy): it also
    // takes the water deposit_rain gathered in accWet's skin slots.
    soil: {
      name: 'soil_column', module: scatter, entry: 'soil_column',
      bindings: (b) => ({ 0: b.params, 1: b.vel0, 2: b.T0, 3: b.q0, 5: b.solid, 7: b.wet, 8: b.accWet }),
      dispatch: (g) => [wg1(g.floorSlots, 64)],
    } satisfies SP,
    eddy: cellsPass('eddy_viscosity', advect, 'eddy_viscosity', (b) => ({
      0: b.params, 1: b.vel0, 7: b.solid, 8: b.turb,
    })),
    advect: cellsPass('advect', advect, 'advect', (b) => ({
      0: b.params, 1: b.vel0, 2: b.T0, 3: b.q0, 4: b.vel1, 5: b.T1, 6: b.q1, 7: b.solid, 8: b.turb,
    })),
    // Buoyancy, boundaries and the projection act on the advected half,
    // which the swap then makes current.
    buoyancy: cellsPass('buoyancy', buoyancy, 'buoyancy', (b) => ({
      0: b.params, 1: b.vel1, 2: b.T1, 3: b.q1, 4: b.solid,
    })),
    // Edge and wall conditions go before the projection, never after it.
    boundaries: cellsPass('boundaries', buoyancy, 'boundaries', (b) => ({
      0: b.params, 1: b.vel1, 2: b.T1, 3: b.q1, 4: b.solid,
    })),
    divergence: centred
      ? cellsPass('divergence_centred', pressure, 'divergence_centred', (b) => ({
          0: b.params, 1: b.vel1, 2: b.rhs, 4: b.p, 5: b.solid,
        }))
      : cellsPass('divergence_face', pressure, 'divergence_face', (b) => ({
          0: b.params, 1: b.vel1, 2: b.rhs, 5: b.solid,
        })),
    project: cellsPass(centred ? 'project_centred' : 'project_face', pressure,
      centred ? 'project_centred' : 'project_face', (b) => ({
        0: b.params, 1: b.vel1, 3: b.p, 5: b.solid,
      })),
    smooth: fineMg.smooth,
    restrict: fineMg.restrict,
    prolong: fineMg.prolong,
    // With shader-f16, the same passes on the coarser levels (their own module, f16 storage).
    ...(f16 ? { smoothCoarse: coarseMg.smooth, restrictCoarse: coarseMg.restrict, prolongCoarse: coarseMg.prolong } : {}),
  });

  const paramsUniform = device.createBuffer({
    label: `${opts.label} params`,
    size: opts.paramsBytes,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const emitterUniform = device.createBuffer({
    label: `${opts.label} emitters`,
    size: opts.emitterBytes,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  // Staging ring: one slot per substep in the frame; grows with substeps.
  let stagingSlots = 0;
  let staging: GPUBuffer | null = null;
  let writer: UniformWriter | null = null;
  function ensureStaging(slots: number): { buffer: GPUBuffer; writer: UniformWriter } {
    if (!staging || !writer || slots > stagingSlots) {
      staging?.destroy();
      stagingSlots = Math.max(slots, 4);
      const size = stagingSlots * layout.STRIDE;
      staging = device.createBuffer({
        label: `${opts.label} upload staging`,
        size,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      writer = new UniformWriter(size);
    }
    return { buffer: staging, writer };
  }

  const scheduler = new PassScheduler(device);
  let fields: SolverFields | null = null;
  /** [0]: the current `fields.vel0` is the read side; [1]: swapped. */
  let views: [SubstepView, SubstepView] | null = null;
  let parity0Vel: GPUBuffer | null = null;
  /** Per level: smoother views (p0 → p1, p1 → p0); the restrict / prolong view. */
  let levels: { smooth: [LevelView, LevelView]; transfer: LevelView }[] = [];

  let budgeted = false;

  function setFields(f: SolverFields, d: SolverDroplets, budget?: SolverBudget): void {
    fields = f;
    budgeted = Boolean(budget);
    scheduler.reset();
    const finest = f.pressure[0];
    if (!finest) throw new Error('solver: no pressure levels');
    const view = (vel0: GPUBuffer, vel1: GPUBuffer, T0: GPUBuffer, T1: GPUBuffer, q0: GPUBuffer, q1: GPUBuffer): SubstepView => ({
      params: paramsUniform, emitters: emitterUniform, drops: d.pool, dropCounter: d.counter, partner: d.partner,
      vel0, T0, q0, vel1, T1, q1,
      solid: f.solid, accQT: f.accQT, accM: f.accM, wet: f.wet, accWet: f.accWet, qDep: f.qDep,
      turb: f.turb, coalCells: f.coalCells,
      rhs: finest.rhs, p: finest.p0,
      partials: budget?.partials, out: budget?.out,
    });
    views = [view(f.vel0, f.vel1, f.T0, f.T1, f.q0, f.q1), view(f.vel1, f.vel0, f.T1, f.T0, f.q1, f.q0)];
    parity0Vel = f.vel0;
    levels = f.pressure.map((level, i) => {
      const coarse = f.pressure[i + 1];
      return {
        smooth: [
          { level, coarse, pIn: level.p0, pOut: level.p1 },
          { level, coarse, pIn: level.p1, pOut: level.p0 },
        ],
        transfer: { level, coarse, pIn: level.p0, pOut: level.p0 },
      };
    });
    // Build every bind group now: none are created inside the substep loop.
    for (const b of views) {
      for (const p of substepPasses()) scheduler.bindGroup(p, b);
    }
    levels.forEach((l, i) => {
      const mg = levelPasses(i);
      for (const s of l.smooth) scheduler.bindGroup(mg.smooth, s);
      if (i + 1 < levels.length) {
        scheduler.bindGroup(mg.restrict, l.transfer);
        scheduler.bindGroup(mg.prolong, l.transfer);
      }
    });
  }

  function substepPasses() {
    return [
      passes.emit, passes.air, passes.update, passes.coalClear, passes.coalPair, passes.coalCollide,
      ...(budgeted ? [passes.budgetPartial, passes.budgetTotal] : []),
      passes.apply, passes.wet, passes.canopy, passes.surfaceEnergy, passes.soil, passes.eddy,
      passes.advect, passes.buoyancy, passes.boundaries, passes.divergence, passes.project,
    ];
  }

  function swap(f: SolverFields): void {
    [f.vel0, f.vel1] = [f.vel1, f.vel0];
    [f.T0, f.T1] = [f.T1, f.T0];
    [f.q0, f.q1] = [f.q1, f.q0];
  }

  /** The finest level runs the fine module's passes; every coarser level the coarse module's. */
  function levelPasses(index: number) {
    const fine = { smooth: passes.smooth, restrict: passes.restrict, prolong: passes.prolong };
    if (index === 0 || !passes.smoothCoarse || !passes.restrictCoarse || !passes.prolongCoarse) return fine;
    return { smooth: passes.smoothCoarse, restrict: passes.restrictCoarse, prolong: passes.prolongCoarse };
  }

  function vCycle(pass: GPUComputePassEncoder, index: number): void {
    const l = levels[index]!;
    const mg = levelPasses(index);
    const smooth = (count: number) => {
      for (let i = 0; i < count; i++) scheduler.run(pass, mg.smooth, l.smooth[i % 2]!, l.smooth[i % 2]!);
    };
    if (index + 1 >= levels.length) {
      smooth(v.multigrid.coarseSmooths);
      return;
    }
    smooth(v.multigrid.smooths);
    scheduler.run(pass, mg.restrict, l.transfer, l.transfer);
    vCycle(pass, index + 1);
    scheduler.run(pass, mg.prolong, l.transfer, l.transfer);
    smooth(v.multigrid.smooths);
  }

  return {
    variant: v,
    params: paramsUniform,
    setFields,
    staging: (substeps) => ensureStaging(substeps).writer,
    upload(substeps) {
      const { buffer, writer: w } = ensureStaging(substeps);
      device.queue.writeBuffer(buffer, 0, w.buffer, 0, substeps * layout.STRIDE);
    },
    recordSubstep(enc, slot, d, timestampWrites) {
      if (!fields || !views || !staging) throw new Error('solver: setFields and staging come first');
      const f = fields;
      const base = slot * layout.STRIDE;
      enc.copyBufferToBuffer(staging, base + layout.params, paramsUniform, 0, opts.paramsBytes);
      enc.copyBufferToBuffer(staging, base + layout.emitters, emitterUniform, 0, opts.emitterBytes);

      const b = f.vel0 === parity0Vel ? views[0] : views[1];
      const finest = f.pressure[0]!;
      const g: SubstepGrid = {
        ...d,
        n: levelDims(finest),
        cells: f.n,
        wetSlots: f.surfaceSlots,
        floorSlots: f.floorSlots,
      };
      const x = d.physics;
      const pass = enc.beginComputePass({
        label: `${opts.label} substep`,
        ...(timestampWrites && { timestampWrites }),
      });
      if (d.maxWater > 0) scheduler.run(pass, passes.emit, b, g);
      if (d.maxAir > 0) scheduler.run(pass, passes.air, b, g);
      scheduler.run(pass, passes.update, b, g);
      if (x.coalescence) {
        for (const p of [passes.coalClear, passes.coalPair, passes.coalCollide]) scheduler.run(pass, p, b, g);
      }
      if (b.out) {
        scheduler.run(pass, passes.budgetPartial, b, g);
        scheduler.run(pass, passes.budgetTotal, b, g);
      }
      scheduler.run(pass, passes.apply, b, g);
      scheduler.run(pass, passes.wet, b, g);
      if (x.canopy) scheduler.run(pass, passes.canopy, b, g);
      if (x.surfaceEnergy) scheduler.run(pass, passes.surfaceEnergy, b, g);
      if (x.soil) scheduler.run(pass, passes.soil, b, g);
      if (x.eddy) scheduler.run(pass, passes.eddy, b, g);
      for (const p of [passes.advect, passes.buoyancy, passes.boundaries, passes.divergence]) {
        scheduler.run(pass, p, b, g);
      }
      for (let i = 0; i < d.pressureCycles; i++) vCycle(pass, 0);
      scheduler.run(pass, passes.project, b, g);
      pass.end();
      swap(f);
    },
    destroy() {
      paramsUniform.destroy();
      emitterUniform.destroy();
      staging?.destroy();
      staging = null;
      // Bind groups hold the buffers they name; drop them with the rest.
      scheduler.reset();
      fields = null;
      views = null;
      levels = [];
    },
  };
}
