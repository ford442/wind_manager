import type { Params } from './params';
import { applySliceTier } from './tiers';
import { defaultParams } from './params';
import { createEmitter, clampEmitterPosition, type Emitter } from './emitters';
import { LAYOUT, heroTreeReachFt, sceneX } from '../render/sceneLayout';

export interface SimPreset {
  id: string;
  label: string;
  hint: string;
  patch: Partial<Omit<Params, 'emitters' | 'selectedEmitterId'>>;
  emitters: (Partial<Emitter> & Pick<Emitter, 'type' | 'y'> & { x?: number; xFrac?: number })[];
  selectedEmitter?: number;
}

type EmitterDef = SimPreset['emitters'][number];

function em(
  type: Emitter['type'],
  xOrFrac: number,
  y: number,
  partial?: Partial<Emitter> & { useFrac?: boolean },
): EmitterDef {
  const useFrac = partial?.useFrac ?? xOrFrac <= 1.0;
  const { useFrac: _, ...rest } = partial ?? {};
  if (useFrac) {
    return { type, xFrac: xOrFrac, y, ...rest };
  }
  return { type, x: xOrFrac, y, ...rest };
}

export const SIM_PRESETS: SimPreset[] = [
  {
    id: 'default',
    label: 'Default — single center spray',
    hint: 'Baseline water emitter near mid-domain.',
    patch: {},
    emitters: [em('water', LAYOUT.emitterCenter, 0.3, { useFrac: true })],
  },
  {
    id: 'vertical-hose-left',
    label: 'Strong vertical hose (left) — downdraft + distant sway',
    hint: 'Tight column on the left; cold air sinks and fans out — watch grass and far trees.',
    patch: {
      latentOn: true,
      overlay: 2,
      tAmb: 32,
      rhAmb: 18,
      showTrees: true,
      showGrass: true,
      showTracers: true,
      showTracerStreaks: true,
      showArrows: false,
      showDroplets: true,
      grassStiffness: 0.55,
    },
    emitters: [
      em('water', LAYOUT.emitterLeft, 0.28, {
        useFrac: true,
        angleDeg: 0,
        spreadDeg: 11,
        speed: 14.5,
        rate: 12000,
        rMinUm: 40,
        rMaxUm: 650,
      }),
    ],
  },
  {
    id: 'angled-crossflow',
    label: 'Angled spray — cross flow along floor',
    hint: 'Jet tilted right creates a diagonal column and a strong horizontal gust at ground level.',
    patch: {
      latentOn: true,
      overlay: 1,
      tAmb: 30,
      rhAmb: 22,
      showTrees: true,
      showGrass: true,
      showWetGround: true,
      showTracers: true,
    },
    emitters: [
      em('water', 0.1, 0.34, {
        useFrac: true,
        angleDeg: 26,
        spreadDeg: 16,
        speed: 12,
        rate: 9500,
      }),
    ],
  },
  {
    id: 'water-plus-air',
    label: 'Multiple water + air sources',
    hint: 'Evaporative downdraft from the left plus a momentum-only air stream steering the outflow.',
    patch: {
      latentOn: true,
      overlay: 1,
      showTrees: true,
      showGrass: true,
      showHouses: true,
    },
    emitters: [
      em('water', LAYOUT.emitterLeft, 0.3, {
        useFrac: true,
        angleDeg: 4,
        spreadDeg: 13,
        speed: 13,
        rate: 10000,
      }),
      em('air', 0.58, 0.48, {
        useFrac: true,
        angleDeg: -18,
        spreadDeg: 24,
        speed: 11,
        rate: 7000,
      }),
    ],
    selectedEmitter: 0,
  },
  {
    id: 'latent-off',
    label: 'Latent heat OFF — momentum only',
    hint: 'Same spray geometry but no evaporative cooling — expect updraft instead of downdraft.',
    patch: {
      latentOn: false,
      overlay: 2,
      tAmb: 30,
      rhAmb: 20,
      showDroplets: true,
    },
    emitters: [
      em('water', LAYOUT.emitterLeft, 0.32, {
        useFrac: true,
        angleDeg: 0,
        spreadDeg: 14,
        speed: 12,
        rate: 9000,
      }),
    ],
  },
  {
    id: 'dry-hot',
    label: 'Low humidity / high temp contrast',
    hint: 'Hot dry ambient air maximizes evaporative cooling and downdraft strength.',
    patch: {
      latentOn: true,
      overlay: 2,
      tAmb: 42,
      rhAmb: 6,
      showTrees: true,
      showGrass: true,
      showWetGround: true,
    },
    emitters: [
      em('water', LAYOUT.emitterLeft, 0.3, {
        useFrac: true,
        angleDeg: 0,
        spreadDeg: 12,
        speed: 13.5,
        rate: 11000,
        rMinUm: 35,
        rMaxUm: 550,
      }),
    ],
  },
  {
    id: 'tree-shake',
    label: '100 ft tree shake — hero demo',
    hint: 'Hose at the left fence; the outflow rides over and around the three houses and travels ~90+ ft to the tall canopy on the right, and through it (canopy drag on).',
    patch: {
      latentOn: true,
      // The crowns are porous: the gust pushes through the foliage, not past a ghost.
      canopyDrag: true,
      overlay: 1,
      tAmb: 34,
      rhAmb: 12,
      showTrees: true,
      showGrass: true,
      showHouses: true,
      showGroundMist: true,
      showWetGround: true,
      showTracers: true,
      showTracerStreaks: true,
      grassStiffness: 0.42,
      grassDensity: 140,
      showArrows: false,
      showDroplets: true,
    },
    emitters: [
      em('water', LAYOUT.emitterLeft, 0.22, {
        useFrac: true,
        angleDeg: 5,
        spreadDeg: 9,
        speed: 15,
        rate: 16500,
        rMinUm: 30,
        rMaxUm: 500,
      }),
    ],
  },
  {
    id: 'house-spray',
    label: 'Spray into the left house — wall splash + lateral gust',
    hint: 'Hose aimed flat at the first house: the wall gets wet, cooled air sheds along the wall and floor instead of through the house.',
    patch: {
      latentOn: true,
      solidObstacles: true,
      overlay: 1,
      tAmb: 32,
      rhAmb: 15,
      showHouses: true,
      showTrees: true,
      showGrass: true,
      showWetGround: true,
      showTracers: true,
      showTracerStreaks: true,
      showArrows: true,
      showDroplets: true,
    },
    emitters: [
      // ~2 m short of house 0's left wall (LAYOUT.houses[0], x ≈ 8.4 m on the default yard).
      em('water', LAYOUT.houses[0].xFrac - 0.08, 0.35, {
        useFrac: true,
        angleDeg: 76,
        spreadDeg: 7,
        speed: 12,
        rate: 12000,
        rMinUm: 40,
        rMaxUm: 500,
      }),
    ],
  },
  {
    id: 'microburst-puddle',
    label: 'Microburst + puddling',
    hint: 'Heavy sustained spray builds wet ground and near-surface humidity for a microburst-like outflow.',
    patch: {
      latentOn: true,
      overlay: 3,
      tAmb: 33,
      rhAmb: 15,
      showWetGround: true,
      showGroundMist: true,
      showGrass: true,
      showTrees: true,
      showDroplets: true,
      showTracers: true,
    },
    emitters: [
      em('water', LAYOUT.emitterLeft, 0.26, {
        useFrac: true,
        angleDeg: 2,
        spreadDeg: 10,
        speed: 14,
        rate: 16500,
        rMinUm: 45,
        rMaxUm: 700,
      }),
    ],
  },
  {
    id: 'dual-hose',
    label: 'Twin hoses — converging gusts',
    hint: 'Two water columns from left and right; gusts collide and swirl near center.',
    patch: {
      latentOn: true,
      overlay: 1,
      showTrees: true,
      showGrass: true,
      showTracers: true,
    },
    emitters: [
      em('water', LAYOUT.emitterLeft, 0.32, {
        useFrac: true,
        angleDeg: 8,
        spreadDeg: 12,
        speed: 12,
        rate: 8000,
      }),
      em('water', LAYOUT.emitterRight, 0.32, {
        useFrac: true,
        angleDeg: -8,
        spreadDeg: 12,
        speed: 12,
        rate: 8000,
      }),
    ],
  },
  // --- Extended physics (docs/physics.md "Extended physics"): one preset per term. ---
  {
    id: 'les-front',
    label: 'LES outflow front — Smagorinsky eddy mixing',
    hint: 'Smagorinsky eddy viscosity on: shear in the spray jet and the outflow head mixes warm air into the cold core and drains the eddies’ energy, as subgrid turbulence does. Toggle it off to compare (and see the vorticity confinement preset for the opposite, non-physical knob).',
    patch: {
      latentOn: true,
      turbulence: true,
      overlay: 2,
      tAmb: 34,
      rhAmb: 12,
      showTracers: true,
      showTracerStreaks: true,
      showArrows: false,
    },
    emitters: [
      em('water', LAYOUT.emitterLeft, 0.25, {
        useFrac: true, angleDeg: 3, spreadDeg: 10, speed: 15, rate: 16500, rMinUm: 30, rMaxUm: 500,
      }),
    ],
  },
  {
    id: 'vortex-confinement',
    label: 'Vorticity confinement (non-physical visual knob)',
    hint: 'NOT physics: vorticity confinement re-injects the small eddies the semi-Lagrangian step smooths away. Compare with the LES preset.',
    patch: {
      latentOn: true,
      vortConfinement: true,
      vortEps: 0.6,
      overlay: 1,
      tAmb: 34,
      rhAmb: 12,
      showTracers: true,
      showTracerStreaks: true,
      showArrows: false,
    },
    emitters: [
      em('water', LAYOUT.emitterLeft, 0.25, {
        useFrac: true, angleDeg: 3, spreadDeg: 10, speed: 15, rate: 16500, rMinUm: 30, rMaxUm: 500,
      }),
    ],
  },
  {
    id: 'drop-size-sorting',
    label: 'Drop-size sorting — Rosin–Rammler spray in a crosswind',
    hint: 'A Rosin–Rammler spray (X = 250 µm, n = 1.6) leans into an air stream: large drops fall out near the nozzle, small ones drift and evaporate downwind.',
    patch: {
      latentOn: true,
      overlay: 3,
      tAmb: 32,
      rhAmb: 20,
      showDroplets: true,
      showArrows: true,
    },
    emitters: [
      em('water', 0.3, 0.5, {
        useFrac: true, angleDeg: 35, spreadDeg: 8, speed: 9, rate: 9000,
        rMinUm: 15, rMaxUm: 1400, dist: 'rosin-rammler', dScaleUm: 250, dShape: 1.6,
      }),
      em('air', 0.22, 1.2, { useFrac: true, angleDeg: 90, spreadDeg: 18, speed: 7, rate: 6000 }),
    ],
  },
  {
    id: 'coalescence',
    label: 'Collision–coalescence — dense mist grows drops',
    hint: 'A dense log-normal mist (median 60 µm, σg 1.8) with coalescence on: colliding drops merge, the spectrum broadens, and the big ones rain out sooner.',
    patch: {
      latentOn: true,
      coalescence: true,
      coalescenceEff: 1,
      overlay: 3,
      tAmb: 30,
      rhAmb: 35,
      showDroplets: true,
    },
    emitters: [
      em('water', LAYOUT.emitterCenter, 0.3, {
        useFrac: true, angleDeg: 0, spreadDeg: 6, speed: 11, rate: 20000,
        rMinUm: 10, rMaxUm: 600, dist: 'lognormal', dScaleUm: 60, dShape: 1.8,
      }),
    ],
  },
  {
    id: 'canopy-spray',
    label: 'Spray into the canopy — wet leaves cool the crown',
    hint: 'Canopy drag on: a hose aimed into the hero tree — the foliage catches the spray, slows the jet, and the wet leaves keep evaporating after the drops are gone.',
    patch: {
      latentOn: true,
      canopyDrag: true,
      canopyLad: 2,
      overlay: 2,
      tAmb: 33,
      rhAmb: 15,
      showTrees: true,
      showDroplets: true,
      showTracers: true,
    },
    emitters: [
      em('water', 0.8, 0.4, { useFrac: true, angleDeg: 38, spreadDeg: 8, speed: 13, rate: 12000, rMinUm: 30, rMaxUm: 400 }),
    ],
  },
  {
    id: 'katabatic',
    label: 'Katabatic drain — cold pool on a slope',
    hint: 'Terrain on: the spray at the top of a 2 m slope cools the air, and the cold pool drains downhill (to the left) under its own weight.',
    patch: {
      latentOn: true,
      terrain: 'slope',
      terrainRise: 2,
      overlay: 2,
      tAmb: 33,
      rhAmb: 15,
      showTracers: true,
      showTracerStreaks: true,
      showArrows: false,
    },
    emitters: [
      em('water', 0.86, 0.3, { useFrac: true, angleDeg: 0, spreadDeg: 10, speed: 12, rate: 14000, rMinUm: 30, rMaxUm: 500 }),
    ],
  },
  {
    id: 'sunny-afternoon',
    label: 'Sunny afternoon — sun-heated ground vs the downdraft',
    hint: 'Surface energy balance on: the sun heats the lawn (not the shaded patches under trees and beside houses), thermals rise, and the spray’s cold outflow has to push through them.',
    patch: {
      latentOn: true,
      surfaceEnergy: true,
      sunFlux: 850,
      sunAngleDeg: 35,
      overlay: 2,
      tAmb: 32,
      rhAmb: 20,
      showTracers: true,
      showTracerStreaks: true,
      showArrows: false,
    },
    emitters: [
      em('water', LAYOUT.emitterLeft, 0.25, { useFrac: true, angleDeg: 4, spreadDeg: 10, speed: 14, rate: 14000, rMinUm: 30, rMaxUm: 500 }),
    ],
  },
  {
    id: 'soil-sprinkler',
    label: 'Sprinkler on dry soil — water soaks in and cools the lawn',
    hint: 'Sun-heated ground over the soil column, starting dry: the sprinkler’s drops soak into the loam instead of vaporizing where they land, and the wet patch evaporates from the soil, staying cooler than the sunlit lawn. Turn the sprinkler off to watch it dry out and warm up again.',
    patch: {
      latentOn: true,
      surfaceEnergy: true,
      soilColumn: true,
      soilMoisture: 30,
      sunFlux: 850,
      sunAngleDeg: 35,
      overlay: 2,
      tAmb: 32,
      rhAmb: 20,
      showTracers: true,
      showTracerStreaks: true,
      showArrows: false,
    },
    emitters: [
      em('water', LAYOUT.emitterLeft, 0.3, { useFrac: true, angleDeg: 40, spreadDeg: 14, speed: 8, rate: 14000, rMinUm: 150, rMaxUm: 800 }),
    ],
  },
];

type ScalarParamKey = {
  [K in keyof Params]: K extends 'emitters' | 'selectedEmitterId' ? never : K;
}[keyof Params];

function assignScalar<K extends ScalarParamKey>(
  target: Params,
  key: K,
  value: Params[K],
): void {
  target[key] = value;
}

export function applyPreset(target: Params, preset: SimPreset): void {
  // Presets describe the high tier's run; the device's tier stays, with its
  // pool and its default grid (src/sim/tiers.ts).
  const tier = target.tier;
  const defaults = defaultParams();
  for (const key of Object.keys(defaults) as ScalarParamKey[]) {
    assignScalar(target, key, preset.patch[key] ?? defaults[key]);
  }
  applySliceTier(target, tier);

  target.emitters = preset.emitters.map((def) => {
    const x = def.x ?? sceneX(target, def.xFrac ?? LAYOUT.emitterCenter);
    const em = createEmitter(def.type, x, def.y, def);
    clampEmitterPosition(em, target);
    return em;
  });
  const sel = preset.selectedEmitter ?? 0;
  target.selectedEmitterId = target.emitters[sel]?.id ?? target.emitters[0]?.id ?? null;
}

export function presetHint(preset: SimPreset, params: Params): string {
  if (preset.id === 'tree-shake') {
    const ft = Math.round(heroTreeReachFt(params));
    return `${preset.hint} (hero tree ~${ft} ft downwind)`;
  }
  return preset.hint;
}

export function getPreset(id: string): SimPreset | undefined {
  return SIM_PRESETS.find((p) => p.id === id);
}
