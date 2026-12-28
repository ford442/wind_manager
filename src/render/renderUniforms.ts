import type { Emitter } from '../sim/emitters';
import type { UniformWriter } from '../sim/uniformWriter';

/**
 * GPU uniform `RParams` of the slice's field renderer. Must match
 * `struct RParams` in `src/shaders/render.wgsl` (checked by
 * test/render/uniforms.test.ts). Keys are the WGSL field names in camelCase.
 */
export const RENDER_PARAMS_LAYOUT = {
  nx: 0,
  ny: 4,
  h: 8,
  mode: 12,
  tAmb: 16,
  qAmb: 20,
  canvasW: 24,
  canvasH: 28,
  showWet: 32,
  time: 36,
  maxTracers: 40,
  tracerLife: 44,
  showTracers: 48,
  showStreaks: 52,
  showGroundMoisture: 56,
  palette: 60,
  rangeLo: 64,
  rangeHi: 68,
  pressureScale: 72,
  BYTE_LENGTH: 80,
} as const;

/** One element of `emitters : array<EmitterVis>` in `render.wgsl`. */
export const EMITTER_VIS_LAYOUT = {
  pos: 0,
  angle: 8,
  spread: 12,
  selected: 16,
  typ: 20,
  STRIDE: 32,
} as const;

export interface RenderParamsInput {
  nx: number;
  ny: number;
  /** Cell size (m). */
  h: number;
  /** Overlay mode. */
  mode: number;
  tAmb: number;
  qAmb: number;
  canvasW: number;
  canvasH: number;
  showWet: boolean;
  /** Seconds on the frame clock (animates the wet-ground sparkle). */
  time: number;
  maxTracers: number;
  tracerLife: number;
  showTracers: boolean;
  showStreaks: boolean;
  showGroundMoisture: boolean;
  /** Colour-vision-deficiency safe palette. */
  cvdPalette: boolean;
  /** The shown overlay's colour range (RH as a fraction): src/scale/. */
  rangeLo: number;
  rangeHi: number;
  /** Pa per unit of the solver's pressure buffer (ρ_air / dt). */
  pressureScale: number;
}

export function packRenderParams(w: UniformWriter, v: RenderParamsInput): void {
  const L = RENDER_PARAMS_LAYOUT;
  w.u32(L.nx, v.nx);
  w.u32(L.ny, v.ny);
  w.f32(L.h, v.h);
  w.u32(L.mode, v.mode);
  w.f32(L.tAmb, v.tAmb);
  w.f32(L.qAmb, v.qAmb);
  w.f32(L.canvasW, v.canvasW);
  w.f32(L.canvasH, v.canvasH);
  w.f32(L.showWet, v.showWet ? 1 : 0);
  w.f32(L.time, v.time);
  w.u32(L.maxTracers, v.maxTracers);
  w.f32(L.tracerLife, v.tracerLife);
  w.f32(L.showTracers, v.showTracers ? 1 : 0);
  w.f32(L.showStreaks, v.showStreaks ? 1 : 0);
  w.f32(L.showGroundMoisture, v.showGroundMoisture ? 1 : 0);
  w.u32(L.palette, v.cvdPalette ? 1 : 0);
  w.f32(L.rangeLo, v.rangeLo);
  w.f32(L.rangeHi, v.rangeHi);
  w.f32(L.pressureScale, v.pressureScale);
}

/** Pack the gizmo of `em` into element `index` of the emitter array. */
export function packEmitterVis(w: UniformWriter, index: number, em: Emitter, selected: boolean): void {
  const L = EMITTER_VIS_LAYOUT;
  const base = index * L.STRIDE;
  w.f32(base + L.pos, em.x);
  w.f32(base + L.pos + 4, em.y);
  w.f32(base + L.angle, (em.angleDeg * Math.PI) / 180);
  w.f32(base + L.spread, (em.spreadDeg * Math.PI) / 180);
  w.f32(base + L.selected, selected ? 1 : 0);
  w.f32(base + L.typ, em.type === 'air' ? 1 : 0);
}
