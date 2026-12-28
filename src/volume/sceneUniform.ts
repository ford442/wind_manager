import { MAX_EMITTERS } from '../sim/emitters';
import { viewPrefs } from '../ui/viewPrefs';
import type { UniformWriter } from '../sim/uniformWriter';
import { windVector } from '../physics/wind';
import { pressureScale, shaderUnit } from '../scale/fields';
import { virtualTemperature } from '../analysis/theory';
import { ambientHumidity } from '../physics/params';
import { SIDE_FIELD_CODES, slicePosition } from './sideSlice';
import { VOLUME_DOMAIN, spacing } from './grid';
import type { DrawArgs, Viewports } from './scene';
import { crownBoxes, sunView, type Box } from './sunShadow';
import { emitterWorldY } from './terrain';
import { MAX_TREES, type YardScene } from './yardScene';
import { YARD_FLAGS, YARD_LAYOUT, bladeCount, sunSky, type QualityTier } from './yardUniform';

/** Fills `YardU` (vol_scene / yard_*.wgsl) for one displayed frame. */

/** Narrowest blade (px): a sample apart at 4 samples per pixel, a pixel at 1. */
const MIN_BLADE_PX = { 1: 1, 4: 0.7 } as const;
/** Bloom threshold (scene radiance) and the dust puff cross-section (m²). */
const BLOOM_THRESHOLD = 1.6;
const DUST_AREA = 0.004;
/** Tracer streak: the path over the last 0.8 s (capped at 1 m in the shader). */
const STREAK_SECONDS = 0.8;
/** Humidity haze: σ0 (1/m) and the Hänel growth exponent; background fog (1/m). */
const HAZE_SIGMA0 = 0.002;
const HAZE_GAMMA = 0.65;
const FOG = 0.0011;
const LAWN: [number, number, number] = [0.06, 0.12, 0.032];

/** What a frame draws. */
export interface FrameCounts { blades: number; leaves: number; drops: number; tracers: number; dust: number; march: boolean; sunlit: boolean }

/** What carries over from one frame to the next. */
export interface SceneMotion {
  /** Scene clock (s): advances by each frame's scene step, so it stops while paused. */
  clock: number;
  prevViewProj: Float32Array | null;
}

export interface YardFrame {
  yard: YardScene;
  /** Boxes of the meshes that cast shadows. */
  meshCasters: readonly Box[];
  /** Mist grid size. */
  mist: [number, number, number];
  /** The yard view's size, full and half; null when only the side view is drawn. */
  screen: { w: number; h: number; hw: number; hh: number } | null;
  tier: QualityTier;
  frame: number;
  historyValid: boolean;
  /** The 4-sample colour target is rg11b10ufloat. */
  packed: boolean;
  /** The slice's colour range, in its field's display unit. */
  range: { lo: number; hi: number };
}

export function packYardUniform(writer: UniformWriter, a: DrawArgs, vp: Viewports, view: YardFrame, motion: SceneMotion): FrameCounts {
  const { yard, meshCasters, mist, screen, tier, frame, historyValid, packed } = view;
  const L = YARD_LAYOUT;
  const p = a.params;
  const g = a.fields.grid;
  const yardRect = vp.yard ?? [0, 0, 1, 1];
  const cam = a.camera.viewProj(yardRect[2] / Math.max(1, yardRect[3]));
  const vpm = Float32Array.from(cam.viewProj);
  const f32 = (off: number, vals: readonly number[]) => vals.forEach((x, i) => writer.f32(off + i * 4, x));
  const u32 = (off: number, vals: readonly number[]) => vals.forEach((x, i) => writer.u32(off + i * 4, x));
  f32(L.view_proj, [...vpm]);
  f32(L.inv_view_proj, [...cam.invViewProj]);
  f32(L.prev_view_proj, [...(motion.prevViewProj ?? vpm)]);
  motion.prevViewProj = vpm;
  f32(L.cam_pos, cam.eye);
  motion.clock += a.dt;
  writer.f32(L.time, motion.clock);
  f32(L.domain, [VOLUME_DOMAIN.w, VOLUME_DOMAIN.h, VOLUME_DOMAIN.d]);
  writer.f32(L.t_amb, p.tAmb);
  f32(L.h, spacing(g));
  writer.f32(L.dt, a.dt);
  u32(L.n, [g.nx, g.ny, g.nz]);
  u32(L.mist_n, mist);
  writer.u32(L.frame, frame);
  const sun = sunSky(p.sunElevationDeg, p.sunAzimuthDeg);
  f32(L.sun_dir, sun.dir);
  writer.f32(L.exposure, 2 ** p.exposureEv);
  f32(L.sun_color, sun.color);
  writer.f32(L.mist_gain, p.showVolume ? p.mistGain : 0);
  f32(L.sky_zenith, sun.zenith);
  writer.f32(L.haze_gain, p.showVolume ? p.hazeGain : 0);
  f32(L.sky_horizon, sun.horizon);
  writer.f32(L.contrast, Math.max(0.2, p.volumeContrast));
  f32(L.ground_color, LAWN);
  const blades = p.showGrass ? bladeCount(tier) : 0;
  writer.u32(L.n_blades, blades);
  f32(L.screen, screen ? [screen.w, screen.h, screen.hw, screen.hh] : [1, 1, 1, 1]);
  f32(L.yard_rect, yardRect);
  f32(L.side_rect, vp.side ?? [0, 0, 1, 1]);
  f32(L.side, [slicePosition(p), SIDE_FIELD_CODES[p.sideField], p.sideAxis === 'x' ? 1 : 0, 0]);
  const unit = shaderUnit(p.sideField);
  f32(L.range, [
    view.range.lo / unit, view.range.hi / unit, pressureScale(p.dt), virtualTemperature(p.tAmb, ambientHumidity(p)),
  ]);
  const ems = p.emitters.slice(0, MAX_EMITTERS);
  const tracers = p.showTracers ? tier.tracers : 0;
  const dust = p.showDust ? tier.dust : 0;
  u32(L.counts, [p.maxDroplets, ems.length, tracers, dust]);
  f32(L.post, [p.bloom, BLOOM_THRESHOLD, p.tonemap === 'agx' ? 0 : p.tonemap === 'aces' ? 1 : 2, a.headroom]);
  f32(L.wind_vis, [1, p.dustThreshold, DUST_AREA, STREAK_SECONDS]);
  u32(L.march, [tier.marchSteps, Math.min(MAX_TREES, yard.trees.length), tier.leavesPerTree, tier.sunSteps]);
  f32(L.haze, [HAZE_SIGMA0, HAZE_GAMMA, p.rhAmb / 100, FOG]);
  // The blade patch: ahead of the walker; between the orbit target and the eye.
  const eye = cam.eye;
  const fwd = a.camera.forward();
  const fl = Math.hypot(fwd[0], fwd[2]) || 1;
  const centre = a.camera.mode === 'walk'
    ? [eye[0] + (fwd[0] / fl) * tier.grassRadius * 0.45, eye[2] + (fwd[2] / fl) * tier.grassRadius * 0.45]
    : [(a.camera.target[0] + eye[0]) / 2, (a.camera.target[2] + eye[2]) / 2];
  f32(L.grass, [centre[0]!, centre[1]!, tier.grassSpacing, tier.grassRadius]);
  const sv = sunView(sun.dir, [...meshCasters, ...crownBoxes(yard, windVector(p))]);
  f32(L.sun_view_proj, [...sv.viewProj]);
  f32(L.shadow, [tier.shadowSize, Math.max(...sv.extent) / tier.shadowSize, tier.shadowTaps, 0]);
  f32(L.lod, [yardRect[3] / 2 / Math.tan(a.camera.fovY / 2), tier.bladeErrorPx, MIN_BLADE_PX[tier.samples], 0]);
  ems.forEach((em, i) => f32(L.emitters + i * 16, [em.x, emitterWorldY(a.fields.ground, em), em.z, em.type === 'air' ? 1 : 0]));

  // The march draws the mist and the dust: either one needs it.
  const march = p.showVolume || dust > 0;
  let flags = YARD_FLAGS.shadow;
  if (march) flags |= YARD_FLAGS.volume;
  if (p.showDroplets) flags |= YARD_FLAGS.drops;
  if (p.showGrass) flags |= YARD_FLAGS.grass;
  if (p.showLeaves) flags |= YARD_FLAGS.leaves;
  if (p.showThermal) flags |= YARD_FLAGS.thermal;
  if (tracers) flags |= YARD_FLAGS.tracers;
  if (dust) flags |= YARD_FLAGS.dust;
  if (historyValid) flags |= YARD_FLAGS.history;
  if (viewPrefs.palette === 'cvd') flags |= YARD_FLAGS.cvd;
  if (!a.fields.ground.flat) flags |= YARD_FLAGS.terrain;
  if (tier.samples > 1) {
    flags |= YARD_FLAGS.msaa;
    if (packed) flags |= YARD_FLAGS.packed;
  }
  writer.u32(L.flags, flags);
  return {
    blades, tracers, dust, march,
    leaves: p.showLeaves ? yard.trees.length * tier.leavesPerTree : 0,
    drops: p.showDroplets ? p.maxDroplets : 0,
    sunlit: sun.color.some((c) => c > 0),
  };
}
