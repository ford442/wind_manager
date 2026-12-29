/**
 * The readout's numbers as words: what the panel shows and what a screen
 * reader hears. Pure (tested on its own).
 */

import type { ProbeReading } from '../instruments/layout';
import { formatNumber } from './fields';

/** Below this (m/s) the air is called calm and gets no direction. */
const CALM = 0.005;

const ARROWS = ['→', '↗', '↑', '↖', '←', '↙', '↓', '↘'] as const;
const TOWARD = [
  'toward the right', 'toward the right and up', 'upward', 'toward the left and up',
  'toward the left', 'toward the left and down', 'downward', 'toward the right and down',
] as const;
const COMPASS = ['north', 'north-east', 'east', 'south-east', 'south', 'south-west', 'west', 'north-west'] as const;

const sector = (deg: number) => ((Math.round(deg / 45) % 8) + 8) % 8;

/** A wind as text: `shown` for the panel, `spoken` for screen readers. */
export interface WindText {
  shown: string;
  spoken: string;
}

/** The slice's wind in its x (right) – y (up) plane: the angle it blows toward, 0° right, 90° up. */
export function describeWind2d(u: number, v: number): WindText {
  const speed = Math.hypot(u, v);
  if (speed < CALM) return { shown: 'calm', spoken: 'calm' };
  const deg = (Math.atan2(v, u) * 180) / Math.PI;
  const s = sector(deg);
  return {
    shown: `${speed.toFixed(2)} m/s ${ARROWS[s]} ${formatNumber(deg, 0)}°`,
    spoken: `${speed.toFixed(2)} metres per second ${TOWARD[s]}`,
  };
}

/**
 * The yard's wind (x east, y up, z south): horizontal speed and the direction
 * it blows from (degrees clockwise from north, as the wind slider), and the
 * vertical component.
 */
export function describeWind3d(u: number, v: number, w: number): WindText {
  const flat = Math.hypot(u, w);
  const vertical = `${v >= 0 ? 'up' : 'down'} ${Math.abs(v).toFixed(2)}`;
  if (flat < CALM && Math.abs(v) < CALM) return { shown: 'calm', spoken: 'calm' };
  if (flat < CALM) {
    return { shown: `${vertical} m/s`, spoken: `${vertical} metres per second` };
  }
  const from = (Math.atan2(-u, w) * 180) / Math.PI;
  const deg = (Math.round(from) + 360) % 360;
  return {
    shown: `${flat.toFixed(2)} m/s from ${deg}°, ${vertical} m/s`,
    spoken: `${flat.toFixed(2)} metres per second from the ${COMPASS[sector(from)]}, ${vertical} metres per second`,
  };
}

export interface ReadingText {
  wind: string;
  temperature: string;
  anomaly: string;
  humidity: string;
  /** The whole reading as one sentence. */
  spoken: string;
}

/** What a sample says, against ambient temperature `tAmb` (°C); `dim` 2 is the slice. */
export function describeReading(r: ProbeReading, tAmb: number, dim: 2 | 3): ReadingText {
  const wind = dim === 2 ? describeWind2d(r.u, r.v) : describeWind3d(r.u, r.v, r.w);
  if (r.inSolid) {
    return { wind: 'inside a solid', temperature: '—', anomaly: '—', humidity: '—', spoken: 'inside a solid object' };
  }
  const dT = r.T - tAmb;
  const anomaly = `${dT > 0.005 ? '+' : ''}${formatNumber(dT, 2)} K`;
  const side = Math.abs(dT) < 0.005 ? 'at ambient' : `${Math.abs(dT).toFixed(2)} degrees ${dT > 0 ? 'above' : 'below'} ambient`;
  return {
    wind: wind.shown,
    temperature: `${formatNumber(r.T, 2)} °C`,
    anomaly,
    humidity: `${r.rh.toFixed(0)} %`,
    spoken: `wind ${wind.spoken}; temperature ${formatNumber(r.T, 2)} degrees Celsius, ${side}; relative humidity ${r.rh.toFixed(0)} percent`,
  };
}
