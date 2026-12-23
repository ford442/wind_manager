import { PHYSICS_SCHEMA } from '../physics/params';
import { compassPoint } from '../physics/wind';

/**
 * Current weather from Open-Meteo (https://open-meteo.com, free, no key) to
 * seed the ambient parameters. Temperature and humidity are applied on import;
 * the wind is offered as the ambient wind (src/physics/wind.ts) and applied
 * only when the user asks, so an import never changes a scenario's air flow
 * by itself. Requests go straight from the browser to Open-Meteo; nothing else
 * is sent anywhere.
 */

export const FORECAST_URL = 'https://api.open-meteo.com/v1/forecast';
export const GEOCODING_URL = 'https://geocoding-api.open-meteo.com/v1/search';

export interface Place {
  name: string;
  latitude: number;
  longitude: number;
}

export interface CurrentWeather {
  place: Place;
  /** Observation time (ISO 8601, local to the place). */
  time: string;
  temperatureC: number;
  rhPct: number;
  windMs: number;
  /** Direction the wind blows from (degrees, meteorological). */
  windFromDeg: number;
}

export type Fetch = (url: string, init?: { signal?: AbortSignal }) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

function finite(v: unknown, what: string): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error(`Open-Meteo: missing ${what}`);
  return v;
}

async function getJson(fetchFn: Fetch, url: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
  const res = await fetchFn(url, signal ? { signal } : undefined);
  const body = (await res.json().catch(() => null)) as Record<string, unknown> | null;
  if (!res.ok || !body || body.error) {
    const reason = typeof body?.reason === 'string' ? body.reason : `HTTP ${res.status}`;
    throw new Error(`Open-Meteo: ${reason}`);
  }
  return body;
}

/** "lat, lon" in decimal degrees, or null if `text` is not a coordinate pair. */
export function parseCoordinates(text: string): { latitude: number; longitude: number } | null {
  const m = /^\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*$/.exec(text);
  if (!m) return null;
  const latitude = Number(m[1]);
  const longitude = Number(m[2]);
  if (Math.abs(latitude) > 90 || Math.abs(longitude) > 180) return null;
  return { latitude, longitude };
}

/** A place name or "lat, lon" → coordinates (Open-Meteo geocoding for names). */
export async function resolvePlace(query: string, fetchFn: Fetch = fetch, signal?: AbortSignal): Promise<Place> {
  const coords = parseCoordinates(query);
  if (coords) return { name: `${coords.latitude.toFixed(3)}, ${coords.longitude.toFixed(3)}`, ...coords };
  const name = query.trim();
  if (!name) throw new Error('Enter a place name or "lat, lon"');
  const url = `${GEOCODING_URL}?${new URLSearchParams({ name, count: '1', language: 'en', format: 'json' })}`;
  const body = await getJson(fetchFn, url, signal);
  const hit = Array.isArray(body.results) ? (body.results[0] as Record<string, unknown> | undefined) : undefined;
  if (!hit) throw new Error(`No place found for "${name}"`);
  const label = [hit.name, hit.admin1, hit.country].filter((s) => typeof s === 'string' && s).join(', ');
  return { name: label || name, latitude: finite(hit.latitude, 'latitude'), longitude: finite(hit.longitude, 'longitude') };
}

export function forecastUrl(place: Pick<Place, 'latitude' | 'longitude'>): string {
  return `${FORECAST_URL}?${new URLSearchParams({
    latitude: place.latitude.toFixed(4),
    longitude: place.longitude.toFixed(4),
    current: 'temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m',
    wind_speed_unit: 'ms',
    temperature_unit: 'celsius',
  })}`;
}

export async function fetchCurrentWeather(place: Place, fetchFn: Fetch = fetch, signal?: AbortSignal): Promise<CurrentWeather> {
  const body = await getJson(fetchFn, forecastUrl(place), signal);
  const c = body.current as Record<string, unknown> | undefined;
  if (!c) throw new Error('Open-Meteo: no current conditions');
  return {
    place,
    time: typeof c.time === 'string' ? c.time : '',
    temperatureC: finite(c.temperature_2m, 'temperature'),
    rhPct: finite(c.relative_humidity_2m, 'humidity'),
    windMs: finite(c.wind_speed_10m, 'wind speed'),
    windFromDeg: finite(c.wind_direction_10m, 'wind direction'),
  };
}

export interface AmbientSeed {
  tAmb: number;
  rhAmb: number;
  /** What was clamped to the solver's range. */
  notes: string[];
}

/** Weather → the solver's ambient temperature and humidity, clamped to their ranges. */
export function ambientFromWeather(w: Pick<CurrentWeather, 'temperatureC' | 'rhPct'>): AmbientSeed {
  const notes: string[] = [];
  const clamp = (v: number, key: 'tAmb' | 'rhAmb', unit: string) => {
    const s = PHYSICS_SCHEMA[key];
    const step = s.step;
    const out = Math.max(s.min, Math.min(s.max, Math.round(v / step) * step));
    if (v < s.min || v > s.max) notes.push(`${s.label} ${v.toFixed(1)} ${unit} is outside ${s.min}–${s.max} ${unit}; using ${out}`);
    return out;
  };
  return { tAmb: clamp(w.temperatureC, 'tAmb', '°C'), rhAmb: clamp(w.rhPct, 'rhAmb', '%'), notes };
}

/** Below this the wind is reported as calm and not offered. */
export const CALM_MS = 0.2;

export interface WindSeed {
  windSpeed: number;
  windFromDeg: number;
  /** What was clamped to the solver's range. */
  notes: string[];
}

/**
 * Weather → the solver's ambient wind, or null when calm. The report is the
 * 10 m wind; the solver blows it uniformly at every height.
 */
export function windFromWeather(w: Pick<CurrentWeather, 'windMs' | 'windFromDeg'>): WindSeed | null {
  if (!(w.windMs >= CALM_MS)) return null;
  const s = PHYSICS_SCHEMA.windSpeed;
  const notes: string[] = [];
  if (w.windMs > s.max) notes.push(`${s.label} ${w.windMs.toFixed(1)} m/s is above ${s.max} m/s; using ${s.max}`);
  return {
    windSpeed: Math.min(s.max, Math.round(w.windMs * 10) / 10),
    windFromDeg: Math.round(((w.windFromDeg % 360) + 360) % 360),
    notes,
  };
}

/** "from the WSW at 3.2 m/s" */
export function describeWind(speed: number, fromDeg: number): string {
  return speed < CALM_MS ? 'calm' : `from the ${compassPoint(fromDeg)} at ${speed.toFixed(1)} m/s`;
}
