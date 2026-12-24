import { describe, expect, it } from 'vitest';
import {
  ambientFromWeather,
  describeWind,
  windFromWeather,
  fetchCurrentWeather,
  forecastUrl,
  parseCoordinates,
  resolvePlace,
  type Fetch,
} from '../../src/analysis/weather';

function fakeFetch(routes: Record<string, { status?: number; body: unknown }>): Fetch & { urls: string[] } {
  const urls: string[] = [];
  const fn = (async (url: string) => {
    urls.push(url);
    const host = new URL(url).host;
    const r = routes[host];
    if (!r) throw new Error(`unexpected ${url}`);
    const status = r.status ?? 200;
    return { ok: status < 400, status, json: async () => r.body };
  }) as Fetch & { urls: string[] };
  fn.urls = urls;
  return fn;
}

describe('weather import', () => {
  it('parses coordinates', () => {
    expect(parseCoordinates('48.85, 2.35')).toEqual({ latitude: 48.85, longitude: 2.35 });
    expect(parseCoordinates('-33.9 151.2')).toEqual({ latitude: -33.9, longitude: 151.2 });
    expect(parseCoordinates('Paris')).toBeNull();
    expect(parseCoordinates('95, 10')).toBeNull();
  });

  it('geocodes a name and reads the current conditions', async () => {
    const f = fakeFetch({
      'geocoding-api.open-meteo.com': { body: { results: [{ name: 'Phoenix', admin1: 'Arizona', country: 'United States', latitude: 33.45, longitude: -112.07 }] } },
      'api.open-meteo.com': {
        body: { current: { time: '2026-07-01T14:00', temperature_2m: 41.3, relative_humidity_2m: 9, wind_speed_10m: 3.4, wind_direction_10m: 250 } },
      },
    });
    const place = await resolvePlace('Phoenix', f);
    expect(place).toEqual({ name: 'Phoenix, Arizona, United States', latitude: 33.45, longitude: -112.07 });
    const w = await fetchCurrentWeather(place, f);
    expect(w).toMatchObject({ temperatureC: 41.3, rhPct: 9, windMs: 3.4, windFromDeg: 250, time: '2026-07-01T14:00' });
    const q = new URL(f.urls[1]!).searchParams;
    expect(q.get('current')).toBe('temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m');
    expect(q.get('wind_speed_unit')).toBe('ms');
    expect(q.get('latitude')).toBe('33.4500');
  });

  it('skips geocoding for coordinates and reports API errors', async () => {
    const f = fakeFetch({ 'api.open-meteo.com': { status: 400, body: { error: true, reason: 'Latitude must be in range' } } });
    const place = await resolvePlace('10, 20', f);
    expect(f.urls).toHaveLength(0);
    await expect(fetchCurrentWeather(place, f)).rejects.toThrow('Latitude must be in range');
    const none = fakeFetch({ 'geocoding-api.open-meteo.com': { body: {} } });
    await expect(resolvePlace('Nowhere', none)).rejects.toThrow('No place found');
    expect(forecastUrl(place)).toContain('latitude=10.0000');
  });

  it('clamps to the solver range and says so', () => {
    expect(ambientFromWeather({ temperatureC: 27.2, rhPct: 41.4 })).toEqual({ tAmb: 27, rhAmb: 41, notes: [] });
    const cold = ambientFromWeather({ temperatureC: -3, rhPct: 99 });
    expect(cold.tAmb).toBe(5);
    expect(cold.rhAmb).toBe(95);
    expect(cold.notes).toHaveLength(2);
  });

  it('names the wind direction', () => {
    expect(describeWind(3.21, 250)).toBe('from the WSW at 3.2 m/s');
    expect(describeWind(0.1, 0)).toBe('calm');
    expect(describeWind(5, -10)).toBe('from the N at 5.0 m/s');
  });

  it('offers the wind as the ambient wind, clamped to the solver range; calm is not offered', () => {
    expect(windFromWeather({ windMs: 3.21, windFromDeg: 250.4 })).toEqual({ windSpeed: 3.2, windFromDeg: 250, notes: [] });
    expect(windFromWeather({ windMs: 0.1, windFromDeg: 90 })).toBeNull();
    const gale = windFromWeather({ windMs: 17, windFromDeg: -10 })!;
    expect([gale.windSpeed, gale.windFromDeg]).toEqual([10, 350]);
    expect(gale.notes).toHaveLength(1);
  });
});
