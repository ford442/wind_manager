import {
  ambientFromWeather,
  describeWind,
  fetchCurrentWeather,
  resolvePlace,
  type CurrentWeather,
} from '../analysis/weather';

/**
 * "Import weather": a place name or "lat, lon" → Open-Meteo current
 * conditions → ambient temperature and humidity. The request goes from the
 * browser to Open-Meteo only when the button is pressed.
 */
export function setupWeatherImport(
  ids: { input: string; button: string; status: string },
  apply: (tAmb: number, rhAmb: number, w: CurrentWeather) => void,
): { last: () => CurrentWeather | null } {
  const input = document.getElementById(ids.input) as HTMLInputElement;
  const button = document.getElementById(ids.button) as HTMLButtonElement;
  const status = document.getElementById(ids.status)!;
  let last: CurrentWeather | null = null;
  let inFlight: AbortController | null = null;

  const run = async () => {
    inFlight?.abort();
    const ctl = new AbortController();
    inFlight = ctl;
    button.disabled = true;
    status.textContent = 'Fetching current weather…';
    status.classList.remove('bad');
    try {
      const place = await resolvePlace(input.value, fetch, ctl.signal);
      const w = await fetchCurrentWeather(place, fetch, ctl.signal);
      const amb = ambientFromWeather(w);
      last = w;
      apply(amb.tAmb, amb.rhAmb, w);
      status.textContent =
        `${w.place.name} (${w.time.replace('T', ' ')} local): ${w.temperatureC.toFixed(1)} °C, ` +
        `${w.rhPct.toFixed(0)} % RH, wind ${describeWind(w.windMs, w.windFromDeg)} ` +
        `(not applied: the solver has no ambient wind). ${amb.notes.join(' ')} Weather data by Open-Meteo.com.`;
    } catch (e) {
      if (ctl.signal.aborted) return;
      status.textContent = e instanceof Error ? e.message : String(e);
      status.classList.add('bad');
    } finally {
      if (inFlight === ctl) {
        inFlight = null;
        button.disabled = false;
      }
    }
  };
  button.addEventListener('click', () => void run());
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') void run();
  });
  return { last: () => last };
}
