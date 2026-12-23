import {
  ambientFromWeather,
  describeWind,
  fetchCurrentWeather,
  resolvePlace,
  windFromWeather,
  type CurrentWeather,
  type WindSeed,
} from '../analysis/weather';
import { $, $button, $input } from '../ui/dom';

/**
 * "Import weather": a place name or "lat, lon" → Open-Meteo current
 * conditions → ambient temperature and humidity. The imported wind is opt-in:
 * a second button applies it as the ambient wind. The request goes from the
 * browser to Open-Meteo only when the button is pressed.
 */
export function setupWeatherImport(
  ids: { input: string; button: string; status: string; windButton: string },
  apply: (tAmb: number, rhAmb: number, w: CurrentWeather) => void,
  applyWind: (windSpeed: number, windFromDeg: number) => void,
): { last: () => CurrentWeather | null } {
  const input = $input(ids.input);
  const button = $button(ids.button);
  const status = $(ids.status);
  const windButton = $button(ids.windButton);
  let offered: WindSeed | null = null;
  let last: CurrentWeather | null = null;
  let inFlight: AbortController | null = null;

  const run = async () => {
    inFlight?.abort();
    const ctl = new AbortController();
    inFlight = ctl;
    button.disabled = true;
    status.textContent = 'Fetching current weather…';
    status.classList.remove('bad');
    offered = null;
    windButton.hidden = true;
    try {
      const place = await resolvePlace(input.value, fetch, ctl.signal);
      const w = await fetchCurrentWeather(place, fetch, ctl.signal);
      const amb = ambientFromWeather(w);
      last = w;
      apply(amb.tAmb, amb.rhAmb, w);
      offered = windFromWeather(w);
      windButton.hidden = !offered;
      status.textContent =
        `${w.place.name} (${w.time.replace('T', ' ')} local): ${w.temperatureC.toFixed(1)} °C, ` +
        `${w.rhPct.toFixed(0)} % RH, wind ${describeWind(w.windMs, w.windFromDeg)}` +
        `${offered ? ' (not applied yet)' : ''}. ${amb.notes.join(' ')} Weather data by Open-Meteo.com.`;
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
  windButton.addEventListener('click', () => {
    if (!offered) return;
    applyWind(offered.windSpeed, offered.windFromDeg);
    status.textContent =
      `Ambient wind set ${describeWind(offered.windSpeed, offered.windFromDeg)} (the 10 m report, ` +
      `uniform with height). ${offered.notes.join(' ')} Weather data by Open-Meteo.com.`;
  });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') void run();
  });
  return { last: () => last };
}
