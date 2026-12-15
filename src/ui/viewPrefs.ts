/**
 * Display preferences shared by both pages: the overlay palette and reduced
 * motion. They are not simulation parameters, so presets, saved state and
 * share links leave them alone.
 *
 * - palette: 'classic' or 'cvd' (colour-vision-deficiency safe: viridis,
 *   cividis, a luminance-ordered blue ↔ yellow; src/shaders/palette.wgsl).
 *   `?palette=cvd|classic`, else the stored choice, else classic.
 * - reduceMotion: start paused and freeze decorative animation (the wet-ground
 *   glints). `?motion=reduce|full`, else the stored choice, else the system's
 *   `prefers-reduced-motion`.
 *
 * Harness pages (`useStorage` false) read the URL only, and ignore the system
 * setting, so their renders stay deterministic.
 */

export type Palette = 'classic' | 'cvd';

export interface ViewPrefs {
  palette: Palette;
  reduceMotion: boolean;
}

/** The live preferences the renderers read each frame. */
export const viewPrefs: ViewPrefs = { palette: 'classic', reduceMotion: false };

const KEY = { palette: 'wind_manager.palette', motion: 'wind_manager.motion' } as const;

function storage(): Storage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    return null;
  }
}

function stored(key: string): string | null {
  try {
    return storage()?.getItem(key) ?? null;
  } catch {
    return null;
  }
}

const isPalette = (v: string | null): v is Palette => v === 'classic' || v === 'cvd';
const motionFlag = (v: string | null): boolean | null => (v === 'reduce' ? true : v === 'full' ? false : null);

/** Preferences for this page load (does not touch {@link viewPrefs}). */
export function readViewPrefs(search: string, systemReducedMotion: boolean, useStorage = true): ViewPrefs {
  const q = new URLSearchParams(search);
  const urlPalette = q.get('palette');
  const palette = isPalette(urlPalette) ? urlPalette : useStorage && isPalette(stored(KEY.palette)) ? stored(KEY.palette) as Palette : 'classic';
  const reduceMotion = motionFlag(q.get('motion')) ??
    (useStorage ? motionFlag(stored(KEY.motion)) ?? systemReducedMotion : false);
  return { palette, reduceMotion };
}

/** Load this page's preferences into {@link viewPrefs}. */
export function initViewPrefs(harness: boolean): ViewPrefs {
  const system = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  Object.assign(viewPrefs, readViewPrefs(typeof location === 'undefined' ? '' : location.search, system, !harness));
  return viewPrefs;
}

export function setPalette(palette: Palette): void {
  viewPrefs.palette = palette;
  try { storage()?.setItem(KEY.palette, palette); } catch { /* unavailable */ }
}

export function setReduceMotion(reduce: boolean): void {
  viewPrefs.reduceMotion = reduce;
  try { storage()?.setItem(KEY.motion, reduce ? 'reduce' : 'full'); } catch { /* unavailable */ }
}

/**
 * Give every range input that has no accessible name the text of its row
 * (`.slider .row span:first-child`, or the enclosing label), and keep its
 * `aria-valuetext` equal to the readout beside it, so screen readers say
 * "Tracer lifetime, 10 s" instead of "slider, 10". Watches `root` for sliders
 * added later (advanced and extended-physics panels are built from schemas).
 */
export function labelSliders(root: ParentNode & Node = document.body): () => void {
  const readouts = new WeakSet<Element>();
  const label = (input: HTMLInputElement) => {
    if (input.type !== 'range') return;
    const row = input.closest('.slider')?.querySelector('.row');
    const name = row?.querySelector('span')?.textContent?.trim();
    if (!input.getAttribute('aria-label') && !input.getAttribute('aria-labelledby') && !input.labels?.length && name) {
      input.setAttribute('aria-label', name);
    }
    const readout = row?.querySelector('span:last-child') ??
      (input.id ? document.getElementById(`${input.id}-val`) ?? document.getElementById(`${input.id}-v`) : null);
    if (!readout || readouts.has(readout)) return;
    readouts.add(readout);
    const sync = () => {
      const text = readout.textContent?.trim();
      if (text) input.setAttribute('aria-valuetext', text);
    };
    sync();
    new MutationObserver(sync).observe(readout, { childList: true, characterData: true, subtree: true });
  };
  const scan = (node: ParentNode) => node.querySelectorAll<HTMLInputElement>('input[type=range]').forEach(label);
  scan(root);
  const watcher = new MutationObserver((records) => {
    for (const r of records) {
      r.addedNodes.forEach((n) => {
        if (n instanceof HTMLInputElement) label(n);
        else if (n instanceof Element) scan(n);
      });
    }
  });
  watcher.observe(root, { childList: true, subtree: true });
  return () => watcher.disconnect();
}

/**
 * Bind a palette `<select>` and a reduce-motion checkbox to {@link viewPrefs}.
 * `onReduceMotion(true)` runs when the box is ticked (the page pauses).
 */
export function bindViewPrefControls(
  palette: HTMLSelectElement | null,
  motion: HTMLInputElement | null,
  onReduceMotion: (reduce: boolean) => void,
): void {
  if (palette) {
    palette.value = viewPrefs.palette;
    palette.addEventListener('change', () => setPalette(palette.value === 'cvd' ? 'cvd' : 'classic'));
  }
  if (motion) {
    motion.checked = viewPrefs.reduceMotion;
    motion.addEventListener('change', () => {
      setReduceMotion(motion.checked);
      onReduceMotion(motion.checked);
    });
  }
}
