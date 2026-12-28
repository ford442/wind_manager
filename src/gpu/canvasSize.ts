/**
 * Canvas backing-store size: the element's size in device pixels, with the
 * density capped (a 3.5× phone screen would otherwise draw twice the pixels
 * anyone can see), times the render scale (src/gpu/renderScale.ts), within
 * the device's texture limit.
 */

/** Device pixels drawn per CSS pixel, at most. */
export const MAX_DENSITY = 2.5;
/** WebGPU's guaranteed `maxTextureDimension2D` on core devices. */
const DEFAULT_MAX_TEXTURE = 8192;

export interface BackingSizeInput {
  cssWidth: number;
  cssHeight: number;
  /** `window.devicePixelRatio`. */
  density: number;
  /** The element's exact size in device pixels, where the browser reports it. */
  devicePixels?: { width: number; height: number } | undefined;
  /** Render scale (default 1). */
  scale?: number;
  maxDensity?: number;
  maxTexture?: number;
}

export function backingSize(i: BackingSizeInput): { width: number; height: number } {
  const density = i.density > 0 ? i.density : 1;
  const full = i.devicePixels ?? { width: i.cssWidth * density, height: i.cssHeight * density };
  const wanted = Math.min(1, (i.maxDensity ?? MAX_DENSITY) / density) * (i.scale ?? 1);
  const k = Math.min(wanted, (i.maxTexture ?? DEFAULT_MAX_TEXTURE) / Math.max(full.width, full.height, 1));
  // k = 1 keeps the exact device pixels (no resampling by the compositor).
  return { width: Math.max(1, Math.round(full.width * k)), height: Math.max(1, Math.round(full.height * k)) };
}

/** Keeps one canvas's backing store at its element's size. */
export interface CanvasSizer {
  /**
   * Resize the canvas if anything changed. Resizing clears it, so call this
   * at the start of a frame, before drawing: never after.
   */
  apply: () => void;
  /** The scale or the texture limit changed: recompute at the next {@link apply}. */
  invalidate: () => void;
  dispose: () => void;
}

export function createCanvasSizer(options: {
  container: HTMLElement;
  canvas: HTMLCanvasElement;
  scale: () => number;
  /** The device's `maxTextureDimension2D`, once there is one. */
  maxTexture: () => number | undefined;
  /** The element's own size or density changed (not the scale); runs from {@link CanvasSizer.apply}. */
  onLayout?: () => void;
}): CanvasSizer {
  const { container, canvas, scale, maxTexture, onLayout } = options;
  let dirty = true;
  let layoutChanged = false;
  let box: ResizeObserverSize | undefined;
  let densityQuery: MediaQueryList | null = null;

  const layout = (): void => {
    dirty = true;
    layoutChanged = true;
  };

  const observer = new ResizeObserver((entries) => {
    box = entries[entries.length - 1]?.devicePixelContentBoxSize?.[0];
    layout();
  });
  try {
    observer.observe(container, { box: 'device-pixel-content-box' });
  } catch {
    observer.observe(container); // no device-pixel boxes: CSS size × density
  }

  const onDensity = (): void => {
    box = undefined; // the observer reports the new one
    watchDensity();
    layout();
  };
  function watchDensity(): void {
    densityQuery?.removeEventListener('change', onDensity);
    densityQuery = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
    densityQuery.addEventListener('change', onDensity);
  }
  watchDensity();

  const apply = (): void => {
    if (!dirty) return;
    dirty = false;
    const rect = container.getBoundingClientRect();
    const limit = maxTexture();
    const { width, height } = backingSize({
      cssWidth: rect.width,
      cssHeight: rect.height,
      density: window.devicePixelRatio,
      devicePixels: box && box.inlineSize > 0 && box.blockSize > 0
        ? { width: box.inlineSize, height: box.blockSize } : undefined,
      scale: scale(),
      ...(limit !== undefined && { maxTexture: limit }),
    });
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    if (layoutChanged) {
      layoutChanged = false;
      onLayout?.();
    }
  };
  apply();

  return {
    apply,
    invalidate: () => { dirty = true; },
    dispose() {
      observer.disconnect();
      densityQuery?.removeEventListener('change', onDensity);
    },
  };
}
