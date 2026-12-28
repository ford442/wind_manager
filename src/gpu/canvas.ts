/** WebGPU canvas context: lookup and explicit swap-chain configuration. */

/** Returns the WebGPU canvas context or throws if unavailable. */
export function getWebGPUContext(canvas: HTMLCanvasElement): GPUCanvasContext {
  const context = canvas.getContext('webgpu');
  if (!context) {
    throw new Error('WebGPU canvas context unavailable');
  }
  return context;
}

/**
 * Configure the swap chain explicitly so output does not depend on browser
 * defaults: opaque alpha, sRGB. Two modes:
 *
 * - `standard` (the slice): the preferred 8-bit format, `standard` tone
 *   mapping: values clamp to [0, 1].
 * - `extended` (the yard volume's HDR output): `rgba16float` with
 *   `toneMapping: { mode: 'extended' }`, where the browser supports it: values
 *   are extended-range sRGB-encoded, 1.0 is SDR white and what is above it
 *   shows up to the display's headroom. A browser without the option ignores
 *   it and clamps as `standard` does; {@link canvasToneMapping} reports which.
 *
 * A resized canvas keeps its configuration; a new device needs another call.
 */
export function configureWebGPUCanvas(
  context: GPUCanvasContext,
  device: GPUDevice,
  format: GPUTextureFormat,
  toneMapping: GPUCanvasToneMappingMode = 'standard',
): void {
  context.configure({
    device,
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
    alphaMode: 'opaque',
    colorSpace: 'srgb',
    toneMapping: { mode: toneMapping },
  });
}

/** The tone-mapping mode the canvas actually got (`standard` when the browser cannot report it). */
export function canvasToneMapping(context: GPUCanvasContext): GPUCanvasToneMappingMode {
  const get = (context as { getConfiguration?: () => GPUCanvasConfiguration | null }).getConfiguration;
  return get?.call(context)?.toneMapping?.mode ?? 'standard';
}
