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
 * defaults: preferred format, opaque alpha, sRGB, and `standard` tone mapping
 * (values clamp to [0, 1]; no HDR extended range). Call again after a resize.
 */
export function configureWebGPUCanvas(
  context: GPUCanvasContext,
  device: GPUDevice,
  format: GPUTextureFormat,
): void {
  context.configure({
    device,
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
    alphaMode: 'opaque',
    colorSpace: 'srgb',
    toneMapping: { mode: 'standard' },
  });
}
