/** GPU→CPU readback helpers (HUD diagnostics, probes, harness dumps). */

/**
 * Allocate a buffer suitable for `copyBufferToBuffer` followed by `mapAsync(READ)`.
 * (The usage flags are read here, not at module load: a page must be able to
 * import this without WebGPU to say that WebGPU is missing.)
 */
export function createReadbackBuffer(device: GPUDevice, byteLength: number): GPUBuffer {
  return device.createBuffer({ size: byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
}

/**
 * Map a buffer for read, run `read`, then always unmap.
 * Prefer this over manual map/unmap when the mapped range is consumed synchronously.
 */
export async function readMappedBuffer<T>(
  buffer: GPUBuffer,
  read: (mapped: ArrayBuffer) => T,
): Promise<T> {
  await buffer.mapAsync(GPUMapMode.READ);
  try {
    return read(buffer.getMappedRange());
  } finally {
    buffer.unmap();
  }
}

/** Copy `bytes` of `src` into a fresh staging buffer, map it and return a copy. */
export async function readBufferOnce(device: GPUDevice, src: GPUBuffer, bytes: number): Promise<ArrayBuffer> {
  const staging = createReadbackBuffer(device, bytes);
  const enc = device.createCommandEncoder({ label: 'readback' });
  enc.copyBufferToBuffer(src, 0, staging, 0, bytes);
  device.queue.submit([enc.finish()]);
  try {
    return await readMappedBuffer(staging, (m) => m.slice(0));
  } finally {
    staging.destroy();
  }
}

/** Read an `rgba8unorm` texture back and encode it as a PNG data URL. */
export async function textureToPngDataUrl(device: GPUDevice, texture: GPUTexture): Promise<string> {
  const w = texture.width;
  const h = texture.height;
  const bpr = Math.ceil((w * 4) / 256) * 256;
  const buf = createReadbackBuffer(device, bpr * h);
  const enc = device.createCommandEncoder({ label: 'snapshot' });
  enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow: bpr }, [w, h]);
  device.queue.submit([enc.finish()]);
  const img = new ImageData(w, h);
  try {
    await readMappedBuffer(buf, (m) => {
      const src = new Uint8Array(m);
      for (let y = 0; y < h; y++) img.data.set(src.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
    });
  } finally {
    buf.destroy();
  }
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  canvas.getContext('2d')!.putImageData(img, 0, 0);
  return canvas.toDataURL('image/png');
}
