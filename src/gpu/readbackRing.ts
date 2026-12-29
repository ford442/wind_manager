import { createReadbackBuffer } from './readback';

/**
 * A few `MAP_READ` buffers for small results the page wants without waiting
 * for them: copy in a command encoder, `collect` after the submit, and each
 * result arrives a frame or two later, oldest first. When every buffer is in
 * flight, `copy` says so and nothing waits.
 */
export class ReadbackRing<M> {
  private readonly slots: { buffer: GPUBuffer; state: 'free' | 'copied' | 'mapping' | 'ready'; meta: M | null; data: ArrayBuffer | null }[];
  private readonly queue: ReadbackRing<M>['slots'][number][] = [];
  private destroyed = false;

  constructor(device: GPUDevice, private readonly bytes: number, count: number, label: string) {
    this.slots = Array.from({ length: count }, (_, i) => {
      const buffer = createReadbackBuffer(device, bytes);
      buffer.label = `${label} ${i}`;
      return { buffer, state: 'free' as const, meta: null, data: null };
    });
  }

  /** A buffer is free to take a copy. */
  get free(): boolean {
    return this.slots.some((s) => s.state === 'free');
  }

  /** Record a copy of `src` into a free buffer; false (nothing recorded) when none is. */
  copy(enc: GPUCommandEncoder, src: GPUBuffer, meta: M, srcOffset = 0): boolean {
    const slot = this.slots.find((s) => s.state === 'free');
    if (!slot || this.destroyed) return false;
    enc.copyBufferToBuffer(src, srcOffset, slot.buffer, 0, this.bytes);
    slot.state = 'copied';
    slot.meta = meta;
    this.queue.push(slot);
    return true;
  }

  /** After the submit that holds the copies: map them; `onData` gets each, in copy order. */
  collect(onData: (data: ArrayBuffer, meta: M) => void): void {
    for (const slot of this.queue) {
      if (slot.state !== 'copied') continue;
      slot.state = 'mapping';
      const done = (data: ArrayBuffer | null) => {
        slot.data = data;
        slot.state = 'ready';
        this.deliver(onData);
      };
      slot.buffer.mapAsync(GPUMapMode.READ).then(
        () => {
          const data = slot.buffer.getMappedRange().slice(0);
          slot.buffer.unmap();
          done(data);
        },
        // Device lost or destroyed: the result is gone, the buffer is not.
        () => done(null),
      );
    }
  }

  private deliver(onData: (data: ArrayBuffer, meta: M) => void): void {
    while (this.queue[0]?.state === 'ready') {
      const slot = this.queue.shift()!;
      const { data, meta } = slot;
      slot.data = slot.meta = null;
      slot.state = 'free';
      if (!this.destroyed && data) onData(data, meta!);
    }
  }

  destroy(): void {
    this.destroyed = true;
    for (const s of this.slots) s.buffer.destroy();
    this.queue.length = 0;
  }
}
