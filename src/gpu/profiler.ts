/**
 * GPU time per named span from `timestamp-query`, sampled every `every` frames.
 *
 * A span is a pair of timestamps that a caller attaches to the first and last
 * pass it records (`timestampWrites` on a compute or render pass descriptor);
 * it may cover several passes, e.g. every substep of a frame. Only spans asked
 * for in a sampled frame are reported, so a paused solver reads as absent, not
 * as zero. Without `timestamp-query` there is no profiler (`GpuApp.profiler`
 * is null) and the HUD says so.
 */

/** Where a span's timestamps go: write `begin` on the first pass, `end` on the last. */
export interface PassTiming {
  querySet: GPUQuerySet;
  begin: number;
  end: number;
}

/** Timestamp writes for one pass of a span: `first` / `last` pick the writes it carries. */
export function passTimestamps(
  timing: PassTiming | undefined,
  first: boolean,
  last: boolean,
): GPUComputePassTimestampWrites | undefined {
  if (!timing || (!first && !last)) return undefined;
  return {
    querySet: timing.querySet,
    ...(first && { beginningOfPassWriteIndex: timing.begin }),
    ...(last && { endOfPassWriteIndex: timing.end }),
  };
}

export type SpanTimes = Readonly<Record<string, number>>;

export class GpuProfiler {
  /** Latest resolved times in ms, by span; null until the first readback. */
  latest: SpanTimes | null = null;

  private readonly querySet: GPUQuerySet;
  private readonly resolveBuf: GPUBuffer;
  private readonly readBuf: GPUBuffer;
  private frame = 0;
  private sampling = false;
  private pending = false;
  private used = new Set<string>();
  private pendingSpans: string[] = [];
  private mapping: Promise<void> | null = null;

  constructor(
    device: GPUDevice,
    private readonly spans: readonly string[],
    private readonly every = 30,
  ) {
    const count = spans.length * 2;
    this.querySet = device.createQuerySet({ label: 'profiler', type: 'timestamp', count });
    this.resolveBuf = device.createBuffer({
      label: 'profiler resolve', size: count * 8,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    this.readBuf = device.createBuffer({
      label: 'profiler read', size: count * 8,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  /** Start a frame; true when this frame is sampled. */
  beginFrame(): boolean {
    this.used.clear();
    this.sampling = !this.pending && ++this.frame % this.every === 0;
    return this.sampling;
  }

  /** Timestamp slots for `name` in a sampled frame, else undefined. */
  span(name: string): PassTiming | undefined {
    if (!this.sampling) return undefined;
    const i = this.spans.indexOf(name);
    if (i < 0) throw new Error(`profiler: unknown span "${name}"`);
    this.used.add(name);
    return { querySet: this.querySet, begin: 2 * i, end: 2 * i + 1 };
  }

  /** Record the resolve + copy at the end of a sampled frame's encoder. */
  endFrame(enc: GPUCommandEncoder): void {
    if (!this.sampling || this.used.size === 0) return;
    const count = this.spans.length * 2;
    enc.resolveQuerySet(this.querySet, 0, count, this.resolveBuf, 0);
    enc.copyBufferToBuffer(this.resolveBuf, 0, this.readBuf, 0, count * 8);
    this.pendingSpans = [...this.used];
    this.pending = true;
    this.sampling = false;
  }

  /** After submit: map the copy when it is ready and update `latest`. */
  poll(): void {
    if (!this.pending || this.readBuf.mapState !== 'unmapped') return;
    const spans = this.pendingSpans;
    this.mapping = this.readBuf.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigInt64Array(this.readBuf.getMappedRange().slice(0));
      this.readBuf.unmap();
      const out: Record<string, number> = {};
      for (const name of spans) {
        const i = this.spans.indexOf(name);
        out[name] = Math.max(0, Number(t[2 * i + 1]! - t[2 * i]!) / 1e6);
      }
      this.latest = out;
      this.pending = false;
    }).catch(() => {
      // Device lost or buffer destroyed mid-map: drop this sample.
      this.pending = false;
    });
  }

  /** Resolves once the sample in flight (if any) has updated `latest` or been dropped. */
  async settle(): Promise<void> {
    await this.mapping;
  }

  destroy(): void {
    this.querySet.destroy();
    this.resolveBuf.destroy();
    this.readBuf.destroy();
  }
}

/** HUD text for the latest span times, e.g. `solver 1.20 ms · scene 0.80 ms`. */
export function formatSpanTimes(profiler: GpuProfiler | null): string {
  if (!profiler) return 'unavailable (no timestamp-query)';
  const t = profiler.latest;
  if (!t) return 'timing…';
  const parts = Object.entries(t).map(([k, v]) => `${k} ${v.toFixed(2)} ms`);
  return parts.length ? parts.join(' · ') : '—';
}
