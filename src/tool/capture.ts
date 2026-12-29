/**
 * Exports that leave the page: file downloads, PNG stills and WebM video of
 * the canvases. A WebGPU canvas only holds its image until the frame is
 * presented, so stills and video frames are composited in the same task as
 * the frame's submit (GpuApp `afterSubmit`) into a 2D canvas; the recorder
 * streams that 2D canvas (`captureStream` + `MediaRecorder`).
 */

import { LEGEND_HEIGHT, drawLegend, type LegendModel } from '../scale/legend';

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export function downloadText(text: string, filename: string, type = 'text/csv'): void {
  downloadBlob(new Blob([text], { type: `${type};charset=utf-8` }), filename);
}

/** `wind_manager-<what>-<sim time>s` (file-name safe). */
export function exportName(what: string, simTime: number, ext: string): string {
  return `wind_manager-${what.replace(/[^\w-]+/g, '_')}-t${simTime.toFixed(2)}s.${ext}`;
}

export interface CompositePanel {
  source: CanvasImageSource & { width: number; height: number };
  label?: string | undefined;
  color?: string | undefined;
  /** Extra marks drawn over the panel (probe markers), in panel pixels. */
  marks?: { x: number; y: number; label: string }[];
}

/**
 * Draw panels stacked vertically into `out` (resized to fit), with their labels
 * and marks, the colour scales under them and the footer line.
 */
export function composite(
  out: HTMLCanvasElement, panels: CompositePanel[], footer?: string, legends: readonly LegendModel[] = [],
): void {
  const w = Math.max(...panels.map((p) => p.source.width));
  const footerH = footer ? 22 : 0;
  const gap = panels.length > 1 ? 4 : 0;
  const scale = Math.max(1, w / 1200);
  const legendH = Math.round((LEGEND_HEIGHT + 4) * scale);
  const h = panels.reduce((s, p) => s + p.source.height, 0) + gap * (panels.length - 1) + legendH * legends.length + footerH;
  if (out.width !== w || out.height !== h) {
    out.width = w;
    out.height = h;
  }
  const g = out.getContext('2d');
  if (!g) return;
  g.fillStyle = '#060a0f';
  g.fillRect(0, 0, w, h);
  let y = 0;
  for (const p of panels) {
    g.drawImage(p.source, 0, y);
    g.font = `${Math.round(11 * scale)}px ui-sans-serif, system-ui, sans-serif`;
    for (const m of p.marks ?? []) {
      g.strokeStyle = '#0d1520';
      g.lineWidth = 3 * scale;
      g.fillStyle = '#f8fafc';
      g.beginPath();
      g.arc(m.x, y + m.y, 5 * scale, 0, Math.PI * 2);
      g.stroke();
      g.fill();
      g.fillText(m.label, m.x + 8 * scale, y + m.y - 6 * scale);
    }
    if (p.label) {
      g.font = `600 ${Math.round(13 * scale)}px ui-sans-serif, system-ui, sans-serif`;
      const tw = g.measureText(p.label).width;
      g.fillStyle = 'rgba(13, 21, 32, 0.85)';
      g.fillRect(8 * scale, y + 8 * scale, tw + 16 * scale, 22 * scale);
      g.fillStyle = p.color ?? '#dbe4ee';
      g.fillRect(8 * scale, y + 8 * scale, 4 * scale, 22 * scale);
      g.fillStyle = '#dbe4ee';
      g.fillText(p.label, 18 * scale, y + 24 * scale);
    }
    y += p.source.height + gap;
  }
  y -= gap;
  for (const m of legends) {
    drawLegend(g, 10 * scale, y + 4 * scale, Math.min(w - 20 * scale, 640 * scale), scale, m);
    y += legendH;
  }
  if (footer) {
    g.fillStyle = '#7c8ea3';
    g.font = '12px ui-monospace, monospace';
    g.fillText(footer, 8, h - 7);
  }
}

/** The WebM flavour this browser records, or null if it cannot. */
export function webmMimeType(): string | null {
  if (typeof MediaRecorder === 'undefined') return null;
  for (const t of ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm']) {
    if (MediaRecorder.isTypeSupported(t)) return t;
  }
  return null;
}

/** Records a 2D canvas to WebM; frames are whatever is drawn into it while recording. */
export class CanvasRecorder {
  private recorder: MediaRecorder | null = null;
  private chunks: Blob[] = [];

  get recording(): boolean {
    return this.recorder?.state === 'recording';
  }

  start(canvas: HTMLCanvasElement, fps = 60, bitsPerSecond = 8_000_000): void {
    const mimeType = webmMimeType();
    if (!mimeType) throw new Error('This browser cannot record WebM (MediaRecorder).');
    const stream = canvas.captureStream(fps);
    this.chunks = [];
    this.recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: bitsPerSecond });
    this.recorder.ondataavailable = (e) => {
      if (e.data.size > 0) this.chunks.push(e.data);
    };
    this.recorder.start(1000);
  }

  /** Stop and resolve with the video. */
  stop(): Promise<Blob> {
    const rec = this.recorder;
    if (!rec) return Promise.reject(new Error('not recording'));
    this.recorder = null;
    return new Promise((resolve) => {
      rec.onstop = () => {
        for (const t of rec.stream.getTracks()) t.stop();
        resolve(new Blob(this.chunks, { type: rec.mimeType || 'video/webm' }));
        this.chunks = [];
      };
      rec.stop();
    });
  }
}
