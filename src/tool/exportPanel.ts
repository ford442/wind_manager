import { fieldsToVtk, type FieldDump } from '../analysis/vtk';
import type { LegendModel } from '../scale/legend';
import { $button, asyncListener, setText, setTextClass } from '../ui/dom';
import { CanvasRecorder, composite, downloadBlob, exportName, type CompositePanel } from './capture';

/**
 * The export row both apps share (`#export-csv`, `-png`, `-webm`, `-vtk` and
 * `#export-status`): what differs between them is passed in.
 */
export interface ExportPanelOptions {
  /** The panels of a still or a video frame, top to bottom. */
  panels: () => CompositePanel[];
  /** The colour scales drawn under them. */
  legends: () => LegendModel[];
  /** The line burned into stills and video frames. */
  footer: () => string;
  /** Sim time of the run on screen: names the files. */
  time: () => number;
  /** File-name stem of stills and video. */
  name: () => string;
  /** Save the series as CSV and say what was saved. */
  csv: () => string;
  /** The fields to save as VTK, with the file's title and name stem. */
  vtk: () => Promise<{ dump: FieldDump; title: string; name: string }>;
  /** False where the PNG button does nothing (no frame loop to capture from). */
  stills?: boolean;
  /** Status line once a PNG was asked for. */
  stillStatus?: () => string;
  /** Extra words on the "Recording…" status. */
  recordingNote?: string;
}

export interface ExportPanel {
  /** A video is being recorded. */
  readonly recording: boolean;
  /** Call right after a frame's submit, while the canvases still hold it. */
  capture: () => void;
}

export function setupExportPanel(opts: ExportPanelOptions): ExportPanel {
  const compositeCanvas = document.createElement('canvas');
  const video = new CanvasRecorder();
  let pendingPng = false;

  const status = (msg: string, bad = false): void => {
    setText('export-status', msg);
    setTextClass('export-status', 'bad', bad);
  };
  const fail = (e: unknown): void => status(e instanceof Error ? e.message : String(e), true);

  $button('export-csv').addEventListener('click', () => status(opts.csv()));
  $button('export-png').addEventListener('click', () => {
    if (opts.stills === false) return;
    pendingPng = true;
    status(opts.stillStatus?.() ?? 'Capturing the next frame…');
  });
  const toggleRecording = async (): Promise<void> => {
    const btn = $button('export-webm');
    if (video.recording) {
      const stopped = video.stop();
      btn.textContent = '● Record WebM';
      btn.classList.remove('active');
      const blob = await stopped;
      downloadBlob(blob, exportName(opts.name(), opts.time(), 'webm'));
      status(`WebM saved (${(blob.size / 1e6).toFixed(1)} MB).`);
      return;
    }
    composite(compositeCanvas, opts.panels(), undefined, opts.legends());
    video.start(compositeCanvas);
    btn.textContent = '■ Stop recording';
    btn.classList.add('active');
    status(opts.recordingNote ? `Recording… (${opts.recordingNote})` : 'Recording…');
  };
  const saveVtk = async (): Promise<void> => {
    const { dump, title, name } = await opts.vtk();
    const bytes = fieldsToVtk(dump, title);
    downloadBlob(new Blob([bytes as BlobPart], { type: 'application/octet-stream' }), exportName(name, dump.time, 'vtk'));
    const cells = dump.n.slice(0, dump.dim).join('×');
    status(`VTK saved: ${cells} cells, ${(bytes.length / 1e6).toFixed(1)} MB (ParaView: File → Open).`);
  };
  $button('export-webm').addEventListener('click', asyncListener(toggleRecording, fail));
  $button('export-vtk').addEventListener('click', asyncListener(saveVtk, fail));

  return {
    get recording() {
      return video.recording;
    },
    capture() {
      if (!pendingPng && !video.recording) return;
      const t = opts.time();
      composite(compositeCanvas, opts.panels(), opts.footer(), opts.legends());
      if (!pendingPng) return;
      pendingPng = false;
      const name = opts.name();
      compositeCanvas.toBlob((blob) => {
        if (blob) downloadBlob(blob, exportName(name, t, 'png'));
        status(blob ? 'PNG saved.' : 'PNG capture failed.', !blob);
      }, 'image/png');
    },
  };
}
