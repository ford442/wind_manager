import type { ApplyStateResult } from '../sim/state';
import {
  applySavedState,
  exportStateJson,
  importStateJson,
  pushStateToUrl,
  shareableUrl,
} from '../sim/state';
import type { Params } from '../sim/params';
import type { ScaleSettings } from '../scale/fields';
import { syncAdvancedUI } from './advanced';
import { syncControlsUI } from './controls';
import { syncEmitterPanelUI } from './emitterPanel';
import { $, $button, $input, $textarea, asyncListener, bySelector, createEl } from './dom';

/** What the share controls of an app do with its configuration. */
export interface ShareCodec {
  /** File name of an exported JSON file. */
  fileName: string;
  /** The current configuration as indented JSON. */
  json: () => string;
  /** What an exported file holds, when that is more than {@link json} (imported models). */
  file?: () => { text: string; note: string };
  /** Largest file (bytes) to read at all. */
  maxFile: number;
  /** A link that restores it. */
  link: () => string;
  /** After a link was made (the address bar). */
  linked: (url: string) => void;
  /** Apply JSON text from the text area or a file. */
  load: (text: string) => { error: string } | { message: string };
}

/** Longest file text the text area shows as it is. */
const MAX_SHOWN = 512 * 1024;

export function showShareStatus(msg: string, isError = false): void {
  const el = $('share-status');
  el.textContent = msg;
  el.style.color = isError ? 'var(--bad)' : 'var(--muted)';
}

function formatApplyResult(result: ApplyStateResult): string {
  const parts: string[] = ['Configuration applied.'];
  for (const a of result.adjusted) parts.push(`↳ ${a}`);
  for (const w of result.warnings) parts.push(`⚠ ${w}`);
  return parts.join(' ');
}

export async function copyText(text: string, btn: HTMLButtonElement, okLabel: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    const prev = btn.textContent;
    btn.textContent = okLabel;
    setTimeout(() => {
      btn.textContent = prev;
    }, 1200);
    return true;
  } catch {
    try {
      const ta = createEl('textarea', { value: text });
      ta.style.position = 'fixed';
      ta.style.left = '-9999px';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      document.body.removeChild(ta);
      if (ok) {
        const prev = btn.textContent;
        btn.textContent = okLabel;
        setTimeout(() => {
          btn.textContent = prev;
        }, 1200);
      }
      return ok;
    } catch {
      return false;
    }
  }
}

function downloadJson(json: string, fileName: string): void {
  const blob = new Blob([json], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = createEl('a', { href: url, download: fileName });
  a.click();
  URL.revokeObjectURL(url);
}

/** Wire the share panel's export, copy, link and import controls to `codec`. */
export function bindShareControls(codec: ShareCodec): void {
  const textarea = $textarea('share-json');
  const exportBtn = $button('share-export');
  const copyBtn = $button('share-copy');
  const linkBtn = $button('share-link');
  const importBtn = $button('share-import-btn');
  const fileBtn = $button('share-file-btn');
  const fileInput = $input('share-file');

  function load(text: string): boolean {
    const result = codec.load(text);
    if ('error' in result) showShareStatus(result.error, true);
    else showShareStatus(result.message);
    return !('error' in result);
  }

  exportBtn.addEventListener('click', () => {
    const json = codec.json();
    const file = codec.file?.();
    textarea.value = json;
    downloadJson(file?.text ?? json, codec.fileName);
    showShareStatus(`Exported JSON — also shown in the text area.${file?.note ? ` ${file.note}` : ''}`);
  });

  const copyFailed = (e: unknown): void => {
    console.error('share failed', e);
    showShareStatus(`Could not share: ${e instanceof Error ? e.message : String(e)}`, true);
  };

  copyBtn.addEventListener('click', asyncListener(async () => {
    const json = codec.json();
    textarea.value = json;
    const ok = await copyText(json, copyBtn, 'Copied!');
    showShareStatus(ok ? 'JSON copied to clipboard.' : 'Copy failed — use Export or select the text area.', !ok);
  }, copyFailed));

  linkBtn.addEventListener('click', asyncListener(async () => {
    const url = codec.link();
    const ok = await copyText(url, linkBtn, 'Link copied!');
    showShareStatus(
      ok
        ? 'Shareable link copied — bookmark or send to reproduce this experiment.'
        : 'Copy failed — copy the URL from the address bar after adjusting controls.',
      !ok,
    );
    codec.linked(url);
  }, copyFailed));

  importBtn.addEventListener('click', () => { load(textarea.value.trim()); });

  fileBtn.addEventListener('click', () => fileInput.click());

  fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    if (file.size > codec.maxFile) {
      showShareStatus(`${file.name} is ${(file.size / 2 ** 20).toFixed(1)} MB: too large for a configuration file.`, true);
      fileInput.value = '';
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const text = String(reader.result ?? '');
      const loaded = load(text.trim());
      // A file may hold whole models: the text area shows the configuration alone.
      if (text.length <= MAX_SHOWN) textarea.value = text;
      else textarea.value = loaded ? codec.json() : '';
    };
    reader.onerror = () => {
      showShareStatus('Failed to read file', true);
    };
    reader.readAsText(file);
    fileInput.value = '';
  });
}

/** The slice's share panel: {@link bindShareControls} plus the address bar following the panel. */
export function setupShare(
  params: Params,
  {
    onApply,
    loadedFromHash = false,
    hashNotes = [],
    hashError = null,
    keepHash = false,
    scales,
  }: {
    onApply: (result: ApplyStateResult) => void;
    loadedFromHash?: boolean;
    /** What the loaded link lost on the way in. */
    hashNotes?: readonly string[];
    hashError?: string | null;
    /** Leave the loaded hash in the address bar until the first edit (a replay link stays reloadable). */
    keepHash?: boolean;
    /** The colour ranges, saved with the state; `load` takes a loaded state's. */
    scales: { readonly settings: ScaleSettings; load: (s: ScaleSettings | undefined) => void };
  },
): { notifyChange: () => void } {
  const panel = bySelector('.panel', HTMLElement);

  function syncAll(): void {
    syncControlsUI(params);
    syncAdvancedUI(params);
    syncEmitterPanelUI(params);
  }

  let hashTimer = 0;
  function notifyChange(): void {
    clearTimeout(hashTimer);
    hashTimer = window.setTimeout(() => pushStateToUrl(params, true, scales.settings), 400);
  }

  bindShareControls({
    fileName: 'wind_manager-config.json',
    maxFile: 4 * 1024 * 1024,
    json: () => exportStateJson(params, true, scales.settings),
    link: () => shareableUrl(params, scales.settings),
    linked: () => pushStateToUrl(params, true, scales.settings),
    load(text) {
      const parsed = importStateJson(text);
      if ('error' in parsed) return parsed;
      const result = applySavedState(params, parsed.state);
      scales.load(parsed.state.scales);
      syncAll();
      onApply(result);
      pushStateToUrl(params, true, scales.settings);
      return { message: [formatApplyResult(result), ...(parsed.notes ?? []).map((n) => `⚠ ${n}`)].join(' ') };
    },
  });

  panel.addEventListener('input', notifyChange);
  panel.addEventListener('change', notifyChange);

  if (!keepHash) pushStateToUrl(params, true, scales.settings);
  if (hashError) showShareStatus(hashError, true);
  else if (loadedFromHash) showShareStatus(['Loaded experiment from URL hash.', ...hashNotes.map((n) => `⚠ ${n}`)].join(' '));

  return { notifyChange };
}
