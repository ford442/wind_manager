import { isFormControl } from '../ui/dom';
import { combineInputs, gamepadInput, keyboardInput, type CameraInput, type V3, type YardCamera } from './camera';
import { PointerGestures } from './gestures';
import type { VolumeParams } from './params';
import { viewports } from './scene';

/**
 * The yard's camera input. Orbit: drag orbits, right/shift-drag pans, wheel
 * zooms. First person: click to lock the pointer (mouse looks, Esc releases),
 * WASD / arrows walk, Shift runs, Q/E turn, R/F look up/down. A
 * standard-mapping gamepad does the same in either mode (sticks move and look,
 * triggers zoom). Double-click or double-tap moves the selected source.
 */

/** The canvas holds the pointer (first person). */
export const pointerLocked = (canvas: HTMLCanvasElement): boolean => document.pointerLockElement === canvas;

/**
 * The world ray under a client position in the yard view; null outside it
 * (`clamp`: from the nearest point of the view, for drags that leave it).
 */
export function yardRay(
  canvas: HTMLCanvasElement, camera: YardCamera, params: VolumeParams, clientX: number, clientY: number, clamp = false,
): { o: V3; d: V3 } | null {
  const vp = viewports(params, canvas.width, canvas.height).yard;
  if (!vp) return null;
  const rect = canvas.getBoundingClientRect();
  let u = (((clientX - rect.left) / rect.width) * canvas.width - vp[0]) / vp[2];
  let v = (((clientY - rect.top) / rect.height) * canvas.height - vp[1]) / vp[3];
  if (clamp) [u, v] = [Math.max(0, Math.min(1, u)), Math.max(0, Math.min(1, v))];
  else if (!(u >= 0 && v >= 0 && u <= 1 && v <= 1)) return null;
  return camera.ray(u * 2 - 1, 1 - v * 2, vp[2] / vp[3]);
}

export function bindCameraInput(
  canvas: HTMLCanvasElement,
  camera: YardCamera,
  params: VolumeParams,
  /** Put the selected source on the ground at (x, z). */
  moveSource: (x: number, z: number) => void,
  /** The pointer there is someone else's (the side view's readout, the scene editor): no orbit, pan or pointer lock. */
  claimed: (e: MouseEvent) => boolean = () => false,
  /** The scene is being edited: clicks do not take the pointer, and double ones do not move the source. */
  editing: () => boolean = () => false,
): { poll: () => CameraInput } {
  const locked = () => pointerLocked(canvas);
  const keys = new Set<string>();
  window.addEventListener('keydown', (e) => {
    if (isFormControl(e.target)) return;
    keys.add(e.key.toLowerCase());
    if (camera.mode === 'walk' && document.pointerLockElement === canvas && e.key.startsWith('Arrow')) e.preventDefault();
  });
  window.addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase()));
  window.addEventListener('blur', () => keys.clear());

  function pollInput(): CameraInput {
    let input = keyboardInput(keys);
    for (const pad of navigator.getGamepads?.() ?? []) {
      if (pad?.connected && pad.mapping === 'standard') input = combineInputs(input, gamepadInput(pad.axes, pad.buttons));
    }
    return input;
  }

  canvas.addEventListener('click', (e) => {
    if (camera.mode === 'walk' && !locked() && !claimed(e) && !editing()) {
      // Not every browser returns a promise; either may reject outside a user gesture.
      try {
        void Promise.resolve(canvas.requestPointerLock()).catch(() => undefined);
      } catch { /* pointer lock unavailable: drag to look instead */ }
    }
  });
  document.addEventListener('pointerlockchange', () => {
    canvas.style.cursor = locked() ? 'none' : '';
  });
  canvas.addEventListener('mousemove', (e) => {
    if (locked()) camera.look(e.movementX, e.movementY);
  });

  // Touch: one finger orbits (first person: looks), two fingers pinch to
  // zoom (walk forward / back) and drag together to pan, a double tap moves
  // the selected source like a double-click.
  const gestures = new PointerGestures();
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    if (locked() || claimed(e)) return;
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch { /* the pointer is already gone (or synthetic): track it without capture */ }
    gestures.down(e.pointerId, e.clientX, e.clientY, e.timeStamp, e.button === 2 || e.shiftKey);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (locked()) return;
    const step = gestures.move(e.pointerId, e.clientX, e.clientY);
    if (!step) return;
    if (step.kind === 'rotate') camera.rotate(step.dx, step.dy);
    else if (step.kind === 'pan') camera.pan(step.dx, step.dy);
    else {
      if (camera.mode === 'walk') camera.move(step.dy * 0.02, -step.dx * 0.02);
      else camera.pan(step.dx, step.dy);
      if (step.zoom) camera.zoom(step.zoom);
    }
  });
  const lift = (e: PointerEvent) => {
    const tap = gestures.up(e.pointerId, e.timeStamp, e.type === 'pointercancel');
    if (tap === 'double-tap' && e.pointerType !== 'mouse') moveSourceTo(e.clientX, e.clientY);
  };
  canvas.addEventListener('pointerup', lift);
  canvas.addEventListener('pointercancel', lift);
  window.addEventListener('blur', () => gestures.reset());
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    camera.zoom(e.deltaY);
  }, { passive: false });
  canvas.addEventListener('dblclick', (e) => moveSourceTo(e.clientX, e.clientY));

  /** Put the selected source where the ray through (clientX, clientY) meets the ground. */
  function moveSourceTo(clientX: number, clientY: number): void {
    if (editing()) return;
    const ray = yardRay(canvas, camera, params, clientX, clientY);
    const hit = ray && camera.groundHit(ray);
    if (hit) moveSource(hit[0], hit[2]);
  }

  return { poll: pollInput };
}
