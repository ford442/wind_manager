import { PHYSICS_SCHEMA, type NumericPhysicsKey } from '../physics/params';

/**
 * Give a range input the schema's min, max and step for `key`, so the HTML
 * never carries its own copy of a physics range (src/physics/params.ts).
 */
export function physicsRange(el: HTMLInputElement, key: NumericPhysicsKey): HTMLInputElement {
  const s = PHYSICS_SCHEMA[key];
  el.min = String(s.min);
  el.max = String(s.max);
  el.step = String(s.step);
  return el;
}

/** The schema's display format for `key` (e.g. "30.5 °C", "8.3 ms"). */
export function formatPhysics(key: NumericPhysicsKey, v: number): string {
  return PHYSICS_SCHEMA[key].format(v);
}
