import { qSat } from '../physics/params';

/**
 * Legacy VTK writer (`# vtk DataFile Version 3.0`, BINARY, STRUCTURED_POINTS):
 * the simplest volume format ParaView, VisIt and pyvista all open. One point
 * per cell centre, x fastest then y then z (the solver's own cell order), so
 * the buffers go out without reordering. Binary legacy VTK is big-endian.
 */

export interface VtkScalar {
  kind: 'scalar';
  name: string;
  type: 'float' | 'int';
  data: ArrayLike<number>;
}

export interface VtkVector {
  kind: 'vector';
  name: string;
  /** 3 floats per point. */
  data: ArrayLike<number>;
}

export type VtkField = VtkScalar | VtkVector;

export interface VtkGrid {
  title: string;
  dims: readonly [number, number, number];
  origin: readonly [number, number, number];
  spacing: readonly [number, number, number];
}

const enc = new TextEncoder();

export function writeLegacyVtk(grid: VtkGrid, fields: readonly VtkField[]): Uint8Array {
  const [nx, ny, nz] = grid.dims;
  const n = nx * ny * nz;
  const title = grid.title.replace(/[\r\n]+/g, ' ').slice(0, 255);
  const parts: Uint8Array[] = [
    enc.encode(
      `# vtk DataFile Version 3.0\n${title}\nBINARY\nDATASET STRUCTURED_POINTS\n` +
      `DIMENSIONS ${nx} ${ny} ${nz}\nORIGIN ${grid.origin.join(' ')}\nSPACING ${grid.spacing.join(' ')}\n` +
      `POINT_DATA ${n}\n`,
    ),
  ];
  for (const f of fields) {
    if (!/^[A-Za-z0-9_]+$/.test(f.name)) throw new Error(`vtk: field name ${f.name} must be [A-Za-z0-9_]`);
    const comps = f.kind === 'vector' ? 3 : 1;
    if (f.data.length !== n * comps) throw new Error(`vtk: ${f.name} has ${f.data.length} values, expected ${n * comps}`);
    parts.push(enc.encode(f.kind === 'vector'
      ? `VECTORS ${f.name} float\n`
      : `SCALARS ${f.name} ${f.type} 1\nLOOKUP_TABLE default\n`));
    const bytes = new Uint8Array(n * comps * 4);
    const dv = new DataView(bytes.buffer);
    const int = f.kind === 'scalar' && f.type === 'int';
    for (let i = 0; i < n * comps; i++) {
      if (int) dv.setInt32(i * 4, f.data[i]!, false);
      else dv.setFloat32(i * 4, f.data[i]!, false);
    }
    parts.push(bytes, enc.encode('\n'));
  }
  const total = parts.reduce((s, p) => s + p.length, 0);
  const out = new Uint8Array(total);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

/** Parse what {@link writeLegacyVtk} writes (tests and round trips; not a general reader). */
export function parseLegacyVtk(bytes: Uint8Array): { grid: VtkGrid; fields: Record<string, { kind: 'scalar' | 'vector'; type: string; data: number[] }> } {
  const dec = new TextDecoder();
  let o = 0;
  const line = (): string => {
    const end = bytes.indexOf(10, o);
    if (end < 0) throw new Error('vtk: truncated header');
    const s = dec.decode(bytes.subarray(o, end));
    o = end + 1;
    return s;
  };
  if (!line().startsWith('# vtk DataFile')) throw new Error('vtk: not a legacy VTK file');
  const title = line();
  if (line() !== 'BINARY') throw new Error('vtk: not BINARY');
  if (line() !== 'DATASET STRUCTURED_POINTS') throw new Error('vtk: not STRUCTURED_POINTS');
  const nums = (s: string, key: string) => {
    const [k, ...v] = s.split(' ');
    if (k !== key) throw new Error(`vtk: expected ${key}`);
    return v.map(Number);
  };
  const dims = nums(line(), 'DIMENSIONS') as [number, number, number];
  const origin = nums(line(), 'ORIGIN') as [number, number, number];
  const spacing = nums(line(), 'SPACING') as [number, number, number];
  const [n] = nums(line(), 'POINT_DATA');
  const fields: Record<string, { kind: 'scalar' | 'vector'; type: string; data: number[] }> = {};
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  while (o < bytes.length) {
    const head = line().split(' ');
    const vector = head[0] === 'VECTORS';
    if (!vector) line(); // LOOKUP_TABLE default
    const name = head[1]!;
    const type = head[2]!;
    const count = n! * (vector ? 3 : 1);
    const data: number[] = [];
    for (let i = 0; i < count; i++) {
      data.push(type === 'int' ? dv.getInt32(o + i * 4, false) : dv.getFloat32(o + i * 4, false));
    }
    o += count * 4 + 1; // data, then '\n'
    fields[name] = { kind: vector ? 'vector' : 'scalar', type, data };
  }
  return { grid: { title, dims, origin, spacing }, fields };
}

/** The solver fields of one frame, as read back from the GPU. */
export interface FieldDump {
  dim: 2 | 3;
  n: readonly [number, number, number];
  h: readonly [number, number, number];
  /** 2 floats per cell in 2D, 4 in 3D. */
  vel: ArrayLike<number>;
  T: ArrayLike<number>;
  q: ArrayLike<number>;
  /** Pressure (kinematic, m²/s² up to a constant): the finest multigrid level. */
  p: ArrayLike<number>;
  mask: ArrayLike<number>;
  tAmb: number;
  qAmb: number;
  time: number;
}

/**
 * The fields ParaView needs to look at an outflow: velocity (vectors, w = 0
 * in the slice), speed, T, ΔT from ambient, specific humidity, RH, pressure
 * and the solid mask. The slice is written as an nx × ny × 1 slab.
 */
export function fieldsToVtk(d: FieldDump, title: string): Uint8Array {
  const [nx, ny, nz] = d.n;
  const cells = nx * ny * (d.dim === 3 ? nz : 1);
  const stride = d.dim === 2 ? 2 : 4;
  const vel = new Float32Array(cells * 3);
  const speed = new Float32Array(cells);
  const dT = new Float32Array(cells);
  const qg = new Float32Array(cells);
  const rh = new Float32Array(cells);
  for (let c = 0; c < cells; c++) {
    const u = d.vel[c * stride]!, v = d.vel[c * stride + 1]!, w = d.dim === 3 ? d.vel[c * stride + 2]! : 0;
    vel[c * 3] = u;
    vel[c * 3 + 1] = v;
    vel[c * 3 + 2] = w;
    speed[c] = Math.hypot(u, v, w);
    dT[c] = d.T[c]! - d.tAmb;
    qg[c] = d.q[c]! * 1e3;
    rh[c] = (100 * d.q[c]!) / qSat(d.T[c]!);
  }
  const [hx, hy, hz] = d.h;
  const slab = d.dim === 2;
  return writeLegacyVtk(
    {
      title: `${title} t=${d.time.toFixed(3)} s`,
      dims: [nx, ny, slab ? 1 : nz],
      origin: [hx / 2, hy / 2, slab ? 0 : hz / 2],
      spacing: [hx, hy, slab ? 1 : hz],
    },
    [
      { kind: 'vector', name: 'velocity_m_s', data: vel },
      { kind: 'scalar', name: 'speed_m_s', type: 'float', data: speed },
      { kind: 'scalar', name: 'temperature_C', type: 'float', data: Array.from({ length: cells }, (_, i) => d.T[i]!) },
      { kind: 'scalar', name: 'delta_T_K', type: 'float', data: dT },
      { kind: 'scalar', name: 'humidity_g_kg', type: 'float', data: qg },
      { kind: 'scalar', name: 'relative_humidity_pct', type: 'float', data: rh },
      { kind: 'scalar', name: 'pressure', type: 'float', data: Array.from({ length: cells }, (_, i) => d.p[i]!) },
      { kind: 'scalar', name: 'solid', type: 'int', data: Array.from({ length: cells }, (_, i) => (d.mask[i]! !== 0 ? 1 : 0)) },
    ],
  );
}
