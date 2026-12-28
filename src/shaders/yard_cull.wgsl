// yard_cull.wgsl — what the opaque and drop draws need, chosen on the GPU.
// Consumer: src/volume/scene.ts, before the shadow and opaque passes.
//
//   cull_grass / cull_leaves / cull_drops
//                 test every item: 128 bits and a count per workgroup and list
//   cull_scan     counts → where each group's items start in its list, and the
//                 list's drawIndirect arguments (one workgroup per list)
//   cull_compact  write the items' indices to `visible` (yard_foliage.wgsl)
//
// The lists keep the items' order: an atomic append would shuffle them from
// frame to frame, and with them the blend order of the drops and the winner
// where two blades lie at the same depth (a replay draws identical frames).
// Instances start at 0 (`indirect-first-instance` is optional).

const CULL_GROUP : u32 = 128u;
const LIST_GRASS : u32 = 0u;
const LIST_GRASS_FAR : u32 = 1u;
const LIST_LEAVES : u32 = 2u;
const LIST_DROPS : u32 = 3u;
const LIST_VERTS = array<u32, 4>(7u, 3u, 6u, 6u); // per instance, as vol_scene.wgsl draws them

// Items of a list this frame; none when its layer is hidden (scene.ts `cullSizes`).
fn list_items(list: u32) -> u32 {
  if (list <= LIST_GRASS_FAR) { return U.n_blades; }
  if (list == LIST_LEAVES) { return select(0u, U.march.y * U.march.z, has(F_LEAVES)); }
  return select(0u, U.counts.x, has(F_DROPS));
}

fn list_groups(list: u32) -> u32 { return (list_items(list) + CULL_GROUP - 1u) / CULL_GROUP; }

// First group of a list in cull_mask and cull_offset.
fn list_first(list: u32) -> u32 {
  var first = 0u;
  for (var l = 0u; l < list; l++) { first += list_groups(l); }
  return first;
}

// Is any of the sphere (p, r) in front of the eye and inside the view's sides?
fn in_view(p: vec3f, r: f32) -> bool {
  let m = U.view_proj;
  let c = m * vec4f(p, 1.0);
  let scale = vec2f(length(vec3f(m[0].x, m[1].x, m[2].x)), length(vec3f(m[0].y, m[1].y, m[2].y)));
  return c.w > -r && all(abs(c.xy) <= vec2f(c.w) + r * sqrt(1.0 + scale * scale));
}

// --- Tests ------------------------------------------------------------------------

var<workgroup> bits : array<atomic<u32>, 8>; // two lists of 128

fn mark(li: u32, slot: u32) {
  atomicOr(&bits[slot * 4u + li / 32u], 1u << (li % 32u));
}

fn store_group(slot: u32, group: u32) {
  let b = slot * 4u;
  let m = vec4u(atomicLoad(&bits[b]), atomicLoad(&bits[b + 1u]), atomicLoad(&bits[b + 2u]), atomicLoad(&bits[b + 3u]));
  let n = countOneBits(m);
  cull_mask[group] = m;
  cull_offset[group] = n.x + n.y + n.z + n.w;
}

// A blade reaches at most 0.64 m from its foot (0.4 m tall; at BLADE_LEAN its
// tip is 0.56 m aside and 0.32 m up), and is a few centimetres wide.
const BLADE_REACH : f32 = 0.7;

@compute @workgroup_size(128)
fn cull_grass(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let ii = wg.x * CULL_GROUP + li;
  if (ii < U.n_blades) {
    let b = blade_site(ii);
    if (length(b.xz - U.grass.xy) <= U.grass.w && cell_hash(b.cell, 3u) <= b.density && outside_yard(b.xz) <= 6.0) {
      let foot = vec3f(b.xz.x, ground_at(b.xz), b.xz.y);
      if (in_view(foot, BLADE_REACH) && obstacle_at(foot + vec3f(0.0, 0.5 * U.h.y, 0.0)) <= 0.3) {
        // A blade leans by t² up its height: one triangle cuts that corner by a quarter of the lean.
        let lean = min(length(blade_bend(b)) + BLADE_STIR, BLADE_LEAN) * blade_height(b);
        let w = max((U.view_proj * vec4f(foot, 1.0)).w, 0.05);
        mark(li, select(0u, 1u, 0.25 * lean * U.lod.x < U.lod.y * w));
      }
    }
  }
  workgroupBarrier();
  if (li < 2u) { store_group(li, list_first(li) + wg.x); }
}

// A leaf's corner is at most this far from its centre, over the crown's
// radius, and its centre this far from its place per m/s of wind (vol_scene.wgsl `leaf_pose`).
const LEAF_CORNER : f32 = 0.24;
const LEAF_CARRY : f32 = 0.07;

@compute @workgroup_size(128)
fn cull_leaves(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let ii = wg.x * CULL_GROUP + li;
  if (ii < U.march.y * U.march.z) {
    let at = leaf_site(ii).centre;
    let reach = LEAF_CORNER * trees[ii / max(U.march.z, 1u)].a.w + LEAF_CARRY * length(wind_at(at).xz);
    if (in_view(at, reach)) { mark(li, 0u); }
  }
  workgroupBarrier();
  if (li == 0u) { store_group(0u, list_first(LIST_LEAVES) + wg.x); }
}

// Half the width (px) of the largest drop vol_scene.wgsl `vs_drops` draws.
const DROP_PX : f32 = 2.2;

@compute @workgroup_size(128)
fn cull_drops(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let ii = wg.x * CULL_GROUP + li;
  if (ii < U.counts.x) {
    let d = drops[ii];
    if (d.mult > 0.0) {
      let c = U.view_proj * vec4f(d.pos, 1.0);
      let edge = c.w * (1.0 + 2.0 * DROP_PX / U.screen.xy);
      if (c.w > 0.0 && all(abs(c.xy) <= edge) && c.z >= 0.0) { mark(li, 0u); }
    }
  }
  workgroupBarrier();
  if (li == 0u) { store_group(0u, list_first(LIST_DROPS) + wg.x); }
}

// --- Prefix sum -------------------------------------------------------------------

var<workgroup> chunk : array<u32, 128>;

// Each invocation sums a run of the list's groups, then starts from the runs before its own.
@compute @workgroup_size(128)
fn cull_scan(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let list = wg.x;
  let n = list_groups(list);
  let first = list_first(list);
  let run = (n + 127u) / 128u;
  let a = min(li * run, n);
  let b = min(a + run, n);
  var sum = 0u;
  for (var g = a; g < b; g++) { sum += cull_offset[first + g]; }
  chunk[li] = sum;
  workgroupBarrier();
  var at = 0u;
  for (var k = 0u; k < li; k++) { at += chunk[k]; }
  for (var g = a; g < b; g++) {
    let count = cull_offset[first + g];
    cull_offset[first + g] = at;
    at += count;
  }
  // The last run ends at the total.
  if (li == 127u) {
    var verts = LIST_VERTS;
    draw_args[list] = vec4u(verts[list], at, 0u, 0u);
  }
}

// --- Compaction -------------------------------------------------------------------

@compute @workgroup_size(128)
fn cull_compact(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let mask = cull_mask[wg.x];
  let word = li / 32u;
  let bit = 1u << (li % 32u);
  if ((mask[word] & bit) == 0u) { return; }
  var list = LIST_GRASS;
  var first = 0u;
  while (list < LIST_DROPS && wg.x >= first + list_groups(list)) {
    first += list_groups(list);
    list++;
  }
  var slot = cull_offset[wg.x] + countOneBits(mask[word] & (bit - 1u));
  for (var w = 0u; w < word; w++) { slot += countOneBits(mask[w]); }
  let item = (wg.x - first) * CULL_GROUP + li;
  if (list == LIST_GRASS_FAR) {
    slot = far_blade_slot(slot);
  } else if (list == LIST_LEAVES) {
    slot += list_leaves();
  } else if (list == LIST_DROPS) {
    slot += list_drops();
  }
  visible_rw[slot] = item;
}
