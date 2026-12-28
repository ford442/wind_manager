# Yard volume: measured results

Logs of acceptance runs and comparisons for the [yard volume](../README.md#yard-volume-volumehtml). How to run the checks is under [Checking it](../README.md#checking-it).

## Anti-aliasing: MSAA or TAA

The yard had no anti-aliasing. Two ways to add it were built and compared on the same scene states: **4× MSAA** on the opaque pass, and **TAA** (one jittered sample per pixel, 8 Halton offsets, history reprojected with `prev_view_proj` at the nearest depth, Catmull-Rom lookup, variance clip, 10 % of the new frame). The reference is the mean of 16 jittered 4-sample frames of the same instant, with every blade at full detail. 960 × 600, *medium*, a 4 m/s wind, mist, spray and bloom off; error is RMS over the frame in 8-bit levels, lower is better.

| | None | 4× MSAA | TAA |
|---|---:|---:|---:|
| Orbit: all still | 9.4 | 4.8 | **3.5** |
| Orbit: wind | 9.0 | 4.4 | **3.9** |
| …on the hero tree's crown only | 8.0 | **4.9** | 9.3 |
| Orbit: wind, camera turning 0.6 rad/s | 8.8 | **4.4** | 4.8 |
| First person: all still | 6.7 | 3.2 | **2.6** |
| First person: wind | 6.8 | 3.2 | 3.3 |
| First person: wind, camera turning 0.6 rad/s | 7.0 | 3.3 | 3.4 |
| First person: walking, 1.6 m/s | 6.5 | **3.1** | 3.8 |
| First person: running, 4.2 m/s | 6.1 | **2.9** | 4.0 |
| First person: looking round, 2.4 rad/s | 8.1 | **4.3** | 5.4 |
| Flicker in the wind (orbit / first person), frame-to-frame change the reference does not show | 7.4 / 5.6 | 4.5 / 3.2 | **2.9 / 2.0** |
| Added GPU time, SwiftShader (says little about a GPU) | – | 108 ms | 110 ms |
| Added memory at 1080p | – | 66 MB (99 MB without `rg11b10ufloat-renderable`) | 58 MB |

TAA wins while the camera stands still and flickers less in far grass. It ties or loses once the camera moves (by more the faster it goes), and on a wind-blown crown it is worse than nothing: leaves and blades are placed in the vertex shader, so the history has no motion vectors for them and smears the very motion this view is for. **MSAA** is what the yard uses. Motion vectors for foliage (last frame's sway, lawn and wind state, kept for a second evaluation) are what a better TAA would need.

## Acceptance runs

Last run (SwiftShader, default grid, `--dt 0.0167`, 20 s per experiment, shots at *medium*, `--before b4f4e04`, the last revision without culling, shadow map and MSAA): **17 / 17 checks pass**, with the same numbers as before that work: it changed the drawing only, and `npm run parity` finds every solver field bit-identical.

| Done when | Measured |
|---|---|
| The yard's solids come from the glTF asset | 9 colliders (3 houses, 5 trunks, the back fence) voxelized on the GPU into 681 solid cells of 110,592; the CPU reference gives the same mask (0 cells differ) |
| Vertical hose: outflow moves in +x and +z along the ground | Ground front (outward speed > 0.15 m/s) reaches 7.0 m in +x, 6.0 m in +z, 6.3 m in −x, 6.3 m in −z by t = 20 s; 0.4 m/s at 2 m; ground 15 K below ambient (wet-bulb) |
| …and the hero tree responds when that front arrives | Gust at the tree's base 0.21 m/s at t = 12 s (4.2 m from the hose). Outward crown sway ≤ 0.34 cm while its base is calm, 3.47 cm after the front arrives |
| Latent heat OFF does not produce that front | Same spray: no front in any direction, no cooling, and the tree is drawn 1.0 cm *toward* the hose (entrainment) instead of pushed away |
| A house stops velocity in 3D as in 2D | Hose aimed at the left house: |u| = 0 in all 681 solid cells and 0 into every solid face; cold air piles against the wall in the side view |
| 60 fps on the default grid on a mid-range GPU | **Not measured on a real GPU yet**: no machine this was developed on had one. SwiftShader (CPU) takes ~0.77 s per frame for the solver + bake + side view, which says nothing about a GPU. On a GPU with `timestamp-query`, the *GPU budget* panel shows each pass group against 16.7 ms: that is the number to check, and *Light → quality* is the knob. |
| *medium* costs no more than before culling, shadow map and MSAA | **Not measured on a real GPU yet.** `npm run bench:yard -- --before b4f4e04` prints the table that belongs here. On SwiftShader, where vertices cost far more than on a GPU, the yard's passes at 960 × 600 take 2.2 s per frame instead of 6.7 s from the orbit camera, and 2.0 s instead of 6.2 s in first person. |

| Latent heat ON (orbit) | Latent heat OFF (orbit) |
|---|---|
| ![Yard volume, latent heat on: lit spray, tracer streaks spreading along the lawn to the hero tree](../public/gallery/volume-latent-on.jpg) | ![Yard volume, latent heat off: the same spray, tracers only in a column over the hose](../public/gallery/volume-latent-off.jpg) |
| **First person, beside the hose, toward the sun** | **Wind only: tracers and dust** |
| ![First person: the spray column, the sun with bloom, outflow streaks across the lawn](../public/gallery/volume-first-person.jpg) | ![Tracers spreading from the hose and a dust veil lifted from the dry lawn past the wet patch](../public/gallery/volume-wind.jpg) |

**Terrain** (`--only terrain`, SwiftShader, default grid, `--dt 0.0167`, 20 s per experiment): **35 / 35 checks pass** (32 terrain checks plus the 3 shared mask and buffer checks).

| Done when | Measured |
|---|---|
| CPU and GPU voxelization match cell for cell on representative grids and slopes | 24 cases: the yard, coarse, fine and slab grids × slope 2 m / 3 m, hill 2.5 m / 0.75 m, valley 1.5 m / 3 m, with the yard placed on each: 0 of 3,022,848 cells differ. Every column's top ground cell is within half a cell of its height (worst 0.167 m on the default grid, whose half cell is 0.167 m) |
| Rendered ground, mask, solver and table agree | Slope, hill and valley on the default grid: the live mask equals the placed colliders plus the CPU ground (0 cells differ); the solver's first air row matches the staircase in all 4,608 columns; the drawn surface, read back from the depth buffer at 384 points (380–381 visible from above), is within 0.38–0.52 cm of the height table |
| Camera collision | The walker crosses the slope, hill and valley along a clear lane with its eye 1.7000 m above the drawn ground; walking uphill into the house on the hill stops at x = 8.08 m, against its wall (centre 8.96 m) |
| Flow on non-flat ground | Hose halfway up the 2 m slope: the cold outflow reaches 6.3 m downhill and 4.3 m uphill by t = 20 s (±z 6.3 / 5.7 m), with the ground 14.8 K below ambient. Hose aimed at the house on the hill: 16.6 K below ambient at 20 s (peak 18.9 K), below the wet-bulb limit (see the limits under [Terrain](physics.md#terrain)) |
| Solids and the ground | In both runs (the slope hose, and a hose aimed at the house on the hill): |u| = 0 in every solid cell (13,824 / 12,000 of them ground) and 0 into every ground or solid face; face divergence ≤ 0.21 /s |
| Spray on non-flat ground | No live parcel inside the ground or a solid (of up to 125,130 / 73,715); the spray wets 221 / 159 ground columns, the farthest 2.9 / 4.7 m from the source |

| Slope: hose halfway up (the side view: the cold pool drains downhill, left) |
|---|
| ![The yard on a 2 m slope: the spray, wet lawn, and in the side view the cold outflow running farther down the staircase than up it](../public/gallery/volume-slope-hose.jpg) |

Before | after culling, the shadow map and MSAA (`check:volume --before b4f4e04`, same preset, same sim time), from the orbit camera and in first person:

![Orbit. Before: a white disc on the wet lawn, dark balls in the tree crowns, blurred shadows. After: none of the disc or the balls, and shadows shaped like the trees and houses that cast them](../public/gallery/compare-volume-latent-on.jpg)

![First person. Before: jagged edges on the leaves and the roof. After: clean edges, and the eaves cast a sharp shadow on the wall](../public/gallery/compare-volume-first-person.jpg)
