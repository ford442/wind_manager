# wind_manager

An interactive simulation of **evaporative downdraft** — the real effect behind the garden-hose observation: a fine water spray evaporatively cools the air it rises through, that cooled air becomes negatively buoyant and sinks, and the sinking column spreads along the floor as a radial outflow gust (a backyard dry microburst).

The main app is a **WebGPU** coupled air / droplet / temperature solver. Drag emitters on the canvas, tune ambient humidity, toggle latent heat, and watch grass, trees, and flow tracers respond.

## Getting started

### Requirements

| Requirement | Details |
|---|---|
| **Browser** | Chrome 113+, Edge 113+, or another Chromium browser with **WebGPU** enabled; Chrome 121+ on Android 12+ |
| **GPU** | Any GPU with a working WebGPU adapter (most discrete and integrated GPUs from the last ~8 years). Smaller GPUs and phones get a smaller grid ([quality tiers](#devices-quality-tiers-and-access)); the slice also runs on compatibility-mode (OpenGL ES / D3D11 class) adapters |
| **Node.js** | 22.12+ (for development only — the built app is static). `.nvmrc` pins 22; `engines` and `.npmrc` (`engine-strict`) enforce the floor that Vite 8 and Vitest 5 need |

**WebGPU check:** open the app. If you see *"WebGPU unavailable"*, try:

1. Update Chrome or Edge to the latest version.
2. Visit `chrome://gpu` and confirm **WebGPU** is *Hardware accelerated*.
3. On Linux, ensure Vulkan drivers are installed for your GPU.
4. Firefox WebGPU support is improving but Chrome/Edge are the most reliable today.

Safari 18+ has WebGPU on macOS; test before relying on it in production demos.

### Run locally

```bash
npm ci            # exact versions from package-lock.json (Vite 8, Vitest 5)
npm run dev
# open the URL shown (usually http://localhost:5173)
```

| Command | Purpose |
|---|---|
| `npm run dev` | Hot-reload development server |
| `npm run build` | Production build → `dist/` |
| `npm run preview` | Serve the production build locally |
| `npm run lint` | ESLint on the whole repo: `src/`, `test/`, `tools/` (TypeScript-aware rules) and `scripts/` |
| `npm run typecheck` | `tsc --noEmit` over `src/`, `test/`, `tools/`, `vite.config.ts` and `scripts/*.mjs` (`// @ts-check` + JSDoc) |
| `npm test` | Vitest unit tests (`test/`); `npm run test:watch` re-runs on change |
| `npm run verify` | Lint + typecheck + tests + production build (pre-push / CI) |
| `npm run check:wgsl` | Validate every concatenated shader module with Naga (needs `naga`, see below) |
| `npm run check:ref` | Build and run the C++ scalar reference; check it still matches the shaders (needs `cmake` + a C++17 compiler) |
| `npm run build:ref-wasm` | Build the C++ reference to WebAssembly (needs [Emscripten](https://emscripten.org/): `emcmake` on the `PATH`); `npm test` then also runs the goldens against it |
| `npm run check:ref:wasm` | `build:ref-wasm`, the C++ test under Node, and the golden table in Vitest against the WASM build (fails if it is missing) |
| `npm run check:gpu` | GPU-executing checks in headless Chromium + WebGPU (SwiftShader without a GPU): quality tiers on emulated adapters, both apps step, slice preset goldens (needs Playwright; see [GPU checks](#gpu-checks-npm-run-checkgpu)) |
| `npm run check:offline` | After `npm run build`: serve `dist/`, install the service worker, go offline, and start both apps from the cache (needs Playwright) |
| `npm run check:volume` | Headless acceptance run of the yard volume in Chromium + WebGPU (needs Playwright; see [Yard volume](#yard-volume-volumehtml)) |
| `npm run build:yard` | Rebuild `public/models/yard.glb` (houses, fence, trees, colliders) from the shared layout |
| `npm run parity` | Capture what both apps compute on a revision, and compare two captures (needs Playwright; see [Solver parity](#solver-parity-npm-run-parity)) |

### Verification

Before opening a PR or pushing to `main`, run:

```bash
npm run verify
```

This runs ESLint (`eslint.config.js`), TypeScript checking (`tsconfig.json`: `strict` plus `noUncheckedIndexedAccess`, `noImplicitOverride`, `exactOptionalPropertyTypes` and `verbatimModuleSyntax`), the Vitest suite and the Vite production build.

The CPU numerical checks of the pressure solvers live in the Vitest suite: `test/sim/pressure.test.ts` (operator `A = GᵀG`, Galerkin levels, wall constraints, V-cycle vs. the old 30-iteration Jacobi solve) and `test/volume/pressure.test.ts` (the yard volume's operator, levels and V-cycle settings, including the constants its variant compiles into `pressure.wgsl`). Beside them are tests for the shared solver build (`test/solver/`: variant preludes, the shader module manifest, the pass scheduler), the physics schema and the CPU twins of the extended physics (`test/physics/`), the C++ golden table run against those twins and, when built, the WebAssembly reference (`test/ref/goldens.test.ts`), the GPU app lifecycle and device-loss recovery (`test/gpu/app.test.ts`, against a fake device), `sim/params`, `sim/state` (JSON and URL-hash round trips), `sim/advanced` and `sim/presets` clamping, `volume/grid` buffer tables and `volume/camera` matrices.

`verify` never executes a shader or checks a physics constant, so CI also runs two checks that need no GPU. The GitHub Actions workflow (`.github/workflows/ci.yml`) runs `npm audit --audit-level=high` (fails the job), `verify` and `check:wgsl` in its `verify` job and `check:ref` and `check:ref:wasm` in its `ref` job (which also re-derives the golden table and fails if it differs from the committed one), on push and pull requests. Run all three before opening a PR that touches `src/shaders/`, `src/solver/`, `src/physics/`, or `ref/`, and a parity capture (below) before one that changes what the solver records.

Two more CI jobs execute shaders on a real WebGPU device, Chromium's SwiftShader (Vulkan on the CPU) in headless Playwright:

| Job | When | Runs | Artifact |
|---|---|---|---|
| `gpu` | push, pull requests, manual | `check:gpu` (tiers, both apps step, soil column, ambient wind, slice goldens), then `build` + `check:offline` | `gpu-check` (renders, amplified diffs, `results.json`) |
| `volume` | push to `main`, nightly, manual | `check:volume --dt 0.0167` (the yard's physics acceptance; about an hour on SwiftShader) | `volume-shots` (the lit-yard shots of each experiment) |

#### GPU checks (`npm run check:gpu`)

`scripts/gpu-check.mjs` starts the Vite dev server and drives both harness pages:

1. **Tiers.** A core adapter starts at *high* (the app as it was). `?gpu=mobile&bench=1` emulates a phone (WebGPU's minimum core limits, no `timestamp-query`): the slice starts at a reduced tier, never a `GpuLimitError`, and the startup benchmark steps it down when it is slow. `?gpu=compat` runs the slice on a compatibility-mode device; `?gpu=compat-min` (compatibility mode at its default limits, no storage buffers in vertex shaders) fails cleanly and names the limit. Every run that starts steps frames with finite fields (`--no-tiers` skips this section).
2. **Volume.** The yard starts at `?tier=low`, steps, and its probe is finite (`--no-volume` skips it).
3. **Soil column** (`--no-soil` skips it). The WGSL `soil_column` kernel of each app (the harnesses' `soilKernel`, `src/solver/soilKernel.ts`) runs once on six synthetic columns covering every branch, against the CPU twin (to 3 mK, 2·10⁻⁶ in θ, 10⁻⁵ kg/m²). Then short slice runs at the low tier: dry ground keeps its water and its sunlit equilibrium; saturated ground drains, moistens the air above and stays more than 10 K cooler; the *Sprinkler on dry soil* preset stores water and cools the skin where it lands; and with the sprinkler off and the air relaxed to where it can take water again (relaxation at its maximum, every drop landed), the surface water goes down and nothing is gained; and a volume hose aimed at the lawn stores water in the floor cells it hits. Every store stays in range and the fields finite.
4. **Ambient wind** (`--no-wind` skips it). Both apps at the low tier. Without emitters or solids, a 3 m/s wind stays uniform in every cell and T and q stay ambient. Past the houses and down a slope the fields stay finite, speeds and divergence bounded and the air ambient: the wind injects no heat or vapour. With a hose, the centre of the cold air moves downwind of the calm run's (the slice: west and east winds; the yard: west and north).
5. **Goldens.** Four slice presets (`default`, `house-spray`, `latent-off`, `water-plus-air`) at the low tier, drawn as the physics view after 60 frames, against `test/golden/slice-<preset>.png`. A pixel differs when a channel is off by more than 24; a preset fails when more than 0.5 % of pixels differ or the mean difference exceeds 1.5. The goldens are SwiftShader renders: on a real GPU expect differences, and `--update-goldens` writes that machine's renders instead. Options: `--out DIR`, `--frames N`, `--presets a,b`, `--threshold`, `--max-frac`, `--max-mean`.

#### Shader validation (`npm run check:wgsl`)

No `.wgsl` file is compiled on its own: every module is a list of parts joined with `\n`, e.g. a solver stage is `generated prelude + common + dim2|dim3 + grid + solver + <stage>.wgsl` (see [Solver architecture](#solver-architecture)). `src/shaders/modules.ts` is the one list of every module both apps compile; the apps compile `spec.parts`, and `scripts/validate-wgsl.mjs` loads that same TypeScript module through Vite's module runner and runs [Naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga) on exactly that text, mapping errors back to `file:line`. That is twenty-two modules: the six solver stages (the five below plus `coalesce`) and the instruments for **both** variants (slice and volume), the tracers, the environment, the slice renderer, and the yard's simulation, mist, scene, post and voxelization modules. It also fails if a `.wgsl` file is in no module, if a module declares an entry point it does not list (or the reverse), or if TypeScript names an `entry`/`entryPoint` that no module declares.

```bash
cargo install naga-cli --version 30.0.2 --locked   # once; or set NAGA=/path/to/naga
npm run check:wgsl
```

Naga is not Tint (Chrome's compiler), so a pass means "Naga accepts it", which also covers Firefox's WebGPU. Runtime `getCompilationInfo()` in `compileShaderModule` remains the check for the browser you actually run. One convention follows from this: **do not pass `ptr<storage, …>` or `ptr<uniform, …>` to functions.** That needs the WGSL `unrestricted_pointer_parameters` extension, which Naga has not implemented. Read the module-scope binding directly instead (see `sample_vel` in `tracers.wgsl` and `render.wgsl`).

#### C++ scalar reference (`npm run check:ref`)

The solver stays in WGSL on the GPU. `ref/` is not a second simulator: it restates only the closed-form scalars documented below, in one translation unit: `q_sat`, virtual temperature, one d² radius step and the mass it implies, the latent `ΔT`, and every closed-form term of the [extended physics](#extended-physics) (Smagorinsky ν_t for a given strain, its stability limit, the vorticity-confinement force, the slice's terrain profiles, canopy drag and interception, wet-leaf evaporation, the drop-size quantiles and moments, the coalescence kernel and probability, and the ground skin's energy balance). The scenario is dry 30 °C air (20 % RH), the slice's cell and substep, and a 100 µm drop, with latent heat on and off.

The golden values live in one table, `ref/goldens.inc` (one `G(label, fn, want, rel_tol, args…)` line per case, 120 cases), generated by `ref/derive_goldens.py`: a 50-digit [mpmath](https://mpmath.org/) evaluation of each formula, written there from scratch and never calling `ref/`. The relative tolerance is `1e-9`: tight enough to catch a transposed digit in a constant, loose enough to ignore compiler differences. Three implementations run that same table:

- **C++, native**: `ref/wind_ref_test.cpp` expands it against the flat C API `ref/wind_ref_c.h` (`check:ref`).
- **C++, WebAssembly**: `npm run build:ref-wasm` compiles `ref/` with Emscripten (`emcmake cmake`) into one self-contained ES module, `build/ref-wasm/wind_ref.mjs`; `test/ref/goldens.test.ts` loads it in Vitest and runs every golden. The C++ test also runs under Node there (`ctest`).
- **TypeScript**: the same Vitest file runs every golden against the CPU twins in `src/physics/` (and `terrainHeight` in `src/sim/terrain.ts`) on every `npm test`, WASM or not.

For a native build from the repository root, run `cmake -S ref -B build/ref`, `cmake --build build/ref`, then `ctest --test-dir build/ref --output-on-failure` (or use `npm run check:ref` for the parity check plus all three steps). CMake writes `compile_commands.json` to `build/ref/` with Makefile and Ninja generators, for use by IDEs and editor tooling. The Emscripten build uses the same setting and writes its database to `build/ref-wasm/` when its generator supports compile databases. Both build directories are ignored.

`scripts/check-ref-parity.mjs` stops `ref/` from drifting away from the code it mirrors: the constants in `ref/wind_ref.hpp` must equal those in `common.wgsl`, and so must the `PHYS` table of the TypeScript twins (`src/physics/constants.ts`); the pinned formulas must still appear verbatim in the shaders, the twins and this README; and the test's scenario (`SCENARIO_*` in `ref/wind_ref_test.cpp`: ambient T and RH, dt, cell size) must be the slice's defaults, read from the physics schema itself. If it fires after an intentional change, update `ref/`, change the formula in `ref/derive_goldens.py` and re-run it (`python3 ref/derive_goldens.py`, needs `pip install mpmath`), then update the pin.

#### Solver parity (`npm run parity`)

A refactor of the solver, or of anything that records it, should not change what the apps compute. `scripts/parity.mjs` drives both pages in headless Chromium through their `?harness` APIs (`window.__wmSlice`, `window.__wmVolume`), runs a fixed set of presets from reset, and at fixed frame counts saves every solver field, the diagnostics and probes, and a screenshot. Capture on two revisions (each from its own checkout: Vite serves the working tree) and compare:

```bash
npm run parity -- capture --out .parity/base      # on the old revision (--quick: fewer frames)
npm run parity -- capture --out .parity/new       # on the new one
npm run parity -- compare .parity/new .parity/base
```

Fields are compared relative to their own variation, with gates that tighten toward the first frames (float rounding grows chaotically with sim time); identical buffers are reported as bit-identical. Compare captures taken with the same `--quick` setting when the screenshots matter: a quick capture's last screenshot is at frame 60, a full one's at frame 240. On SwiftShader both apps are deterministic: two captures of one revision are bit-identical in every field.

#### Tool acceptance (`npm run check:tool`)

`scripts/tool-acceptance.mjs` drives the [measure-and-compare tool](#measure-compare-export) headlessly (SwiftShader without a GPU, a few minutes): it records a run with a seed, probes, an ambient change and a burst, then checks that two pages opened on its replay link render the identical frame and that it is the original run's frame (byte-for-byte PNG), also when the page draws only every fourth simulation frame, that another seed renders a different one, that each probe's CSV series equals what its chart draws (scenario A alone, and B on the joined A/B time axis), that the GPU instruments agree with their CPU twin on the same fields (slice and yard volume), and that scenario B, a copy of A, renders A's frame.

```bash
npm run check:tool              # -- --frames 40 (frames per run)
```

**Lint policy:** `no-explicit-any` is an error. Prefer typed helpers in `src/ui/dom.ts` and `src/render/webgpu.ts`. If you must suppress a rule, use `// eslint-disable-next-line <rule> -- <reason>` on the next line only — not blanket file disables.

### First 60 seconds

1. **Load a preset** — try *100 ft tree shake* or *Strong vertical hose (left)*.
2. **Watch the temperature overlay** (default) — blue = cooled air sinking; warm colors rise with the spray.
3. **Toggle latent heat OFF** — same spray geometry, but momentum-only updraft instead of downdraft (proof of mechanism).
4. **Click the canvas** to place water emitters; **Shift+click** for pure air streams (momentum only).
5. **Load *Spray into the left house*** — the wall gets wet and the gust sheds along it; toggle **Obstacles** OFF to see the old see-through houses.
6. **Copy link** (Share panel) to bookmark or share an exact experiment; **Copy replay link** (under the canvas) to share the run itself, frame for frame.

## Devices, quality tiers and access

### Quality tiers

Instead of refusing an adapter that lacks a limit, both apps pick a **quality tier** (`src/gpu/tiers.ts`, `src/sim/tiers.ts`, `src/volume/tiers.ts`) and size their buffers for it:

| Tier | Slice grid (default / largest) | Slice droplets | Volume grids offered | Volume droplets | Volume render quality |
|---|---|---|---|---|---|
| High | 512 × 128 / 512 × 256 | 200 000 | yard, fine, slab, coarse | 200 000 | medium |
| Medium | 384 × 96 / 384 × 192 | 150 000 | yard, slab, coarse | 100 000 (parcels carry 2× the drops) | low |
| Low | 256 × 64 / 256 × 128 | 100 000 | coarse (64 × 16 × 32), yard | 50 000 (4×) | low (fewer raymarch steps) |

At start the app takes the highest tier whose buffers and per-stage limits fit `adapter.limits`, caps it by adapter class (software and compatibility-mode adapters start at low; phones, and adapters that offer only WebGPU's minimum compute limits, at medium), then runs a **short benchmark** on the device it got: 3 warm-up and 8 timed frames, GPU time from `timestamp-query` when available (budget 22 ms) or wall time (30 ms). It measures a run under way, not an empty domain: the drop pool first gets about as many drops as the emitters keep in the air. Over budget, it steps down a tier on the same device and measures again. The result is remembered per adapter (`localStorage`), so the benchmark runs once, and again when a new version of the app measures differently. Volume tiers lower the droplet pool by giving each simulated parcel more physical drops, so the spray's water flux is unchanged.

The **Quality tier** menu in each panel shows the tier, why it was chosen and the benchmark; *Auto* goes back to the automatic choice (and forgets the benchmark), *High / Medium / Low* restarts the device at that tier. The menu **Resolution** next to it is separate: it sets how many pixels are drawn and never touches the simulation (see [Simulation speed and display](#simulation-speed-and-display)). Only when not even the low tier fits does the page show a `GpuLimitError`, naming the limit.

**Compatibility mode** (the slice only): when no core adapter exists, the slice requests a `featureLevel: 'compatibility'` adapter (OpenGL ES / D3D11 class) with the storage buffers its render pipelines use per stage (4 in vertex, 6 in fragment shaders), and starts at the low tier. Its buffers are not yet repacked into WebGPU's compatibility defaults (4 per stage, 0 in vertex shaders), so adapters that offer only those fail with a clear message. The volume stays core-only: its mist raymarch reads the depth texture with `textureLoad`, which compatibility mode does not allow.

### `shader-f16`

With `?f16=1`, both apps ask for `shader-f16` when the adapter offers it and then store the **coarse multigrid levels** of the pressure solve in f16 (`src/solver/variant.ts`: `F16_FINE_PRESSURE` for the finest level's module, `F16_COARSE_PRESSURE` for the rest; arithmetic stays f32). The WGSL prelude switches the `LevelScalar` / `CoarseScalar` aliases and adds `enable f16;`, so one `pressure.wgsl` builds both ways, and `check:wgsl` validates the f32 and both f16 variants of each solver (26 modules). The finest level, velocity, T and q stay f32: they carry the physics the diagnostics measure, while the coarse levels only feed corrections that the f32 fine smoother cleans up. `test/volume/pressure.test.ts` runs the V-cycle with every coarse-level store rounded to f16 and requires the same convergence as f32. It is opt-in because SwiftShader has no `shader-f16`, so CI cannot execute it; the tier status shows `· f16` when it is on.

### URL parameters

| Parameter | Effect |
|---|---|
| `?tier=high\|medium\|low\|auto` | Start at that tier (no ceiling, no benchmark); `auto` ignores a stored choice |
| `?gpu=baseline\|mobile\|compat\|compat-min\|software` | Emulate a smaller adapter (limits clamped, features removed), for testing tiers on a desktop |
| `?bench=1\|0` | Force the startup benchmark on (also in harness pages) or off |
| `?f16=1\|0` | Ask for `shader-f16` (f16 coarse multigrid levels) or don't |
| `?palette=classic\|cvd` | Overlay palette (also in each panel) |
| `?motion=reduce\|full` | Reduced motion on or off, over the system setting |

`?harness` pages stay deterministic: they read only the URL (no stored tier, palette or motion choice, no system reduced-motion), and skip the ceiling and benchmark unless `?gpu` or `?bench` asks for them.

### Touch, keyboard and display

- **Touch (slice):** tap empty canvas for a water spray, double-tap for an air stream, drag an emitter to move it and its ring or handle to aim it; hit targets grow on coarse pointers. Below 720 px the panel moves under the canvas and buttons grow to touch size.
- **Touch (volume):** one finger orbits (first person: looks), two fingers pinch to zoom (first person: walk) and drag together to pan, double-tap the ground to move the selected source. The gesture logic is `src/volume/gestures.ts`, unit-tested in `test/volume/gestures.test.ts`.
- **Keyboard (slice):** Tab to the canvas, then arrows move the selected emitter (Shift: 0.5 m steps), `[` / `]` tilt it, `N` / `P` select the next / previous, `W` / `A` add a water spray / an air stream, `Delete` removes, `Escape` deselects, `Space` bursts. Each change is announced in a polite live region (`src/ui/emitterKeys.ts`).
- **Keyboard (volume):** arrows / WASD move the view in either camera mode, Q / E turn, R / F tilt, + / − zoom.
- **Sliders:** every range input has an accessible name (from its row label) and an `aria-valuetext` that follows the readout beside it, so screen readers say *"Tracer lifetime, 10 s"*; sliders take arrows, Page Up / Down, Home / End. Focus is always visible.
- **Palette:** *Colour-blind safe* (`cvd`) draws speed in viridis, humidity in a cividis-like blue → grey → yellow, temperature as dark → blue (cold) / dark → bright yellow (warm), so cold and warm differ in brightness as well as hue, and the emitter kinds in Okabe–Ito sky blue / orange (`src/shaders/palette.wgsl`, both apps, side view and 3D tracers included).
- **Reduced motion:** with `prefers-reduced-motion: reduce` (or the panel's *Reduce motion* box) the simulation starts paused with a note to press Resume and the wet-ground glints hold still; the system setting also turns CSS transitions and animations off. The choice is remembered (`src/ui/viewPrefs.ts`).

### Offline (PWA)

The production build is an installable **progressive web app** (`vite-plugin-pwa`, configured in `vite.config.ts`): a web manifest with icons (`public/icons/`) and a Workbox service worker that precaches both pages, their code and shaders, the gallery and the yard model (about 1.2 MB). After one online visit, the app opens and runs with no network, e.g. for classroom demos; query strings (`?tier=…`, share links) open the cached pages. The service worker registers only in production builds and never on `?harness` pages (`src/pwa.ts`); new deployments update it automatically. Only the weather import needs the network. `npm run check:offline` (and the CI `gpu` job) verifies this end to end.

## Measure, compare, export

The panel under the slice canvas (and under the yard view in `volume.html`) turns the sim into an instrument.

**Probes.** *+ Place probe*, then click the canvas: an anemometer, thermometer or hygrometer at that point (in the yard, type x, y, z). Every probe reads u, v (w), |u|, T, q and RH every frame, interpolated as the solver interpolates (bilinear / trilinear), and flags a probe inside a solid. Up to 16 probes; they are shared by both scenarios.

**Diagnostics against theory.** Each frame the GPU also reduces the fields to one record (`src/shaders/instruments.wgsl`): min/max T, max |u|, and per ground column the **cold pool**, the contiguous air above the ground whose virtual temperature is more than ΔT<sub>v</sub> (default 0.3 K) below ambient. The table beside the charts shows, next to the analytic estimate:

| Measured | Estimate / reference |
|---|---|
| max cooling T<sub>amb</sub> − T<sub>min</sub> | the wet-bulb depression T − T<sub>w</sub> (the coldest evaporation can make; c<sub>p</sub>(T − T<sub>w</sub>) = L<sub>v</sub>(q<sub>sat</sub>(T<sub>w</sub>) − q)) |
| cold-pool depth h (mean over its columns, and max), its length (slice) or area (yard) | |
| g′ = g ΔT<sub>v</sub>/T<sub>v</sub>, depth-weighted over the pool | |
| front speed U: least-squares slope of the cold-pool edge over the last second | the density current **U = k √(g′h)** (k = 0.7 by default) |
| Froude number U/√(g′h) | 1/√2 (Benjamin 1968, half-depth current) to √2 (deep limit) |
| cold-pool edge and gust front (furthest ground column with outward wind above 0.15 m/s), per direction from the first hose | |
| max outflow: strongest horizontal wind in the ground layer (0.5 m) | |
| water evaporated (exact: every substep sums the solver's fixed-point evaporation, as a 64-bit integer) and the latent heat L<sub>v</sub>m it took | |
| sensible heat deficit ρc<sub>p</sub>Σ(T<sub>amb</sub> − T)V, vapour excess ρΣ(q − q<sub>amb</sub>)V | the latent heat and the water evaporated: what a closed domain would hold (relaxation and the boundaries take some back) |

The slice's budgets are per metre of depth. Thresholds and k are under *Instrument settings*. The record is 640 bytes, copied into a ring of 16 mapped buffers and read with `mapAsync` a frame or two later: the frame never waits for it, and a frame that finds every slot in flight is counted and skipped, not stalled.

**Charts and CSV.** Four live charts (uPlot): cold-pool edge and gust front, front speed against k√(g′h), the probes (one quantity at a time) and the evaporation budget. They draw the very arrays the CSV export writes (`src/analysis/series.ts`; numbers in shortest round-trip form), so a probe's CSV column is what its chart shows. One row per sampled frame: `time_s, frame`, the diagnostics, then `p1_speed_m_s, p1_T_C, …` per probe.

**Scenario A/B.** *Compare A / B* runs a second parameter set beside the first on the same GPU: its own fields, drops, solver and instruments (the pass graph is simply built twice), drawn in a second canvas. B starts as a copy of A. The panel edits one scenario at a time (*Edit A / Edit B*, or click a canvas); both restart together so their clocks match, and the charts and table show both (A blue, B orange).

**Export.** *CSV* (per scenario), *PNG* (the canvases with their labels and probe markers, composited right after the frame's submit, while the WebGPU canvas still holds it), *Record WebM* (`MediaRecorder` on that composite) and *VTK*: a legacy-VTK binary `STRUCTURED_POINTS` file of the edited scenario's fields (velocity vectors, speed, T, ΔT, q, RH, pressure, solid mask at cell centres; the slice is a one-cell slab) that ParaView, VisIt and pyvista open directly.

**Deterministic replay.** A run is a function of its **seed**, its settings and the frames at which they changed:

- Every random number the GPU draws hashes a per-dispatch seed that the CPU counts up from the run's seed (`src/sim/seed.ts`; seed 1 is the counter the solver always used, so default runs are unchanged).
- Where a new drop or tracer lands in its pool is assigned on the CPU (`Emitter.slot`), not by an atomic counter racing between threads; the two-way coupling already sums in fixed-point integers, which do not depend on order.
- The sim advances a fixed `dt × substeps` per simulation frame, and grass, trees and sparkle follow the sim's time, never the wall clock; bursts count down in sim time. A display refresh runs zero, one or several simulation frames ([below](#simulation-speed-and-display)), which changes when a frame is shown, not what is in it.
- The recorder logs every parameter change as a patch keyed by the sim frame it first applies to (`src/sim/replay.ts`); *Copy replay link* puts the state at the last reset, the seed and that log in the URL (share codec **v2**; v1 links still load, with seed 1). Opening it replays the changes at the same frames. A replay link loads its parameters exactly as recorded: the stability nudge a plain link gets on load (more substeps for a coarse grid) is skipped.

Two pages on one replay link therefore render identical frames on the same GPU (`npm run check:tool` checks it, and that the frame is the original run's). One exception: with **coalescence** on, which drops pair up in a cell depends on which thread reaches the cell's slot first, so on a GPU that schedules threads nondeterministically such runs are reproducible statistically, not bit for bit (SwiftShader's are bit for bit).

**Weather.** *Import weather* (Ambient section) takes a place name or "lat, lon", asks [Open-Meteo](https://open-meteo.com/) (no key; only that text is sent) for the current temperature, humidity and wind, and sets ambient T and RH, clamped to the solver's ranges. The wind is not applied by the import: **Use imported wind** then sets it as the [ambient wind](#ambient-wind), so an import never changes a scenario's air flow by itself. The report is the 10 m wind; the solver blows it at every height, and the slider stops at 10 m/s.

---

## The physics (plain language)

Think of three coupled things happening at once:

### 1. Tiny water drops cool the air (latent heat)

When a droplet evaporates, it steals heat from the surrounding air — the same reason sweating cools you. In the sim, each droplet shrinks following a **d² law**: the rate at which its *surface area* delivers vapor depends on how dry the air is. Dry, hot ambient air evaporates drops fastest.

### 2. Cooled humid air is "heavy" (virtual temperature)

Humid air contains water vapor, which is lighter than dry air — but **evaporative cooling** usually wins. The sim uses **virtual temperature**: a single number that combines actual temperature and humidity to decide whether a parcel floats or sinks. After a spray passes through, the local virtual temperature drops → the parcel becomes **negatively buoyant** → it sinks.

Toggle **latent heat OFF** to disable evaporative cooling. The spray still pushes air upward (momentum), but no cooling → no downdraft. This is the "proof" that evaporation drives the effect.

### 3. Sinking air spreads along the floor

The cold column hits the ground and fans outward as a **density current** — the gust that rattles distant leaves. Houses and tree trunks are solid: the current rides over and around them rather than through. Flow tracers (cyan streaks) ride this outflow. Grass bends with local velocity; the hero tree on the right sways when the gust arrives.

**Air stream emitters** inject momentum only — no water, no humidity, no latent heat. Use them to steer or reinforce outflow without adding evaporation.

---

## Physics notes

Technical reference for the implemented model. This is a visualization-oriented stable-fluids solver, not a research CFD code — but the mechanisms are physically motivated.

### Governing idea

Coupled **Eulerian** fields (velocity **u**, temperature **T**, humidity **q**) on a collocated grid, plus **Lagrangian** droplets that exchange mass, heat, and momentum with the grid.

Each timestep (simplified):

1. Emit droplets / air impulses from configured sources.
2. Update droplets (drag, gravity, evaporation, grid deposition, floor and wall contact).
3. Apply scattered sources to **u**, **T**, **q** from droplet coupling.
4. Advect **u**, **T**, **q** into the other half of the ping-pong buffers.
5. Buoyancy from virtual temperature → update the advected **u**.
6. Boundary conditions (no-through floor, open sides and top, solid walls).
7. Pressure projection (three-level multigrid V-cycle); the advected half becomes current. No boundary velocity edits run after projection.

The advanced **Pressure V-cycles** control replaces the old Jacobi iteration count (default: 2 cycles, range: 1–4). Each cycle uses two weighted-Jacobi pre/post smooths per level and twelve coarsest-level smooths. Levels halve both even dimensions, stopping before either would become odd. The shared 64-byte simulation uniform is unchanged; old saved links use the default cycle count.

Velocities remain cell-centred. The pressure matrix is the actual collocated gradient's `GᵀG` operator, not a five-point approximation to its stride-two stencil. Restriction sums residuals within connected, same-parity fluid aggregates; prolongation injects their corrections, and coarse operators use `PᵀAP`. This preserves the centred stencil's parity subgrids and never joins fluid across a solid wall. Top ghost pressure is zero, side pressure is Neumann, and floor/wall-normal velocity components are constrained to zero.

The status panel reports **Max |div u|** in s⁻¹ from the final velocity field using the same discrete divergence as projection, not the pre-solve RHS. `npm test` (`test/sim/pressure.test.ts`) checks operator/transfer consistency, wall constraints, even grids, diagnostics, and residual reduction against the previous 30-iteration five-point solve. For a hardware comparison, load **100 ft tree shake**, keep the grid/substeps and simulation time identical, and compare this value and FPS against the old revision; software rendering is not a 60-fps hardware benchmark.

### Solid obstacles

Houses and tree trunks from the shared backyard layout (`src/render/sceneData.ts`) are **solid**. On every reset (and when the domain, grid or the **Obstacles** toggle changes) `src/sim/solids.ts` rasterizes them into one per-cell mask (`Fields.solid`): each house is a box plus its stepped roof triangle, each trunk a narrow column up to half the tree height. Foliage is porous: with **Canopy drag** on it slows the air, catches spray and holds water (see [Extended physics](#extended-physics)); with **Terrain** on, the ground profile joins the same mask. The stylized scene draws houses and trunks from the same snapped boxes, so a house that blocks the wind sits on exactly the cells that block it; the field overlays hatch solid cells.

- **Walls**: velocity inside a solid is zero, and a fluid cell next to a solid face has zero wall-normal velocity. The floor (`j = 0`) stays a no-through floor.
- **Pressure**: solid cells are not pressure unknowns. Gradient rows normal to solid faces are disabled, and every multigrid level respects that connectivity. Velocity inside a solid stays zero.
- **Advection**: velocity back-traces see the walls' zero velocity; **T** and **q** only blend fluid cells, so nothing is pulled out of a house.
- **Spray**: a drop that enters a solid leaves its water the way floor contact does (vapor, a little latent cooling, splash momentum along the surface) on the fluid side, wets the face it struck (shown as a darkened wall), runs a share down to the ground at the wall's foot, and dies. Droplet and air-stream deposits only land in fluid cells, and an air stream stops at the first wall in its path.
- **Tracers** are not seeded inside solids and slide along walls instead of stepping into them.

### d² evaporation law

For each droplet, radius squared changes at a rate proportional to the local humidity deficit:

```
dr²/dt ∝ −(q_sat(T) − q_local)
```

Mass evaporated `dm` is computed from `r` and `r_new`. This is the classic **d² law** for droplet evaporation, augmented with a Sherwood-number style correction for relative motion.

### Latent heat coupling

When latent heat is ON, evaporation deposits a temperature decrement to grid cells:

```
ΔT = −L_v · dm / (m_cell · c_p)
```

where `L_v ≈ 2.45 MJ/kg`. Humidity increases by `Δq = dm / m_cell`. Ground impacts can evaporate remaining liquid with reduced latent coupling.

### Virtual temperature buoyancy

```
T_v = (T + 273.15) · (1 + 0.61 · q)
```

Vertical acceleration: `du_y/dt ∝ g · (T_v − T_v,amb) / T_v,amb`. Damping and relaxation toward ambient **T** and **q** keep the domain from drifting.

### Droplet drag

Semi-implicit Stokes drag with Reynolds correction. Droplets feel gravity and interpolate fluid velocity from the grid. Reaction momentum is deposited back to the grid.

### Numerics

- Stable-fluids style advection + collocated multigrid pressure projection
- Substeps per simulation frame for stiff droplet coupling
- Fixed-point atomic accumulation for GPU scatter deposits
- Default grid: 512×128 over a 32 m × 8 m domain (~62 mm cells)

### Ambient wind

An optional uniform wind through both domains, **off (0 m/s) by default**: with no wind every kernel takes the same branch it always did, and a saved state or link that does not name it loads calm. Set it with **Wind speed** and **Wind from** (the Ambient section, or the yard's Experiment panel), or from [imported weather](#measure-compare-export). Both travel with share links and replay logs, and presets reset to calm.

**Direction** is meteorological: where the wind blows *from*, in degrees clockwise from north. Solver axes are x east, y up, z south (the yard's back fence is its north side), so a wind of speed V from θ moves the air at

```
u = (−V sin θ, 0, V cos θ)
```

(`windVector`, `src/physics/wind.ts`). The slice is an east–west section seen from the south: it takes only the east component, so a wind from due north or south does nothing there.

**Edges.** A side the wind blows in through is prescribed: air at the wind velocity with ambient T and q. The other open sides stay zero-gradient, and their sponge (8 % off the side-normal velocity per substep) acts only on the departure from the wind, as does the velocity damping, `u ← w + (u − w)(1 − damp · dt)`, so a uniform wind neither decays nor needs a forcing. A reset starts with the wind already blowing in every fluid cell.

**Projection.** The yard's face projection already takes the side cells' own velocity as their flux. The slice's collocated projection keeps the side rows closed, so for a wind those rows carry its flux instead (`side_flux`, `pressure.wgsl`): the wind on the upwind side, and downwind what takes the same air out again. Each y parity is its own system closed at the top, so this balance is what keeps the right-hand side solvable where terrain makes the two side columns unequal. The *max outflow* and *gust front* diagnostics, and the yard probe's fronts, are measured relative to the wind.

**Limits.** The wind is uniform in height (no boundary-layer profile; the floor is free-slip), steady, and has no gusts or turbulence. A change mid-run acts at once on the sides, but the flow takes several seconds to follow (the order of one pass of the wind through the domain: in the slice at 3 m/s the mean is at half speed after about 0.5 s and within 2 % after 5 s); **Reset** starts with it established. Around houses and trees the yard's approximate projection leaves more divergence than in still air, in proportion to the speed.

### Extended physics

These optional terms close the gaps that matter most for the downdraft story: the gust front's eddies, the spray's spread of drop sizes, drops merging, trees that the air has to push through, sloping ground, and a sun-heated afternoon the downdraft has to fight. Each one is a toggle under **Extended physics** (the slice's right panel, the volume's own panel) and is **off by default**: a saved state, link or preset that does not name it runs exactly as before, because a term that is off records no pass and each kernel branch it adds tests a coefficient that is then 0. Each term has a CPU twin in `src/physics/` (unit-tested), golden values in `ref/` (see [C++ scalar reference](#c-scalar-reference-npm-run-checkref)) and a preset that shows it.

| Term | Toggle (coefficients) | Where | Presets |
|---|---|---|---|
| Smagorinsky LES | **Smagorinsky LES** (C_s) | `eddy_viscosity` pass + diffusion in `advect` (`advect.wgsl`) | *LES outflow front*; volume: *Hose with Smagorinsky LES (eddy mixing)* |
| Vorticity confinement | **Vorticity confinement (non-physical)** (ε) | `advect` | *Vorticity confinement (non-physical visual knob)* |
| Drop-size distribution | per water emitter: **Size distribution** (scale, shape) | `emit` (`sample_radius`, `droplets.wgsl`) | *Drop-size sorting*; volume: *Fine Rosin–Rammler mist with coalescence* |
| Collision–coalescence | **Collision–coalescence** (E) | `coal_clear`, `coal_pair`, `coal_collide` (`coalesce.wgsl`) | *Collision–coalescence*; volume: the mist preset |
| Canopy | **Canopy drag** (C_d, LAD) | drag in `buoyancy`, interception in `update`, `canopy_evaporate` (`apply_scatter.wgsl`) | *100 ft tree shake*, *Spray into the canopy*; volume: *Hose through the hero crown* |
| Terrain | slice: **Terrain** (flat, slope, hill, valley; rise); volume: the **Terrain** row under the grid (flat by default) | solid mask (slice: `src/sim/terrain.ts`, `solids.ts`; volume: `src/volume/terrain.ts`, `voxelize_terrain`) | *Katabatic drain*; volume: *Slope: hose on the hillside*, *Hill: hose aimed at the house on the hillside*, *Valley: hose by the hero tree on the far bank* |
| Surface energy balance | **Sun-heated ground** (S; slice: sun angle, volume: the sun's elevation and azimuth) | `surface_energy` (`apply_scatter.wgsl`), insolation on the CPU (`src/physics/cellData.ts`) | *Sunny afternoon*; volume: *Sunny afternoon: sun-heated lawn vs the hose* |
| Soil column | **Soil column** under *Sun-heated ground* (starting moisture) | `soil_column` in place of `surface_energy` (`apply_scatter.wgsl`), `deposit_rain` (`droplets.wgsl`), starting column on the CPU (`src/physics/soil.ts`) | *Sprinkler on dry soil*; volume: *Sunny lawn over dry soil: the hose soaks a patch* |

#### Turbulence: Smagorinsky eddy viscosity

```
ν_t = (C_s Δ)² |S|,   |S| = √(2 S_ij S_ij),   S_ij = ½ (∂u_i/∂x_j + ∂u_j/∂x_i),   Δ = (Π h_a)^(1/DIM)
∂u/∂t += ∇·(ν_t ∇u),   ∂T/∂t += ∇·(ν_t/Pr_t ∇T),   ∂q/∂t += ∇·(ν_t/Pr_t ∇q),   Pr_t = 0.7
```

One extra pass per substep (`eddy_viscosity`) computes ν_t in every cell from centred velocity differences (zero velocity inside solids, zero gradient across the domain edge) into the `turb` buffer. `advect` then adds the explicit eddy diffusion to the advected u, T and q: the viscosity of a face is the mean of its two cells; solid faces are no-slip for u and carry no flux of T or q; the domain edges carry none. Explicit diffusion is stable only while `dt · ν · Σ 1/h²` stays below ½, so ν_t is capped at `NU_T_CFL / (dt Σ 1/h²)` (NU_T_CFL = 0.3; 0.07 m²/s on the slice's default grid). C_s defaults to Lilly's 0.17 (range 0.05–0.3). The semi-Lagrangian step's own numerical diffusion is still there; the eddy viscosity adds the physical, shear-dependent mixing on top of it, strongest in the spray jet and the head of the outflow. What that does, measured on the slice (*LES outflow front*, 5 s, LES on vs off): the flow's kinetic energy drops 24 % and its enstrophy 23 %, and the cold core is diluted by entrained warm air (coldest cell 33.05 °C instead of 32.36 °C at 34 °C ambient). A closure removes energy, so it does not by itself make the front roll up into billows: at 6 cm cells the resolved eddies are limited by the advection scheme, and a less diffusive one (MacCormack / BFECC) would be the next step for that. Not modelled: wall damping (van Driest) or a dynamic C_s, so the first cell over the ground is a little over-diffused.

#### Vorticity confinement (non-physical)

```
f = ε Δ (N × ω),   N = ∇|ω| / |∇|ω||,   ω = ∇ × u
```

**This is a visual knob, not physics**, and is labelled so wherever it appears. It re-injects the small eddies the semi-Lagrangian step smears out (Fedkiw et al. 2001): it adds energy that no physical process supplies. Use it to make a coarse run look livelier; do not read gust speeds off a run with it on. |ω| is stored by the `eddy_viscosity` pass (`turb.y`), so the force needs no extra pass.

#### Droplet size distribution

Each water emitter samples drop radii from its own distribution, by inverse CDF:

```
log-uniform:     r = r_min · (r_max / r_min)^U                  (the original sampler, unchanged)
log-normal:      r = r_med · σ_g^Φ⁻¹(U′)
Rosin–Rammler:   r = X · (−ln(1 − U′))^(1/n),   F(r) = 1 − exp(−(r/X)^n)
U′ = F(r_min) + (F(r_max) − F(r_min)) · U
```

U is uniform; mapping it onto `[F(r_min), F(r_max)]` truncates the distribution to the emitter's radius range without rejection, so a drop costs one quantile. The CPU computes the two bounds (`truncationBounds`); Φ⁻¹ on the GPU is Giles' single-precision erf⁻¹ polynomial (within 1e-7 of the exact function; `ref/` checks both). The untruncated moments are closed-form,

```
log-normal:      E[r^k] = r_med^k · exp(k² ln²σ_g / 2)
Rosin–Rammler:   E[r^k] = X^k · Γ(1 + k/n)
```

and the emitter panel shows the Sauter radius r₃₂ = E[r³] / E[r²] of what the emitter actually sprays (truncated, by quadrature of the sampler, which also gives the water flow readout its mean drop mass). Size sorting is not coded anywhere: drag goes as r², weight as r³, so in a crosswind the large drops of a broad spectrum fall out near the nozzle while the small ones drift downwind and evaporate there. Defaults keep the log-uniform sampler.

#### Collision–coalescence

The super-droplet method (Shima et al. 2009), one random pairing per cell and substep:

```
K = E · π (r₁ + r₂)² · |v₁ − v₂|                       collision kernel (swept volume × efficiency E)
p = ξ_j K dt / ΔV · [n (n − 1) / 2] / ⌊n/2⌋               probability for one sampled pair of the n drops in a cell
γ = min(⌊p⌋ + [u < p − ⌊p⌋], ⌊ξ_j / ξ_k⌋)                coalescences (ξ: real drops per parcel, ξ_j ≥ ξ_k)
r′ = (γ r_j³ + r_k³)^(1/3)                                merged radius; mass and momentum are conserved
```

`coal_clear` empties one slot per cell; `coal_pair` lets each drop either park in its cell's slot or take the drop already parked there (compare-and-swap), which makes ⌊n/2⌋ disjoint random pairs; `coal_collide` applies the update. In the slice every drop is one real drop, so a coalescence merges two drops into one; in the volume each parcel carries `dropsPerParcel` drops, and each drop of the parcel with fewer drops absorbs γ drops of the other parcel. Pairs form in whatever order the GPU schedules them, so runs with coalescence on are not bit-reproducible (the parity presets leave it off). Not modelled: breakup, and E's dependence on the two sizes (one E for all pairs).

#### Canopy drag, interception and wet leaves

Tree crowns get a leaf area density LAD (m²/m³, the **Leaf area density** slider): ellipses around each crown in the slice, spheres at each crown of the glTF yard in the volume. LAD lives in the static cell data after the solid mask. Then, in crown cells:

```
F = −C_d · LAD · |u| u                             porous drag, applied as u ← u / (1 + dt · C_d · LAD · |u|)
P = 1 − exp(−G · LAD · |v| dt)                     chance that leaves catch a drop in dt (G = 0.5)
W ≤ W_max = 0.2 kg/m² · LAD                        water held per m³ of crown; the excess drips off
g_v = 0.0071 · √(max(|u|, 0.1 m/s) / 0.05 m)       leaf boundary-layer conductance for vapour (m/s)
Δq = (q_sat(T) − q) · (1 − exp(−LAD · g_v · f_wet · dt)),   f_wet = (W / W_max)^(2/3),   ΔT = −L_v Δq / c_p
```

The semi-implicit drag slows the air through a crown however dense it is, but cannot reverse it. A caught drop's water joins the leaf film (one value per cell, kg/m³; at most what that cell's leaves hold) and the drop dies; `canopy_evaporate` dries the film into its cell with latent cooling, so a wetted crown keeps cooling the air after the spray stops. **100 ft tree shake** now runs with canopy drag on, so the outflow has to move air through the foliage rather than past a picture of it. Not modelled: the drag on the trunks' upwind wake (trunks are solid), leaf flutter feeding back on the flow, and the water that drips off (it is not tracked).

#### Terrain

```
slope:   z(x) = H · clamp((x/W − 0.1) / 0.8, 0, 1)
hill:    z(x) = H · (1 − smoothstep(|x/W − 0.5| / 0.35))
valley:  z(x) = H · smoothstep(|x/W − 0.5| / 0.35)
```

The profile (rise H up to 3 m) is voxelized into the solid mask as whole cells (mask value `TERRAIN_ID + 1`). The pressure solve, the walls, advection, tracers and spray therefore treat it like any solid; houses and trunks stand on it, emitters are kept above it, drops that hit it splash on the column's own ground row, and the scene draws it as earth. The four edge columns stay level, so the open side boundaries never copy from a terrain cell. There is no katabatic force: cold air on a slope is denser than the air beside it at the same height, so buoyancy and the pressure solve drain it downhill on their own. Limits: the ground is a staircase of 6 cm steps, which adds some form drag to the drainage flow.

**In the yard volume** (`src/volume/terrain.ts`) the same four profiles, with the same rise, run along the yard's 32 m length (x) and are the same at every z, so the side view is a cross-section of the yard's ground. Flat is the default, and on flat ground every terrain path is skipped: the yard is the glTF asset as authored and the solver computes exactly what it did before (`npm run parity`). One table defines the ground for every consumer: the f32 height at the centre of each (i, k) column of the current grid.

- **Mask**: cell (i, j, k) is ground when its centre is at or below the column's height, `(j + ½) · h_y ≤ H(i, k)` in f32 (one rounded product and a compare, exact on both sides). The GPU pass `voxelize_terrain` (`voxelize.wgsl`) writes it after the colliders and `voxelizeGroundCpu` is its CPU twin; `check:volume` compares the two cell for cell on every grid. Ground cells take mask value 255 (id 254, above every collider id), so the ground wins where a collider reaches into it. They fill the side columns too: every profile is level within 0.1 W of both x ends (more than the three cleared edge columns on every grid), so the open boundaries copy from cells with the same ground.
- **Solver**: the ground is a solid like a house, so the pressure solve, the walls, advection and the tracers need nothing new. The ground layer each pass reads (wet-ground evaporation, the skin, splashes, the probes) is the column's first air row above the terrain (`ground_row`, as in the slice). A drop that hits the ground lands on that row (splash and wetting, as on the floor); one that hits a house or trunk still runs down to its foot. The sun on the skin follows the smooth surface's tilt.
- **Drawn surface**: bilinear between the column centres (`groundAt` in TypeScript, `ground_at` in `yard_bind.wgsl`), level beyond the outermost ones; for these profiles that is exactly the line through the column heights. The ground mesh, grass, dust, mist shadows, the camera and the side view's surface line all read it. The staircase's top in a column is within half a cell of it (⅙ m on the default grid); `check:volume` reads the rendered depth back and compares it with the table.
- **The yard on the ground**: houses, trunks and their colliders are raised whole to the lowest ground under them, snapped down to a whole row of the default grid, so a house's uphill side is dug into the slope; a tree's trunk, collider, crown and sway band move together. Nodes tagged `extras.wind.ground: "follow"` (the back fence and its posts) are cut at the column-centre planes and draped, each vertex raised by the ground under it.
- **Emitters and camera**: an emitter's height is measured from the drawn ground (and kept 5 cm above its column's ground cells). The walker's eye stays 1.7 m above the drawn surface and its body collides with houses and trunks only, at knee and chest height above the ground; the orbit eye stays 0.3 m above it; double-clicking the yard moves the source to where the view ray meets the surface.

Limits: the ground is a staircase of whole cells, ⅓ m steps on the default grid (no cut cells), which adds form drag to a drainage flow; profiles vary along x only; changing the profile or rise re-places the yard and restarts the run. Spray that lands on steep steps can cool the air below the wet-bulb temperature. The hose aimed at the house on the hill peaks at 18.9 K below ambient (16.6 K at 20 s), against about 15 K for the wet-bulb limit, which the vertical hose on flat ground reaches. The same spray on flat ground peaks at 15.9 K. Not yet explained. A likely cause: buried ground cells hold ambient T and q (they have no fluid neighbour to copy from), and drops next to a step sample them, so they keep evaporating.

#### Surface energy balance (sun-heated ground)

A thin ground skin per floor column (slice) or floor cell (volume), with its temperature T_s in the `wet` buffer:

```
C dT_s/dt = SW − LW − H − G − L_v E
SW = (1 − α) (S cos i · τ + f_dif · S · sin e)
LW = ε σ (T_s⁴ − (T_amb − ΔT_sky)⁴)
H  = (h_free + h_forced |u|) (T_s − T_air)
G  = λ (T_s − T_amb)
E  = ρ v_e w (q_sat(T_s) − q_air)⁺
```

with α = 0.23, f_dif = 0.15, ε = 0.95, ΔT_sky = 18 K, h_free = 5.7 W/(m²·K), h_forced = 3.8 W/(m²·K) per m/s, λ = 10 W/(m²·K), C = 4000 J/(m²·K) and v_e = 5 mm/s (`SEB_*` in `common.wgsl`). S is the **Direct sun** slider (850 W/m²), i the angle between the sun and the ground's normal (terrain tilts it), e the sun's elevation, w the ground's wetness. The beam's transmittance τ is computed on the CPU while the term is on, whenever the sun, the canopy or the mask changes, by marching from each ground cell toward the sun: 0 behind a house or trunk, `exp(−G ∫ LAD ds)` through foliage. Houses and crowns therefore cast real cold shadows. Terrain shades and tilts the ground by the smooth profile its cells approximate, not by the staircase, so a uniform slope is lit uniformly.

`surface_energy` steps T_s semi-implicitly (LW linearized about T_s; H and G implicit), so it is stable at any dt, and heats the air cell above by `H · dt / (ρ c_p Δy)`. In the volume, the wet ground's evaporation E also moistens that cell, in place of the wet-ground rule (which takes the same 5 mm/s transfer at the air's temperature and cools the air instead of the skin); in the slice, drops already vaporize on impact, so wet ground only cools the skin. The skin starts in equilibrium with its sunlight (the afternoon has been going for hours): with the sun 35° from the zenith, an open dry lawn on a 30 °C day sits near 53 °C while full shade sits just below the air (29 °C), so the sunlit lawn drives thermals the cold outflow has to push through. Not modelled by the skin alone: water stored in the ground (the wetness is a visual 0–1 that decays in seconds) and heat conduction below one skin layer; the [soil column](#soil-column-water-and-heat-under-the-skin) adds both. Not modelled at all: transpiration, clouds.

#### Soil column (water and heat under the skin)

With **Soil column** on (under *Sun-heated ground*, which it needs), every floor column (slice) or floor cell (volume) gets a one-dimensional column of loam under its skin: a store of **surface water** P (kg/m², the grass film and puddles) and **4 layers** 1, 3, 9 and 27 cm thick (40 cm in all; Δz_i = 1 cm · 3^i), each with a volumetric water content θ_i (m³/m³) and a temperature T_i. Drops that land soak in instead of vaporizing (slice) or only wetting a 0–1 heuristic (volume), and the ground evaporates the water later with the skin's energy, so wet ground cools by evaporation, dries out and warms back up on the time scales of real soil. Off by default: existing states, links and presets run as before. The **Soil moisture** slider sets the starting θ of every layer as a share of saturation (30 %: θ = 0.135, below the wilting point, so dry ground does not evaporate).

Closures (loam: Clapp & Hornberger 1978; Green–Ampt suction from Rawls et al. 1983; `SOIL_*` in `common.wgsl`):

```
K(θ) = K_s (θ/θ_s)^(2b+3)                    hydraulic conductivity
D(θ) = b K_s ψ_s / θ_s · (θ/θ_s)^(b+2)        hydraulic diffusivity
β(θ) = clamp((θ − θ_wp) / (θ_fc − θ_wp), 0, 1) evaporation efficiency of the top layer
f(θ₁) = K_s (1 + ψ_f (1 − θ₁/θ_s) / (Δz₁/2))   infiltration capacity
λ(θ) = λ_dry + (λ_sat − λ_dry) θ/θ_s          thermal conductivity
C_v(θ) = C_dry + ρ_w c_w θ                    volumetric heat capacity
```

with θ_s = 0.45, θ_fc = 0.31, θ_wp = 0.15, b = 5.4, ψ_s = 0.48 m, K_s = 7 µm/s, ψ_f = 9 cm, λ_dry = 0.25 and λ_sat = 1.6 W/(m·K), C_dry = 1.2 MJ/(m³·K), c_w = 4180 J/(kg·K); grass holds P_ret = 0.5 kg/m² before any infiltrates, and P_max = 2 kg/m² before the rest runs off.

One step of `soil_column` per floor slot and substep, in this order (CPU twin `soilStep` in `src/physics/soil.ts`, reference `soil_step` in `ref/wind_ref.cpp`):

1. **Rain.** The water `deposit_rain` gathered for the slot this substep (fixed point, `SCALE_RAIN`) joins P and mixes into the skin at the air cell's temperature: T_s ← (C_s T_s + c_w R T_air) / (C_s + c_w R), C_s = C + c_w P.
2. **Evaporation**, at the mixed skin temperature: open water first, then β(θ₁) of the remaining demand from the top layer, never more than the air cell can take:
   `E_pot = ρ v_e (q_sat(T_s) − q_air)⁺`, `cap = ρ Δy (q_sat(T_air) − q_air)⁺`, `E_P = min(E_pot dt, P, cap)`, `E_θ = min(β(θ₁)(E_pot dt − E_P), ρ_w θ₁ Δz₁, cap − E_P)`.
3. **Infiltration** of the surface water beyond P_ret into the top layer: `I = min((P − P_ret)⁺, ρ_w f(θ₁) dt, ρ_w (θ_s − θ₁) Δz₁)`.
4. **Runoff** of the surface water beyond P_max (it leaves the domain; there is no lateral routing).
5. **Between layers**, top down: gravity drainage ρ_w K(θ_upper) dt plus capillary diffusion ρ_w (θ_upper − θ_lower) · min(D dt / Δz_c, Δz_u Δz_l / (Δz_u + Δz_l)) (the second bound stops it at equal θ), limited by what the source holds and the room in the destination: `m = min(down, max(−up, gravity + diffusion))`.
6. **Free drainage** out of the bottom layer, min(ρ_w K(θ₄) dt, what it holds), lost to deeper ground.
7. **Heat**: one backward-Euler step for T_s and T_1 … T_4 together (tridiagonal, Thomas algorithm, solved for the increments so f32 keeps them):
   `C_s dT_s/dt = SW − LW − H − G₀₁ − L_v E` (LW linearized about the mixed T_s; H, G implicit) and `C_v,i Δz_i dT_i/dt = G_{i−1,i} − G_{i,i+1}`, `G₀₁ = λ(θ₁)/(Δz₁/2) · (T_s − T₁)`, `G_{i,i+1} = (T_i − T_{i+1}) / (Δz_i/2λ_i + Δz_{i+1}/2λ_{i+1})`; no flux through the bottom.

Every transfer is bounded by its source and its destination, so θ stays in [0, θ_s] and P in [0, P_max] at any dt, and water carries its sensible heat c_w T wherever it moves. The water budget closes exactly (ΔP + Σ ρ_w Δθ_i Δz_i = R − E dt − runoff − drainage) and so does the energy budget (the change of (C + c_w P) T_s + Σ C_v,i Δz_i T_i equals the heat the water carried in and out plus dt (SW − LW − H − L_v E)); `test/physics/soil.test.ts` checks both on random columns at dt from 1/480 s to an hour. The air cell above receives H (`H dt / (ρ c_p Δy)`) and the evaporated water (`E dt / (ρ Δy)`, never past saturation); the latent heat is taken from the skin. In both apps the drops' water now enters the soil: the slice's ground impact keeps its splash and wetness but deposits no vapor or cooling; a wall strike sends the share that runs down (`WALL_DRAIN`) to the soil at the foot of the wall and vaporizes the rest on the wall as before; the volume's ground and wall run-down wetting deposit the drop's mass. The ground's wetness slot shows `max(P / P_ret, (θ₁ − θ_fc)/(θ_s − θ_fc))`, clamped to 1.

The column starts at rest: every layer at the starting θ, no surface water, the skin in equilibrium with its sunlight at β(θ₁) (`SW − LW − (h_free + λ)(T_s − T_amb) − L_v ρ v_e β (q_sat(T_s) − q_amb)⁺ = 0`), the top layer taking the heat the skin-only model sends into the ground, and deeper layers relaxing to T_amb with the damping depth √(2κ/ω) of the daily wave, so the skin's first steps do not move it. In *Sprinkler on dry soil* (32 °C air, 20 % RH), the sunlit ground starts near 54 °C dry (30 % sat.) and 35 °C saturated.

Storage: 9 more f32 per floor slot in `wet` (the planes after the skin; `acc_wet` is unchanged and its skin slots gather the water reaching each column). That is 9/ny of a float per cell, 162 KiB on the volume's default grid, allocated whether or not the column is on.

Assumptions and limits:

- One soil, loam, everywhere: no texture map, no roots or transpiration, no organic layer, no frozen ground.
- One-dimensional columns: no lateral flow below ground and no runoff routing on the surface; runoff and drainage below 40 cm leave the model. The bottom of the column is insulated.
- Rain arrives at the air cell's temperature; the drop's own temperature is not tracked. Water that lands on roofs and trunks is lost (no gutters), as before.
- The starting column is not a spun-up profile: changing the sun, **Soil moisture** or toggling the column rewrites it from the starting state (stored water included), like the skin.
- dt: every bound holds at any dt, but explicit gravity drainage is only accurate while K dt is small against a layer: at dt of minutes, a wet top layer can drain into the next in one step.
- f32: the heat step is solved for the increments, but adding an increment smaller than half of f32's resolution of the temperature itself (1–2·10⁻⁶ K between 20 and 60 °C) still rounds it away, every substep. At the default dt the deepest layer (27 cm, a time scale of days) changes by 2·10⁻⁷–10⁻⁶ K per substep, so on the GPU it mostly holds its starting temperature, and the 9 cm layer (10⁻⁶–10⁻⁵ K) resolves its faster changes only; the skin and the two upper layers carry the response over the minutes a run lasts. The water stores keep f32's 10⁻⁷ relative.
- The air reservoir is what the solver gives: the skin's evaporation is limited by the one cell above it, so a still, saturated surface layer stops evaporation until wind or relaxation renews it. The ground takes no dew: a skin below the dew point of the air above neither evaporates nor gains water. The slice has no condensation, so its spray plume can leave the ground layer supersaturated for seconds; the soil under it then stops drying until the plume relaxes.

Checks: the closures, the starting column and five steps through every branch are golden values (`ref/derive_goldens.py`, `ref/goldens.inc`) for the C++ reference, its WebAssembly build and the TypeScript twin; `test/physics/soil.test.ts` covers bounds, budgets, the starting state and the trends (dry ground never evaporates and stays hot; saturated ground drains, evaporates and stays more than 8 K cooler; a minute of hose soaks dry ground, cools it more than 10 K, and over the next hours the surface water evaporates, the top layer dries and the skin warms back up); `npm run check:gpu` runs the WGSL kernel against the twin in both apps, then the short slice runs (dry, saturated, sprinkler, recovery) and the volume hose run described under [GPU checks](#gpu-checks-npm-run-checkgpu).

### What is *not* modeled

- Clouds and the microphysics beyond collision–coalescence: condensational growth, breakup, ice; a size-dependent collision efficiency
- RANS closures, wall-damped or dynamic Smagorinsky, backscatter
- Transpiration and roots, lateral water flow below ground and runoff routing (the soil column is one-dimensional, one loam everywhere), cloud shading (the sky is always clear)
- Terrain in the yard volume, sloping (cut) cells instead of a staircase, moving obstacles
- A wind profile with height, gusts or turbulent inflow (the [ambient wind](#ambient-wind) is uniform and steady)
- Coriolis, large-scale weather forcing

---

## Yard volume (`volume.html`)

The slice above is 32 m × 8 m: its "radial" outflow is a left-right density current and the houses are a backdrop. `volume.html` is the yard you stand in: **the same solver with the extra `k` index**, the same hose, a first-person camera, sunlight on the mist, and the gust visibly moving grass, leaves, smoke and dust.

- **Solver**: the slice's solver (`src/solver/`, one WGSL source per stage), built for `DIM = 3` with the volume's policies (see [Solver architecture](#solver-architecture)): emit, droplet update, scatter, advect, buoyancy, boundaries, multigrid projection, all on the GPU in one command buffer per frame. `src/volume/step.ts` adds only the volume's emitter planning. Emitters are disks in the x–z plane spraying a cone (tilt + azimuth + half-angle), not infinite lines.
- **Scene from glTF, solids from the scene**: houses, the fence, trunks and posts come from `public/models/yard.glb` (built from the shared layout by `npm run build:yard`, editable in any glTF editor). `src/gltf/gltf.ts` is a ~400-line GLB/glTF 2.0 reader (positions, normals, indices, node transforms, `extras`), not a scene graph. Nodes tagged `extras.wind.solid` are voxelized into the solver's mask by a compute pass (`voxelize.wgsl`): closed meshes by a parity ray per (i, k) column, thin shells (fence boards) by a triangle–box test. `voxelizeCpu` is the same algorithm in TypeScript; the unit tests and `check:volume` compare the two cell by cell. Changing the grid re-voxelizes; nothing about a house is hand-coded any more.
- **Terrain** (*Terrain* and *Terrain rise* under the grid; flat by default): the slice's slope, hill and valley profiles along the yard, voxelized into the same mask as a staircase of whole cells, with the yard placed on them (see [Terrain](#terrain)).
- **Camera** (`src/volume/camera.ts`, `YardCamera`, unit-tested): *orbit* (drag orbits, right/shift-drag pans, wheel zooms) or *walk* (click the yard for pointer lock; mouse looks, `WASD`/arrows move, `Q`/`E` turn, `R`/`F` look up/down, `Shift` runs, `Esc` releases). Walking is a damped velocity at 1.6 m/s (4.2 running) with a 0.25 m body that slides along solid cells and stands on the drawn ground. A gamepad with the standard mapping works in both modes: left stick moves, right stick looks, triggers zoom, LB or L3 runs. The input mapping (`keyboardInput`, `gamepadInput`, dead zones) is pure and tested.
- **Lighting**: a sun at a set elevation and azimuth with a clear-sky model (`sunSky`: Kasten–Young air mass, Rayleigh-ish reddening), sky light, and two kinds of sun shadow. Houses, fence, trunks, crowns and leaves cast theirs through a **shadow map** (`src/volume/sunShadow.ts` fits its orthographic view to those casters, and to the crowns' sway in the ambient wind; `shadow_at` in `vol_scene.wgsl` filters it over 1, 4 or 9 bilinear compares by quality), so a surface gets the edge of the thing that shades it. Mist, drops, haze and the terrain shade through a low-resolution **sun transmittance volume** (compute, half the mist resolution); its first channel, which the mist march reads, still holds the solids too, its third leaves them out for the surfaces the shadow map covers, and its fourth holds the crowns alone, for the shadow of one that a gust carries off the map. The lawn, siding, roofs, bark and fence are procedural in the shader, each detail fading to its mean where it is finer than a pixel. Wet ground darkens and glosses: its film lies on blades tilted every way, so the sun's reflection is a field of glints broken up at 3 cm, and where those are too small to see, the same spread of slopes widens the highlight instead.
- **Mist** (`yard_mist.wgsl`, `yard_sim.wgsl`): single-scattering raymarch over droplet extinction plus humidity haze. Droplets are splatted onto a mist grid finer than the solver's (×1, ×1.5 or ×2 by quality) as extinction (`Q_ext = 2`, σ = n·2πr²); haze follows Hänel's growth law σ₀(1 − RH)^−γ above ambient, so the cold saturated outflow is visible as a low veil. The droplet phase function is a two-lobe Henyey–Greenstein (0.88·HG(0.86) + 0.12·HG(−0.25)) plus a rainbow lobe near 138°: looking toward the sun through the spray is the bright forward glow of a real hose. The march runs at half resolution with 64 × 64 void-and-cluster **blue-noise** jitter rotated by the golden ratio each frame, is reprojected and blended into a history (neighbourhood clamp, α = 0.12), and is upsampled depth-aware onto the full-resolution frame. The thermal ramp of the first volume is still there (*View → temperature*).
- **HDR**: everything renders into an `rgba16float` target. The canvas is `rgba16float` with `toneMapping: { mode: 'extended' }` where the browser supports it (checked with `getConfiguration()`; elsewhere it falls back to `standard`). Bloom is a mip chain (13-tap down, tent up) above a soft threshold, so only sunlit spray and the sun blooms. The output pass tonemaps with AgX (default), ACES or a plain clamp; on an HDR display the highlights above 1.0 extend into the display's headroom instead of being clipped. SDR output is dithered with the same blue noise.
- **Culling** (`yard_cull.wgsl`): a compute pass tests every lattice site of the lawn, every leaf and every slot of the drop pool against the view (blades also against density, obstacles and the lawn's edge; drops also for being alive), and writes compact lists of the visible ones with their draw arguments, for `drawIndirect`. The lists keep the items' order (bit mask → prefix sum → compaction, not an atomic append), so blending and depth ties, and with them a replay's frames, stay identical. Instances start at 0, which needs no optional feature. The sky is drawn last, at the far plane, only where nothing covers it.
- **Anti-aliasing**: the opaque pass draws 4 samples per pixel at *medium* and *high*, and `fs_resolve` makes one of them, averaged as the tonemapper will show them, with the nearest sample's depth for the mist march. Leaves and crown edges compute which samples they cover (`sample_mask`) instead of discarding whole pixels. The 4-sample colour is `rg11b10ufloat` where the adapter can render to it (`rg11b10ufloat-renderable`, 66 MB with depth at 1080p) and `rgba16float` elsewhere (99 MB). *low* draws one sample. See [why MSAA and not TAA](#anti-aliasing-msaa-or-taa).
- **Grass and foliage** (`grass_update`, `vs_grass`, `vs_leaves`): blades are generated on the GPU on a world-space lattice around the camera (no vertex buffer), thinned with distance. A blade whose curve would move by less than about a pixel (`bladeErrorPx`; it grows with the wind) is one triangle instead of five, and one thinner than a sample is drawn at that width and faded toward the lawn's colour by what it gained, so far grass blends in instead of sparkling. Each 2 × 2 blade tile is a spring–damper (ω = 9 rad/s, ζ = 0.22) driven by the velocity texture at blade height, so the front flattens the lawn as it passes and the grass springs back after it. Tree crowns sway from the wind loading on trunk and crown (as before), and each leaf card flutters with the local wind speed sampled from the same texture.
- **Wind made visible**: thousands of 3D tracers advected by the GPU velocity (RK2), drawn as streaks along their motion and coloured by speed, respawned preferentially where the air moves; and optional **dust**: dry ground cells loft particles where the near-ground wind exceeds a threshold u_t (rate ∝ ((u − u_t)/u_t)³, fully suppressed where the spray has wet the ground). The default u_t = 0.3 m/s is far below real lift-off (several m/s) so that a hose's gentle front shows; *View → dust lift-off wind* raises it. Dust settles at 4 cm/s and is splatted into the mist grid as its own extinction, so the march lights and shadows it with the same sun volume: on a dry lawn the outflow front is a visible brown edge.
- **Side view**: the strip under the yard is the z slice through the hose, drawn with the slice app's temperature (or speed) ramp and hatched solids, so the latent-heat on/off comparison still has its picture.
- **GPU budget**: the *GPU budget (per frame)* panel shows each pass group's time from timestamp queries (solver, wind/grass/particles, mist splat + sun volume, culling, shadow map, opaque geometry, multisample resolve, volume march + temporal, post) against the 16.7 ms of 60 fps. *Light → quality* (low / medium / high) sets the mist resolution, march steps, blade density and detail, leaf, tracer and dust counts, bloom levels, samples per pixel and the shadow map (`QUALITY` in `src/volume/yardUniform.ts`):

| Quality | Samples per pixel | Shadow map | Compares per lookup | Blade curve lost, at most |
|---|---:|---:|---:|---:|
| low | 1 | 1024² | 1 | 2 px |
| medium | 4 | 2048² | 4 | 1 px |
| high | 4 | 3072² | 9 | 0.5 px |

Pass order per frame: solver substeps → bake buffers into 3D textures (velocity + ΔT, RH + solid + wetness) → tree sway, grass springs, particles → splat droplets/dust → resolve mist → sun transmittance → cull blades, leaves and droplets → sun shadow map → opaque pass (meshes, crown cores, leaves, grass, ground, sky) → resolve its samples → mist march → temporal → composite, droplets and tracers over it → bloom → tonemap/output. Shared state lives in one uniform (`YardU`, 736 B), whose byte layout is checked against the WGSL struct by `test/volume/yardUniform.test.ts`.

### Anti-aliasing: MSAA or TAA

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

### Grid budget and buffer sizes

The budget is about 10⁵ cells over 32 m × 8 m × 16 m (x along the yard, y up, z across). Taken literally, the suggested 256 × 48 × 8 gives 125 mm × 167 mm × **2 m** cells: eight cells for the whole 16 m depth, which cannot carry a front in +z. The default keeps the cell count and uses cubes. The literal slab is still offered, and every kernel takes per-axis spacing.

| Grid | Cells | Spacing | All buffers | Largest storage buffer |
|---|---:|---|---:|---|
| **96 × 24 × 48** (default) | 110,592 | ⅓ m cubes | 31.6 MiB | droplets 6.10 MiB |
| 128 × 32 × 64 | 262,144 | ¼ m cubes | 57.0 MiB | pressure graph 8.00 MiB |
| 256 × 48 × 8 | 98,304 | 125 × 167 × 2000 mm | 29.4 MiB | droplets 6.10 MiB |

`volumeBufferTable` (`src/volume/grid.ts`) lists the byte size of every buffer for a grid. `main.ts` checks it against the adapter's `maxStorageBufferBindingSize` and `maxBufferSize` **before** creating the device or any buffer, requests exactly the limits it uses (8 storage buffers per stage, as the slice), and re-checks it on every grid change. The panel shows the table under *GPU buffers*. Per cell: velocity 16 B (`vec4f`), T, q 4 B each, the solid mask and leaf area density 4 B each (plus sunlight and ground row per floor cell), canopy water 4 B in `wet` and `accWet` each (plus, per floor cell, wetness and the skin in both and the soil column's 9 values in `wet`), eddy viscosity and |ω| 8 B, a coalescence slot 8 B, scatter accumulators 8 + 12 B, pressure graph 32 B. The droplet cap stays at 200,000 (32 B each, plus a 4 B coalescence partner). The extended-physics buffers cost 3.9 MiB on the default grid and are allocated whether or not a term is on, so toggling one never reallocates.

### Where the volume differs from the slice, and why

Each item below was found by running the volume; the slice kept its behaviour. Both apps run the same WGSL, so each difference is a named setting of the solver variant (`src/solver/variant.ts`), compiled into the stage as a constant: a fix to a stage reaches both apps, and a deliberate difference is visible here and in one table in code.

| | Slice | Volume | Variant setting | Why |
|---|---|---|---|---|
| Projection | Exact GᵀG for the centred collocated gradient | Approximate projection: compact 7-point face Laplacian, cell velocities corrected by averaged face gradients | `projection: 'centred' \| 'face'` (entry points `divergence_*` / `project_*` in `pressure.wgsl`) | GᵀG splits the grid into independent parity subgrids (8 in 3D), each conserving its own mass. In 3D the ground outflow in row 0 came back through rows 2, 4, 6. |
| Multigrid | 3 levels, parity-preserving aggregates, ω = ⅔, 2 + 2 sweeps | Up to 4 levels of 2 × 2 × 2 aggregates (Galerkin), ω = 6/7, 4 + 4 sweeps, 1.8× coarse correction, p warm-started across substeps | `multigrid` → `MG_OMEGA`, `MG_OVERCORRECT`, `MG_STRIDE` | Aggregation is stable but slow on the 7-point stencil. These settings reach ~0.2 residual after one substep and < 0.01 after three on the default grid (`test/volume/pressure.test.ts`). |
| Buoyancy | Cell's own T_v | T_v weighted ¼ ½ ¼ in y | `buoyancyYSpread` → `BUOYANCY_Y_SPREAD` | With the centred gradient, p(j−1) − p(j+1) integrates the buoyancy over [y(j−1), y(j+1)]. Unweighted, the floor row's cold air never reaches the pressure. |
| T/q relaxation | In `buoyancy` | In `advect` | `relaxInAdvect` → `RELAX_IN_ADVECT` | The y-spread buoyancy reads its neighbours' T/q, so nothing may write them in that pass. |
| Advected T/q | Renormalized fluid weights (even split when only ~zero-weight corners are fluid) | Weighted mean of the fluid corners | `advectFluidMean` → `ADVECT_FLUID_MEAN` | Each app keeps the rule it was tuned with; neither reads T/q out of a solid. |
| Open edges | Side cells copy the next cell in along their axis; the top copies the row below | Copy the nearest cell on no edge | `edgeNearestInterior` → `EDGE_NEAREST_INTERIOR` | The copy source must be a cell no thread rewrites in the same pass. In 3D the next cell in from an x side can still be on a z side; the nearest cell on no edge never is. |
| Ground / wall impact | Whole drop to vapor + 12 % of its latent heat, splash `0.22 v` per drop | Impact only wets the ground (splash scaled by drop mass / cell air mass); wet ground evaporates at 5 mm/s × wetness × saturation deficit | `splashVaporizes` → `SPLASH_VAPORIZES` (`apply_wet` / `apply_wet_evaporate`) | A volume hose lands thousands of drops per second on a few cells: the slice's rule cooled the ground 24 K (below wet-bulb) and the unscaled splash fed a 40 m/s ground jet. With the [soil column](#soil-column-water-and-heat-under-the-skin) on, both apps send the water into the soil instead, and it evaporates from there. |
| Water flow | Drops per second per metre of depth | Parcels: each computational drop carries `dropsPerParcel` real drops | `drop_mult` in `dim2.wgsl` (1) / `dim3.wgsl` | A point source spreads its outflow over a circle; it needs ~220 g/s (13 L/min, a hose on full) for a gust the slice gets from a line source. Parcels give that flow inside the same 200,000-drop cap. |

### Checking it

```bash
npm test                           # CPU: operator = −D_f G_f, Galerkin levels, V-cycle settings, voxelizer, terrain, glTF, camera, uniform layout (runs in CI)
npm run check:volume -- --shots shots                 # headless Chromium + WebGPU acceptance run (local)
npm run check:volume -- --shots shots --before main   # …plus before | after images against another revision
npm run check:volume -- --only terrain                # only the terrain checks (or --only flat)
npm run bench:yard -- --before main                   # GPU time of each pass, against another revision (needs a real GPU)
```

`check:volume` starts a Vite server, opens `volume.html?harness` (offscreen rendering, no frame loop, `window.__wmVolume` API), checks that the glTF colliders are in the mask and that the GPU voxelization equals the CPU reference, runs each experiment for 20 s of sim time, and probes the GPU fields every 2 s. The terrain group (below) adds the geometry checks of every profile and two experiments on non-flat ground. The physics runs draw only the side view; the shots render the full lit yard, paused, at the end of each experiment (orbit view), plus a first-person shot from beside the hose toward the sun and a wind shot (tracers and dust, no mist). `--before REV` checks out `REV` in a temporary git worktree, serves it on its own Vite server, runs the same presets for the same sim time with that revision's harness, takes the same flat-ground shots (camera, layers, warm-up), and writes `compare-<shot>.png` (before | after). `--quality low|medium|high` picks the render tier for the shots. On a machine without a GPU it uses SwiftShader (`--use-webgpu-adapter=swiftshader`). Set `PLAYWRIGHT_MODULE=/path/to/playwright/index.mjs` if Playwright is installed globally. `--dt 0.0167` doubles the substep for a faster software run.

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
| ![Yard volume, latent heat on: lit spray, tracer streaks spreading along the lawn to the hero tree](public/gallery/volume-latent-on.jpg) | ![Yard volume, latent heat off: the same spray, tracers only in a column over the hose](public/gallery/volume-latent-off.jpg) |
| **First person, beside the hose, toward the sun** | **Wind only: tracers and dust** |
| ![First person: the spray column, the sun with bloom, outflow streaks across the lawn](public/gallery/volume-first-person.jpg) | ![Tracers spreading from the hose and a dust veil lifted from the dry lawn past the wet patch](public/gallery/volume-wind.jpg) |

**Terrain** (`--only terrain`, SwiftShader, default grid, `--dt 0.0167`, 20 s per experiment): **35 / 35 checks pass** (32 terrain checks plus the 3 shared mask and buffer checks).

| Done when | Measured |
|---|---|
| CPU and GPU voxelization match cell for cell on representative grids and slopes | 24 cases: the yard, coarse, fine and slab grids × slope 2 m / 3 m, hill 2.5 m / 0.75 m, valley 1.5 m / 3 m, with the yard placed on each: 0 of 3,022,848 cells differ. Every column's top ground cell is within half a cell of its height (worst 0.167 m on the default grid, whose half cell is 0.167 m) |
| Rendered ground, mask, solver and table agree | Slope, hill and valley on the default grid: the live mask equals the placed colliders plus the CPU ground (0 cells differ); the solver's first air row matches the staircase in all 4,608 columns; the drawn surface, read back from the depth buffer at 384 points (380–381 visible from above), is within 0.38–0.52 cm of the height table |
| Camera collision | The walker crosses the slope, hill and valley along a clear lane with its eye 1.7000 m above the drawn ground; walking uphill into the house on the hill stops at x = 8.08 m, against its wall (centre 8.96 m) |
| Flow on non-flat ground | Hose halfway up the 2 m slope: the cold outflow reaches 6.3 m downhill and 4.3 m uphill by t = 20 s (±z 6.3 / 5.7 m), with the ground 14.8 K below ambient. Hose aimed at the house on the hill: 16.6 K below ambient at 20 s (peak 18.9 K), below the wet-bulb limit (see the limits under [Terrain](#terrain)) |
| Solids and the ground | In both runs (the slope hose, and a hose aimed at the house on the hill): |u| = 0 in every solid cell (13,824 / 12,000 of them ground) and 0 into every ground or solid face; face divergence ≤ 0.21 /s |
| Spray on non-flat ground | No live parcel inside the ground or a solid (of up to 125,130 / 73,715); the spray wets 221 / 159 ground columns, the farthest 2.9 / 4.7 m from the source |

| Slope: hose halfway up (the side view: the cold pool drains downhill, left) |
|---|
| ![The yard on a 2 m slope: the spray, wet lawn, and in the side view the cold outflow running farther down the staircase than up it](public/gallery/volume-slope-hose.jpg) |

Before | after culling, the shadow map and MSAA (`check:volume --before b4f4e04`, same preset, same sim time), from the orbit camera and in first person:

![Orbit. Before: a white disc on the wet lawn, dark balls in the tree crowns, blurred shadows. After: none of the disc or the balls, and shadows shaped like the trees and houses that cast them](public/gallery/compare-volume-latent-on.jpg)

![First person. Before: jagged edges on the leaves and the roof. After: clean edges, and the eaves cast a sharp shadow on the wall](public/gallery/compare-volume-first-person.jpg)

Known limits: the outflow is about one cell deep (⅓ m) at the tree, so it loads the trunk and lower branches, not the crown (the crown sway has a visual gain, as the slice's tree does). The mist is single scattering only: a dense spray core is darker than real multiple scattering would make it. Tracers show the wind of the last solver step; they do not feed back into it. Wall wetness is not ported.

## Solver architecture

Both apps run **one solver**: the same WGSL per stage and the same substep, recorded by the same code. They differ in grid dimension, in which dimension layer their shaders are compiled with, and in the variant settings listed in the table above.

**Shaders.** Every solver stage (`droplets`, `apply_scatter`, `advect`, `buoyancy`, `pressure`) is one source, compiled once per variant from

```
generated prelude   DIM, workgroup size, MAX_EMITTERS, the variant's policy constants (src/solver/variant.ts)
common.wgsl         physical constants, q_sat, virtual temperature, RNG
dim2.wgsl|dim3.wgsl the only per-dimension code: VecN aliases, Params / Droplet / Emitter layouts, emitter geometry
grid.wgsl           indexing and interpolation written once over VecN and 2^DIM corners
solver.wgsl         the Params uniform and grid helpers every stage shares
<stage>.wgsl
```

A policy is a `const bool` in the prelude, so `if (BUOYANCY_Y_SPREAD) { … }` costs nothing at run time; where the two apps used different arithmetic (the slice's nested `mix` interpolation, the volume's trilinear weights), the generic code keeps each dimension's order, so the refactor left both apps bit-identical (`npm run parity`). `src/shaders/modules.ts` lists every module and is what `check:wgsl` validates.

**Pass graph.** Each stage is a `ComputePass { module, entry, bindings, dispatch }` (`src/solver/graph.ts`). `bindings` reads a *view* (one half of the vel/T/q ping-pong, one multigrid level), and the scheduler keeps one bind group per (pass, view), built when the buffers change, so nothing is allocated per frame. `src/solver/solver.ts` defines the substep (emit → air_inject → update → [coalescence] → [evaporation budget] → apply → wetness → [canopy] → [surface energy] → [eddy viscosity] → advect → buoyancy → boundaries → divergence → V-cycles → project; a bracketed pass is recorded only while its extended-physics term is on, the budget while the [instruments](#measure-compare-export) are attached) and the per-frame upload ring; `src/sim/step.ts` and `src/volume/step.ts` keep only their emitter planning (and the slice's tracers).

**Shared parameters.** `src/physics/params.ts` is one schema (label, unit, range, step, default, format) for the parameters both apps share: ambient T and RH, latent heat, obstacles, dt, substeps, pressure cycles, relaxation and damping, and the extended-physics toggles and coefficients (both apps build their **Extended physics** panel from it, `src/ui/physicsExtras.ts`). It provides both apps' defaults (the volume's day is hotter and drier), the sliders' ranges and labels, the decode and clamping of saved states and share links, the shared part of both `Params` uniforms, and the C++ reference's scenario (`check:ref`).

### Simulation speed and display

One simulation frame is `dt × substeps` (1/60 s by default), on every machine. `FrameClock` (`src/gpu/frameClock.ts`) turns the time between two display refreshes into a number of simulation frames, so a 144 Hz display skips some refreshes, a 30 Hz one runs two frames per refresh, and both simulate one second per second. Each simulation frame is recorded into its own command buffer and submitted before the next one, so its uniforms, bursts, recorder entry and instrument sample belong to it alone. When frames take longer than 1/24 s the rest of the time is dropped instead of caught up, and the panel says how fast the sim runs and that the GPU cannot keep up.

- **Speed** (¼×, ½×, 1×, 2×) changes how many simulation frames run per second, not what is in them. **Step** pauses and advances exactly one.
- **Pause** holds everything that moves, including the sway of the grass and trees; the view still follows the camera and the overlay settings.
- **Resolution**: the canvas has one pixel per device pixel, up to 2.5 per CSS pixel. *Auto* draws at 100, 85, 70, 60 or 50 % of that: it lowers the share while the GPU needs more than 15 ms per displayed frame and the passes that depend on the pixel count are a real part of that, and raises it again when the sharper size would fit with a margin (`src/gpu/renderScale.ts`). Without `timestamp-query` it goes by the time between frames. A fixed share turns that off. The grid, the drop pool and every simulated value are the same at any resolution.

**GPU lifecycle.** `src/gpu/app.ts` (`GpuApp`) owns what both pages used to repeat: adapter and device with the limits the app needs, canvas configuration and resize, `uncapturederror` routing, timestamp-query profiling (the HUD's GPU time per span) and the frame loop, paused while the tab is hidden. The loop never has more than a few displayed frames waiting on the GPU. **A lost device is recovered without a reload**: the app requests a new device and rebuilds every GPU resource from the current parameters (simulation restarts from t = 0), retrying with backoff. If the device is lost three times within 30 s it stops and the panel offers *Retry*; a validation error stops the loop and offers *Restart GPU*. The harness APIs expose `loseDevice()` to test this.

## Configuration gallery

Schematic previews below — load the matching preset in-app for the full interactive sim. Replace these SVGs with screenshots or GIFs from your own runs via **Share → Copy link** or **Export JSON**.

| Preset | What to watch | Schematic |
|---|---|---|
| **Strong vertical hose (left)** | Tight cold column, radial floor gust, grass bend | ![Vertical hose](public/gallery/downdraft-column.svg) |
| **Latent heat OFF** | Same spray, but warm updraft — no evaporative cooling | ![Latent off](public/gallery/latent-off-updraft.svg) |
| **100 ft tree shake** | Left fence hose; outflow travels ~90+ ft to hero tree | ![Tree shake](public/gallery/tree-shake.svg) |
| **Spray into the left house** | Wet wall, gust shed along the wall and floor, nothing moving inside the house | — |
| **Twin hoses** | Two columns; gusts collide and swirl near center | ![Dual hose](public/gallery/dual-hose.svg) |
| **Water + air sources** | Evaporative downdraft plus momentum-only air steering | ![Water + air](public/gallery/water-plus-air.svg) |
| **Low humidity / high temp** | Hot dry air → maximum evaporative cooling | ![Dry hot](public/gallery/dry-hot.svg) |
| **LES outflow front** | Smagorinsky eddy viscosity: warm air mixed into the cold core, less eddy energy (toggle it to compare) | — |
| **Vorticity confinement** | Non-physical: livelier small eddies; compare with the LES preset | — |
| **Drop-size sorting** | Rosin–Rammler spray in a crosswind: big drops fall near the nozzle, small ones drift | — |
| **Collision–coalescence** | Dense log-normal mist: drops merge and rain out sooner | — |
| **Spray into the canopy** | Foliage catches the spray and slows the jet; wet leaves keep cooling the crown | — |
| **Katabatic drain** | Spray at the top of a 2 m slope: the cold pool drains downhill | — |
| **Sunny afternoon** | Sun-heated lawn, cool shadows under trees and houses; the outflow pushes through thermals | — |

**Reproducibility:** use **Share → Copy link** to encode the full state in the URL hash (`#s=…`), or **Export JSON** for offline archives.

---

## Legacy prototype vs current sim

Both apps share the same **backyard layout** (`src/render/sceneData.ts`) — tree positions, houses, clouds, and emitter fractions align across the 32 m yard. The playground imports a bundled `scene-shared.js` built from the same TypeScript sources as the physics sim layers.

| | **Physics sim** (`index.html`) | **Art playground** (`prototype.html`) |
|---|---|---|
| **Engine** | GPU compute shaders (WGSL), coupled fields | 2D canvas CPU particles + analytic wind |
| **Physics** | d² evaporation, latent heat, virtual-T buoyancy, pressure solve | Stylized wind blobs, no thermodynamics |
| **Scene** | **Stylized view** toggle composites painterly sky/grass/trees on the sim | Full artistic canvas (always stylized) |
| **Emitters** | Up to 8 water + air sources, precise X/Y, shareable JSON/URL | Draggable water/wind jets, pulse, quick presets |
| **Best for** | Reproducible experiments, field overlays, science demos | Fast composition, artistic exploration, teaching |

### How they complement each other

1. **Playground first** — drag emitters, tune power/angle, watch grass and trees react instantly. No GPU required.
2. **Physics sim second** — toggle **Stylized view** for the same painterly look, but driven by real velocity fields. Use temperature/humidity overlays to see *why* the trees sway.
3. **Share arrangements** — copy emitter positions from the physics sim (Share panel). Layout fractions in presets match both apps.

The playground remains at [`/prototype.html`](public/prototype.html). Shared drawing utilities live in `src/render/sceneCanvas.ts` and `src/render/sceneData.ts`; the playground loads `./scene-shared.js`. That file is a build output, never committed: the `sceneShared()` plugin in `tools/sceneSharedPlugin.ts` bundles `src/render/sceneShared.ts` in memory, serves it from the dev server and emits it into `dist/` on `vite build`.

**Migration path:** concepts from the prototype (emitter placement, backyard scene, tree shake demo) were reimplemented with real field data driving the environment layer.

---

## Features

- Two-way coupled **air / droplet / temperature** solver on GPU (WebGPU)
- **Latent heat toggle** — ON → downdraft + floor outflow; OFF → momentum-only updraft
- Field overlays: velocity, temperature, humidity; droplet points; velocity arrows; flow tracers
- Multiple emitters (water spray + pure air streams), canvas drag + numeric position controls
- Backyard environment: grass, trees, houses, clouds, ground mist, wet ground
- Presets, advanced solver controls, JSON export/import, URL hash sharing
- Stable-fluids pressure projection (collocated grid + multigrid)
- Solid houses and tree trunks: the gust goes over and around them, spray wets their walls (**Obstacles** toggle)
- **Measure & compare**: probes, cold-pool / front / budget diagnostics against density-current theory, live charts, scenario A/B on one GPU, CSV / PNG / WebM / VTK export, seeded deterministic replay links, Open-Meteo weather import
- **Quality tiers** chosen from the adapter's limits and a startup benchmark (phones and integrated GPUs get a smaller grid instead of an error), a compatibility-mode path for the slice, optional `shader-f16` multigrid
- **Touch and keyboard**: pointer-event emitter dragging, two-finger camera in the volume, keyboard control of emitters and every slider, colour-blind-safe palettes, reduced motion
- **Works offline** as an installable PWA

### Module layout (`src/`)

```
src/
  main.ts       slice app on GpuApp (scenarios A/B, frame recording, replay, UI wiring); sliceHarness.ts
  instruments/  GPU probes + diagnostics (layout, ring readback), CPU twin, derived diagnostics, series log
  analysis/     density-current and wet-bulb theory, series store + CSV, legacy VTK writer, Open-Meteo client
  tool/         uPlot charts, capture (PNG / WebM), diagnostics table, probe UI, weather form
  gpu/          GpuApp (device, canvas, device-loss recovery, errors, profiling, frame loop),
                frameClock (sim frames per refresh), renderScale (governor), canvasSize, loopControls,
                quality tiers (tiers, tierSettings, tierMenu), shader compilation, readback, status panel
  pwa.ts        offline service-worker registration (production builds only)
  solver/       the shared solver: variant (dimension + policies + prelude), pass graph, substep
  physics/      PhysicsParams schema shared by both apps
  sim/          slice: params, fields, solids, droplets, tracers, step (emitter planning), uniforms, presets,
                state (share codec v2), seed, replay (recorder / player)
  render/       overlays, webgpu, fieldDiagnostics, grass, trees, sceneData
  ui/           controls, dom, emitters (pointer + keyboard), presets, share, help, viewPrefs (palette,
                reduced motion, slider names)
  shaders/      WGSL (?raw imports); modules.ts lists every module; one source per solver stage,
                dim2/dim3 layers, grid + solver helpers; render, tracers, environment;
                palette (overlay ramps), yard_common/yard_bind (shared by the yard), yard_foliage (where
                blades, leaves and crown cores stand), yard_sim, yard_mist, yard_cull, vol_scene,
                yard_post, voxelize
  gltf/         minimal GLB/glTF 2.0 reader and writer (no scene graph, no dependencies)
  volume/       yard volume (volume.html): grid + buffer table, params/presets, yardScene (glTF
                asset → meshes + colliders), voxelize (GPU + CPU reference), terrain (ground height
                table, CPU ground mask, placing the yard on it), pressure hierarchy,
                fields, step, scene (renderer), yardUniform, sunShadow (the shadow map's view), blueNoise, camera, gestures (touch), probe,
                tool (measure panel), tiers, harness, main
test/          Vitest unit tests (CPU pressure checks, solver build, physics schema, GpuApp, frame clock,
               render scale, canvas size, params, state, presets, grid,
               camera + input, glTF, voxelizer, volume terrain, yard uniform layout, sun shadow map, blue noise, instruments layout + CPU twin,
               theory, series/CSV, VTK, weather, seeds and replay)
tools/         Vite plugin that builds scene-shared.js; yardAsset.ts (shared layout → yard.glb)
scripts/       CI checks: validate-wgsl.mjs (Naga), check-ref-parity.mjs;
               volume-acceptance.mjs, tool-acceptance.mjs, gpu-check.mjs, offline-check.mjs, parity.mjs
               (headless WebGPU runs), yard-bench.mjs (GPU time per pass, on a real GPU), build-yard-asset.mjs;
               type-checked via // @ts-check
ref/           C++ scalar reference + golden-value test (CMake)
index.html      app shell (slice); volume.html = yard volume
eslint.config.js  ESLint flat config (TypeScript + browser/Node globals)
vite.config.ts  Vite + Vitest config
public/         prototype.html (legacy), gallery/ (preset schematics), models/yard.glb (the yard asset),
                icons/ (app icons for the manifest)
```

### TypeScript quality

Everything TypeScript uses **`strict: true`** plus `noUncheckedIndexedAccess`, `noImplicitOverride`, `exactOptionalPropertyTypes` and `verbatimModuleSyntax` (`tsconfig.json`), ESLint with `@typescript-eslint` (`npm run lint`), and `npm run verify` (lint + typecheck + tests + build). Typed-array indexing in the CPU grid code asserts in-range access with `!`; tests read through the bounds-checked `at()` helper in `test/helpers.ts`. CI runs the same via `.github/workflows/ci.yml`.

### Deploying

`.github/workflows/pages.yml` publishes `dist/` to GitHub Pages on every push to `main` (enable **Settings → Pages → Source: GitHub Actions** once). The build uses relative asset URLs (`base: './'`), so the same `dist/` (service worker and manifest included, both scoped to their folder) also works from any static folder or sub-path.

| Area | Module(s) | Notes |
|---|---|---|
| Sim uniforms | `sim/simParamsUniform.ts`, `volume/uniforms.ts`, `physics/params.ts` | 64-byte `Params` layouts documented; match `dim2.wgsl` / `dim3.wgsl`; shared fields written by `writePhysicsUniform` |
| Render / tracer uniforms | `render/renderUniforms.ts`, `sim/tracerParamsUniform.ts`, `render/environment.ts` | Explicit offset tables and typed packers; tests compare them with the WGSL structs |
| WebGPU helpers | `render/webgpu.ts` | Pipelines, blend targets, readback buffers |
| Diagnostics | `render/fieldDiagnostics.ts` | GPU→CPU field scan for HUD stats |
| Stylized scene | `render/environment.ts`, `shaders/environment.wgsl` | Grass, trees, houses, clouds, mist, ground wetness drawn in WebGPU from the velocity buffer; no CPU readback |
| WGSL imports | `shaders/wgsl.ts` | `WgslSource` branded `?raw` strings |
| DOM | `ui/dom.ts` | `$` / `$input` / `$select` / … lookups that check the element type at run time (`findById` when it is optional); `createEl` |

**Policy:** no `any` in `src/`; `@ts-expect-error` only when `@webgpu/types` lags the runtime API (document the reason).

---

## Roadmap

See open issues: https://github.com/ford442/wind_manager/issues

The garden-hose downdraft observation remains the north star — making the invisible visible and playing with the forces that move the world.
