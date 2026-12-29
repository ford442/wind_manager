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
| `npm run lint` | ESLint on the whole repo: `src/`, `test/`, `tools/` (with typed rules: unhandled and misused promises, non-exhaustive switches) and `scripts/` |
| `npm run typecheck` | `tsc --noEmit` over `src/`, `test/`, `tools/`, `vite.config.ts` and `scripts/*.mjs` (`// @ts-check` + JSDoc) |
| `npm test` | Vitest unit tests (`test/`); `npm run test:watch` re-runs on change |
| `npm run verify` | Lint + typecheck + tests + production build (pre-push / CI) |
| `npm run check:wgsl` | Validate every concatenated shader module, as the production build ships it, with Naga (needs `naga`, see below) |
| `npm run check:ref` | Build and run the C++ scalar reference; check it still matches the shaders (needs `cmake` 3.21+ and a C++17 compiler) |
| `npm run check:ref:sanitize` | The same C++ test under AddressSanitizer and UndefinedBehaviorSanitizer (GCC or Clang) |
| `npm run build:ref-wasm` | Build the C++ reference to WebAssembly (needs [Emscripten](https://emscripten.org/): `emcmake` on the `PATH`); `npm test` then also runs the goldens against it |
| `npm run check:ref:wasm` | `build:ref-wasm`, the C++ test under Node, and the golden table in Vitest against the WASM build (fails if it is missing) |
| `npm run check:gpu` | GPU-executing checks in headless Chromium + WebGPU (SwiftShader without a GPU): quality tiers on emulated adapters, both apps step, slice preset goldens (needs Playwright; see [GPU checks](#gpu-checks-npm-run-checkgpu)) |
| `npm run check:scene` | Headless acceptance run of the scene editor in both apps: mouse, touch, keyboard, import, saving, GPU against CPU masks (needs Playwright; see [docs/scenes.md](docs/scenes.md#checking-it)) |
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

The CPU numerical checks of the pressure solvers live in the Vitest suite: `test/sim/pressure.test.ts` (operator `A = GᵀG`, Galerkin levels, wall constraints, V-cycle vs. the old 30-iteration Jacobi solve) and `test/volume/pressure.test.ts` (the yard volume's operator, levels and V-cycle settings, including the constants its variant compiles into `pressure.wgsl`). Beside them are tests for the shared solver build (`test/solver/`: variant preludes, the shader module manifest, the pass scheduler), the physics schema and the CPU twins of the extended physics (`test/physics/`), the C++ golden table run against those twins and, when built, the WebAssembly reference (`test/ref/goldens.test.ts`), the GPU app lifecycle and device-loss recovery (`test/gpu/app.test.ts`, against a fake device), that switching the slice's A/B off releases every buffer it created (`test/slice/`), `sim/params`, `sim/state` (JSON and URL-hash round trips), `sim/advanced` and `sim/presets` clamping, `volume/grid` buffer tables and `volume/camera` matrices.

`verify` never executes a shader or checks a physics constant, so CI also runs two checks that need no GPU. The GitHub Actions workflow (`.github/workflows/ci.yml`) runs `npm audit --audit-level=high` (fails the job), `verify` and `check:wgsl` in its `verify` job and `check:ref`, `check:ref:sanitize` and `check:ref:wasm` in its `ref` job (which also re-derives the golden table and fails if it differs from the committed one), on push and pull requests. Run all three before opening a PR that touches `src/shaders/`, `src/solver/`, `src/physics/`, or `ref/`, and a parity capture (below) before one that changes what the solver records.

Two more CI jobs execute shaders on a real WebGPU device, Chromium's SwiftShader (Vulkan on the CPU) in headless Playwright:

| Job | When | Runs | Artifact |
|---|---|---|---|
| `gpu` | push, pull requests, manual | `check:gpu` (tiers, both apps step, soil column, ambient wind, readout and colour ranges, slice goldens), `check:scene`, then `build` + `check:offline` | `gpu-check` (renders, amplified diffs, `results.json`) |
| `volume` | push to `main`, nightly, manual | `check:volume --dt 0.0167` (the yard's physics acceptance), as two jobs: `--only flat` (about 50–75 min on SwiftShader) and `--only terrain` (about 35–55 min) | `volume-shots-flat`, `volume-shots-terrain` (the lit-yard shots of each experiment) |

The nightly `volume` run is skipped when a push, nightly or manual CI run has already passed for the same commit; start the workflow by hand to run it again anyway.

#### Dependency advisories

`npm audit` reports 4 moderate advisories (December 2026), all one chain: `vite-plugin-pwa` → `workbox-build` → `glob` → `minimatch` ([GHSA-3g3m-2fjr-6pw4](https://github.com/advisories/GHSA-3g3m-2fjr-6pw4), [GHSA-g3hv-75wg-m249](https://github.com/advisories/GHSA-g3hv-75wg-m249), [GHSA-c859-jr93-m5j4](https://github.com/advisories/GHSA-c859-jr93-m5j4)). That code runs at build time, on this repository's own file patterns. The fix npm offers is a downgrade to `vite-plugin-pwa@1.1.0`, so do not run `npm audit fix --force`; wait for `workbox-build` to move to a fixed `glob` (Dependabot proposes the update). CI fails on high and critical advisories.

#### GPU checks (`npm run check:gpu`)

`scripts/gpu-check.mjs` starts the Vite dev server and drives both harness pages:

1. **Tiers.** A core adapter starts at *high* (the app as it was). `?gpu=mobile&bench=1` emulates a phone (WebGPU's minimum core limits, no `timestamp-query`): the slice starts at a reduced tier, never a `GpuLimitError`, and the startup benchmark steps it down when it is slow. `?gpu=compat` runs the slice on a compatibility-mode device; `?gpu=compat-min` (compatibility mode at its default limits, no storage buffers in vertex shaders) fails cleanly and names the limit. Every run that starts steps frames with finite fields (`--no-tiers` skips this section).
2. **Volume.** The yard starts at `?tier=low`, steps, and its probe is finite (`--no-volume` skips it).
3. **Soil column** (`--no-soil` skips it). The WGSL `soil_column` kernel of each app (the harnesses' `soilKernel`, `src/solver/soilKernel.ts`) runs once on six synthetic columns covering every branch, against the CPU twin (to 3 mK, 2·10⁻⁶ in θ, 10⁻⁵ kg/m²). Then short slice runs at the low tier: dry ground keeps its water and its sunlit equilibrium; saturated ground drains, moistens the air above and stays more than 10 K cooler; the *Sprinkler on dry soil* preset stores water and cools the skin where it lands; and with the sprinkler off and the air relaxed to where it can take water again (relaxation at its maximum, every drop landed), the surface water goes down and nothing is gained; and a volume hose aimed at the lawn stores water in the floor cells it hits. Every store stays in range and the fields finite.
4. **Ambient wind** (`--no-wind` skips it). Both apps at the low tier. Without emitters or solids, a 3 m/s wind stays uniform in every cell and T and q stay ambient. Past the houses and down a slope the fields stay finite, speeds and divergence bounded and the air ambient: the wind injects no heat or vapour. With a hose, the centre of the cold air moves downwind of the calm run's (the slice: west and east winds; the yard: west and north).
5. **Readout and colour ranges** (`--no-scales` skips it). Both apps at the low tier. The hover readout at four points must say what probes placed there record, and every overlay's automatic range, reduced on the GPU by its shader, must be the extent of that field computed from the raw field dump (in the yard, on both slice axes).
6. **Goldens.** Four slice presets (`default`, `house-spray`, `latent-off`, `water-plus-air`) at the low tier, drawn as the physics view after 60 frames, against `test/golden/slice-<preset>.png`. A pixel differs when a channel is off by more than 24; a preset fails when more than 0.5 % of pixels differ or the mean difference exceeds 1.5. The goldens are SwiftShader renders: on a real GPU expect differences, and `--update-goldens` writes that machine's renders instead. Options: `--out DIR`, `--frames N`, `--presets a,b`, `--threshold`, `--max-frac`, `--max-mean`.

#### Shader validation (`npm run check:wgsl`)

No `.wgsl` file is compiled on its own: every module is a list of parts joined with `\n`, e.g. a solver stage is `generated prelude + common + dim2|dim3 + grid + solver + <stage>.wgsl` (see [Solver architecture](#solver-architecture)). `src/shaders/modules.ts` is the one list of every module both apps compile; the apps compile `spec.parts`, and `scripts/validate-wgsl.mjs` loads that same TypeScript module through Vite's module runner and runs [Naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga) on exactly that text, mapping errors back to `file:line`. That is twenty-two modules: the six solver stages (the five below plus `coalesce`) and the instruments for **both** variants (slice and volume), the tracers, the environment, the slice renderer, and the yard's simulation, mist, scene, post and voxelization modules. It also fails if a `.wgsl` file is in no module, if a module declares an entry point it does not list (or the reverse), or if TypeScript names an `entry`/`entryPoint` that no module declares.

```bash
cargo install naga-cli --version 30.0.2 --locked   # once; or set NAGA=/path/to/naga
npm run check:wgsl
```

Naga is not Tint (Chrome's compiler), so a pass means "Naga accepts it", which also covers Firefox's WebGPU. Runtime `getCompilationInfo()` in `compileShaderModule` remains the check for the browser you actually run. One convention follows from this: **do not pass `ptr<storage, …>` or `ptr<uniform, …>` to functions.** That needs the WGSL `unrestricted_pointer_parameters` extension, which Naga has not implemented. Read the module-scope binding directly instead (see `sample_vel` in `tracers.wgsl` and `render.wgsl`).

#### C++ scalar reference (`npm run check:ref`)

The solver stays in WGSL on the GPU. `ref/` is not a second simulator: it restates only the closed-form scalars documented in [docs/physics.md](docs/physics.md), in one translation unit: `q_sat`, virtual temperature, one d² radius step and the mass it implies, the latent `ΔT`, and every closed-form term of the [extended physics](docs/physics.md#extended-physics) (Smagorinsky ν_t for a given strain, its stability limit, the vorticity-confinement force, the slice's terrain profiles, canopy drag and interception, wet-leaf evaporation, the drop-size quantiles and moments, the coalescence kernel and probability, and the ground skin's energy balance). The scenario is dry 30 °C air (20 % RH), the slice's cell and substep, and a 100 µm drop, with latent heat on and off.

The golden values live in one table, `ref/goldens.inc` (one `G(label, fn, want, rel_tol, args…)` line per case, 120 cases), generated by `ref/derive_goldens.py`: a 50-digit [mpmath](https://mpmath.org/) evaluation of each formula, written there from scratch and never calling `ref/`. The relative tolerance is `1e-9`: tight enough to catch a transposed digit in a constant, loose enough to ignore compiler differences. Three implementations run that same table:

- **C++, native**: `ref/wind_ref_test.cpp` expands it against the flat C API `ref/wind_ref_c.h` (`check:ref`).
- **C++, WebAssembly**: `npm run build:ref-wasm` compiles `ref/` with Emscripten (`emcmake cmake`) into one self-contained ES module, `build/ref-wasm/wind_ref.mjs`; `test/ref/goldens.test.ts` loads it in Vitest and runs every golden. The C++ test also runs under Node there (`ctest`).
- **TypeScript**: the same Vitest file runs every golden against the CPU twins in `src/physics/` (and `terrainHeight` in `src/sim/terrain.ts`) on every `npm test`, WASM or not.

`ref/CMakePresets.json` has two native builds: `release` (into `build/ref/`) and `asan-ubsan` (into `build/ref-asan/`; the first sanitizer finding fails the test). From `ref/`, run `cmake --preset release`, `cmake --build --preset release`, then `ctest --preset release`, or use `npm run check:ref` (the parity check plus those three) and `npm run check:ref:sanitize`. Every build compiles with `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wdouble-promotion -Werror -ffp-contract=off`, and without fast-math. CMake writes `compile_commands.json` to the build directory with Makefile and Ninja generators, for use by IDEs and editor tooling. The Emscripten build uses the same setting and writes its database to `build/ref-wasm/` when its generator supports compile databases. The build directories are ignored.

`scripts/check-ref-parity.mjs` stops `ref/` from drifting away from the code it mirrors: the constants in `ref/wind_ref.hpp` must equal those in `common.wgsl`, and so must the `PHYS` table of the TypeScript twins (`src/physics/constants.ts`); the pinned formulas must still appear verbatim in the shaders, the twins and `docs/physics.md`; and the test's scenario (`SCENARIO_*` in `ref/wind_ref_test.cpp`: ambient T and RH, dt, cell size) must be the slice's defaults, read from the physics schema itself. If it fires after an intentional change, update `ref/`, change the formula in `ref/derive_goldens.py` and re-run it (`python3 ref/derive_goldens.py`, needs `pip install mpmath`), then update the pin.

#### Solver parity (`npm run parity`)

A refactor of the solver, or of anything that records it, should not change what the apps compute. `scripts/parity.mjs` drives both pages in headless Chromium through their `?harness` APIs (`window.__wmSlice`, `window.__wmVolume`), runs a fixed set of presets from reset, and at fixed frame counts saves every solver field, the diagnostics and probes, and a screenshot. Capture on two revisions (each from its own checkout: Vite serves the working tree) and compare:

```bash
npm run parity -- capture --out .parity/base      # on the old revision (--quick: fewer frames)
npm run parity -- capture --out .parity/new       # on the new one
npm run parity -- compare .parity/new .parity/base
```

Fields are compared relative to their own variation, with gates that tighten toward the first frames (float rounding grows chaotically with sim time); identical buffers are reported as bit-identical. Compare captures taken with the same `--quick` setting when the screenshots matter: a quick capture's last screenshot is at frame 60, a full one's at frame 240. On SwiftShader both apps are deterministic: two captures of one revision are bit-identical in every field.

#### Tool acceptance (`npm run check:tool`)

`scripts/tool-acceptance.mjs` drives the [measure-and-compare tool](#measure-compare-export) headlessly (SwiftShader without a GPU, a few minutes): it records a run with a seed, probes, an ambient change and a burst, then checks that two pages opened on its replay link render the identical frame and that it is the original run's frame (byte-for-byte PNG), also when the page draws only every fourth simulation frame, that another seed renders a different one, that each probe's CSV series equals what its chart draws (scenario A alone, and B on the joined A/B time axis), that the GPU instruments agree with their CPU twin on the same fields (slice and yard volume), that scenario B, a copy of A, renders A's frame, and that switching A/B off destroys every buffer and texture B created. Last, it records a yard run with changes (a source, wind, sun, solids off mid-run) and checks that two pages opened on its replay link render the same frame, the original run's.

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
6. **Edit scene** (under the canvas) — drag the houses, add a wall in the way of the gust, or load the *Street canyon* example.
7. **Copy link** (Share panel) to bookmark or share an exact experiment; **Copy replay link** (under the canvas) to share the run itself, frame for frame.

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
- **Scene editor (both apps):** while it is open, the pointer and the canvas keys edit objects ([docs/scenes.md](docs/scenes.md#editing)).
- **Keyboard (readout):** *Read values* is a button; pressing it focuses a crosshair that the arrow keys move ([Reading the fields](#reading-the-fields)).
- **Sliders:** every range input has an accessible name (from its row label) and an `aria-valuetext` that follows the readout beside it, so screen readers say *"Tracer lifetime, 10 s"*; sliders take arrows, Page Up / Down, Home / End. Focus is always visible.
- **Palette:** *Colour-blind safe* (`cvd`) draws speed in viridis, humidity in a cividis-like blue → grey → yellow, temperature as dark → blue (cold) / dark → bright yellow (warm), so cold and warm differ in brightness as well as hue, and the emitter kinds in Okabe–Ito sky blue / orange (`src/shaders/palette.wgsl`, both apps, side view and 3D tracers included).
- **Reduced motion:** with `prefers-reduced-motion: reduce` (or the panel's *Reduce motion* box) the simulation starts paused with a note to press Resume and the wet-ground glints hold still; the system setting also turns CSS transitions and animations off. The choice is remembered (`src/ui/viewPrefs.ts`).

### Offline (PWA)

The production build is an installable **progressive web app** (`vite-plugin-pwa`, configured in `vite.config.ts`): a web manifest with icons (`public/icons/`) and a Workbox service worker that precaches both pages, their code and shaders, the gallery and the yard model (about 1.2 MB). After one online visit, the app opens and runs with no network, e.g. for classroom demos; query strings (`?tier=…`, share links) open the cached pages. The service worker registers only in production builds and never on `?harness` pages (`src/pwa.ts`); new deployments update it automatically. Only the weather import needs the network. `npm run check:offline` (and the CI `gpu` job) verifies this end to end.

## Reading the fields

**Overlays.** The slice draws velocity, temperature, humidity, ground moisture, **buoyancy** (virtual temperature minus ambient, what pushes the air up or down), **vorticity** and **pressure**. The yard's vertical slice draws the same fields except ground moisture. Vorticity is computed in the overlay from the velocity (the solver's own buffer exists only while the turbulence terms are on). Pressure is the projection's solution converted to pascals, P = ρp/Δt. The last three use the temperature ramp, dark at zero: blue below, orange (colour-blind safe: yellow) above.

**Colour scale.** The legend under the canvas shows the ramp in force, its ticks and unit, and where ambient falls on it; screen readers get it as a sentence. PNG and WebM exports include it. Beside it, *Colour range* picks:

| Range | Limits |
|---|---|
| **Fixed** (default) | ΔT and ΔT<sub>v</sub> ±3 K, speed 0–3 m/s, RH 0–100 %, vorticity ±10 s⁻¹, pressure ±10 Pa |
| **Automatic** | the field's extent over the fluid cells (differences from ambient stay symmetric around zero), smoothed so it widens in a quarter second and narrows over a second and a half |
| **Typed** | your own lower and upper limits |

A and B share one range per field, so their colours stay comparable. The choice is saved in links and JSON. The automatic range follows the single largest value: one hot cell at a nozzle can set the whole pressure scale, and typed limits are the way round it.

**Readout.** Point at the slice, or at the yard's side view, to read position, wind speed and direction, T, T − T<sub>amb</sub> and RH there. *Read values* pins a point instead (in the yard, a click or tap on the side view pins one too): tap or drag, or use the arrow keys (0.1 m, Shift 1 m), Enter to hear it again, Escape to leave. With A/B running, both are read at the same point. It runs the probes' own sampling (`sample_hover` in `instruments.wgsl`), so it says what a probe there says, and it never waits for the GPU: the values arrive a frame or two later.

**The yard's slice.** *View → Slice cuts* puts it at one z (across the yard) or one x (front to back), *Slice z / x* moves it, and *Slice in the yard* also draws it inside the 3D scene, hidden behind whatever stands in front of it. It starts through the hose and follows the source you move.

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
- The recorder logs every parameter change as a patch keyed by the sim frame it first applies to (`src/sim/replay.ts`); *Copy replay link* puts the state at the last reset, the seed and that log in the URL (share codec **v2**; v1 links still load, with seed 1). Opening it replays the changes at the same frames. A replay link loads its parameters exactly as recorded: the stability nudge a plain link gets on load (more substeps for a coarse grid) is skipped. The yard records and replays the same way (*Copy replay link* in its Share panel).

Two pages on one replay link therefore render identical frames on the same GPU (`npm run check:tool` checks it, and that the frame is the original run's). One exception: with **coalescence** on, which drops pair up in a cell depends on which thread reaches the cell's slot first, so on a GPU that schedules threads nondeterministically such runs are reproducible statistically, not bit for bit (SwiftShader's are bit for bit).

**Yard links.** The yard's *Share* panel has **Copy link**, **Copy replay link** and **Export / Copy / Import JSON**. A yard link (`volume.html#y=…`, codec `src/volume/state.ts`, version 1) holds the grid, terrain, sources, physics, sun and view settings, the camera pose and the seed. A replay link adds the change log; the camera is the pose it was copied at, not the path that led there. The quality tier belongs to the device: a grid its tier does not offer becomes the tier's default, and a replay saved on another tier, whose droplet pool differs, will not match drop for drop. Links and files are untrusted input: every value is type-checked and clamped, lists are capped, unknown keys are ignored, and the panel says what it adjusted. Slice links (`#s=…`) and yard links open only in their own app.

**Weather.** *Import weather* (Ambient section) takes a place name or "lat, lon", asks [Open-Meteo](https://open-meteo.com/) (no key; only that text is sent) for the current temperature, humidity and wind, and sets ambient T and RH, clamped to the solver's ranges. The wind is not applied by the import: **Use imported wind** then sets it as the [ambient wind](docs/physics.md#ambient-wind), so an import never changes a scenario's air flow by itself. The report is the 10 m wind; the solver blows it at every height, and the slider stops at 10 m/s.

---

## Physics

The full reference is [docs/physics.md](docs/physics.md): the effect in plain language, then the governing equations, droplets, buoyancy, the ambient wind, every extended-physics term and what is not modeled. In short, evaporating drops cool the air (a d² law), the cooled air is heavier (virtual temperature), so it sinks and spreads along the ground as a density current; toggle **latent heat OFF** and the same spray blows upward instead.

---

## Yard volume (`volume.html`)

The slice above is 32 m × 8 m: its "radial" outflow is a left-right density current and the houses are a backdrop. `volume.html` is the yard you stand in: **the same solver with the extra `k` index**, the same hose, a first-person camera, sunlight on the mist, and the gust visibly moving grass, leaves, smoke and dust.

- **Solver**: the slice's solver (`src/solver/`, one WGSL source per stage), built for `DIM = 3` with the volume's policies (see [Solver architecture](#solver-architecture)): emit, droplet update, scatter, advect, buoyancy, boundaries, multigrid projection, all on the GPU in one command buffer per frame. `src/volume/step.ts` adds only the volume's emitter planning. Emitters are disks in the x–z plane spraying a cone (tilt + azimuth + half-angle), not infinite lines.
- **Scene from glTF, solids from the scene**: houses, the fence, trunks and posts come from `public/models/yard.glb` (built from the shared layout by `npm run build:yard`, editable in any glTF editor). `src/gltf/gltf.ts` is a ~400-line GLB/glTF 2.0 reader (positions, normals, indices, node transforms, `extras`), not a scene graph. Nodes tagged `extras.wind.solid` are voxelized into the solver's mask by a compute pass (`voxelize.wgsl`): closed meshes by a parity ray per (i, k) column, thin shells (fence boards) by a triangle–box test. An edited scene ([docs/scenes.md](docs/scenes.md)) builds the same meshes and colliders in the page. `voxelizeCpu` is the same algorithm in TypeScript; the unit tests and `check:volume` compare the two cell by cell. Changing the grid re-voxelizes; nothing about a house is hand-coded any more.
- **Terrain** (*Terrain* and *Terrain rise* under the grid; flat by default): the slice's slope, hill and valley profiles along the yard, voxelized into the same mask as a staircase of whole cells, with the yard placed on them (see [Terrain](docs/physics.md#terrain)).
- **Camera** (`src/volume/camera.ts`, `YardCamera`, unit-tested): *orbit* (drag orbits, right/shift-drag pans, wheel zooms) or *walk* (click the yard for pointer lock; mouse looks, `WASD`/arrows move, `Q`/`E` turn, `R`/`F` look up/down, `Shift` runs, `Esc` releases). Walking is a damped velocity at 1.6 m/s (4.2 running) with a 0.25 m body that slides along solid cells and stands on the drawn ground. A gamepad with the standard mapping works in both modes: left stick moves, right stick looks, triggers zoom, LB or L3 runs. The input mapping (`keyboardInput`, `gamepadInput`, dead zones) is pure and tested.
- **Lighting**: a sun at a set elevation and azimuth with a clear-sky model (`sunSky`: Kasten–Young air mass, Rayleigh-ish reddening), sky light, and two kinds of sun shadow. Houses, fence, trunks, crowns and leaves cast theirs through a **shadow map** (`src/volume/sunShadow.ts` fits its orthographic view to those casters, and to the crowns' sway in the ambient wind; `shadow_at` in `vol_scene.wgsl` filters it over 1, 4 or 9 bilinear compares by quality), so a surface gets the edge of the thing that shades it. Mist, drops, haze and the terrain shade through a low-resolution **sun transmittance volume** (compute, half the mist resolution); its first channel, which the mist march reads, still holds the solids too, its third leaves them out for the surfaces the shadow map covers, and its fourth holds the crowns alone, for the shadow of one that a gust carries off the map. The lawn, siding, roofs, bark and fence are procedural in the shader, each detail fading to its mean where it is finer than a pixel. Wet ground darkens and glosses: its film lies on blades tilted every way, so the sun's reflection is a field of glints broken up at 3 cm, and where those are too small to see, the same spread of slopes widens the highlight instead.
- **Mist** (`yard_mist.wgsl`, `yard_sim.wgsl`): single-scattering raymarch over droplet extinction plus humidity haze. Droplets are splatted onto a mist grid finer than the solver's (×1, ×1.5 or ×2 by quality) as extinction (`Q_ext = 2`, σ = n·2πr²); haze follows Hänel's growth law σ₀(1 − RH)^−γ above ambient, so the cold saturated outflow is visible as a low veil. The droplet phase function is a two-lobe Henyey–Greenstein (0.88·HG(0.86) + 0.12·HG(−0.25)) plus a rainbow lobe near 138°: looking toward the sun through the spray is the bright forward glow of a real hose. The march runs at half resolution with 64 × 64 void-and-cluster **blue-noise** jitter rotated by the golden ratio each frame, is reprojected and blended into a history (neighbourhood clamp, α = 0.12), and is upsampled depth-aware onto the full-resolution frame. The thermal ramp of the first volume is still there (*View → temperature*).
- **HDR**: everything renders into an `rgba16float` target. The canvas is `rgba16float` with `toneMapping: { mode: 'extended' }` where the browser supports it (checked with `getConfiguration()`; elsewhere it falls back to `standard`). Bloom is a mip chain (13-tap down, tent up) above a soft threshold, so only sunlit spray and the sun blooms. The output pass tonemaps with AgX (default), ACES or a plain clamp; on an HDR display the highlights above 1.0 extend into the display's headroom instead of being clipped. SDR output is dithered with the same blue noise.
- **Culling** (`yard_cull.wgsl`): a compute pass tests every lattice site of the lawn, every leaf and every slot of the drop pool against the view (blades also against density, obstacles and the lawn's edge; drops also for being alive), and writes compact lists of the visible ones with their draw arguments, for `drawIndirect`. The lists keep the items' order (bit mask → prefix sum → compaction, not an atomic append), so blending and depth ties, and with them a replay's frames, stay identical. Instances start at 0, which needs no optional feature. The sky is drawn last, at the far plane, only where nothing covers it.
- **Anti-aliasing**: the opaque pass draws 4 samples per pixel at *medium* and *high*, and `fs_resolve` makes one of them, averaged as the tonemapper will show them, with the nearest sample's depth for the mist march. Leaves and crown edges compute which samples they cover (`sample_mask`) instead of discarding whole pixels. The 4-sample colour is `rg11b10ufloat` where the adapter can render to it (`rg11b10ufloat-renderable`, 66 MB with depth at 1080p) and `rgba16float` elsewhere (99 MB). *low* draws one sample. See [why MSAA and not TAA](#anti-aliasing-msaa-or-taa).
- **Grass and foliage** (`grass_update`, `vs_grass`, `vs_leaves`): blades are generated on the GPU on a world-space lattice around the camera (no vertex buffer), thinned with distance. A blade whose curve would move by less than about a pixel (`bladeErrorPx`; it grows with the wind) is one triangle instead of five, and one thinner than a sample is drawn at that width and faded toward the lawn's colour by what it gained, so far grass blends in instead of sparkling. Each 2 × 2 blade tile is a spring–damper (ω = 9 rad/s, ζ = 0.22) driven by the velocity texture at blade height, so the front flattens the lawn as it passes and the grass springs back after it. Tree crowns sway from the wind loading on trunk and crown (as before), and each leaf card flutters with the local wind speed sampled from the same texture.
- **Wind made visible**: thousands of 3D tracers advected by the GPU velocity (RK2), drawn as streaks along their motion and coloured by speed, respawned preferentially where the air moves; and optional **dust**: dry ground cells loft particles where the near-ground wind exceeds a threshold u_t (rate ∝ ((u − u_t)/u_t)³, fully suppressed where the spray has wet the ground). The default u_t = 0.3 m/s is far below real lift-off (several m/s) so that a hose's gentle front shows; *View → dust lift-off wind* raises it. Dust settles at 4 cm/s and is splatted into the mist grid as its own extinction, so the march lights and shadows it with the same sun volume: on a dry lawn the outflow front is a visible brown edge.
- **Side view**: the strip under the yard is a vertical slice (by default the z slice through the hose), drawn with the slice app's ramps and hatched solids, so the latent-heat on/off comparison still has its picture. It can show any of the [overlay fields](#reading-the-fields), cut along x or z, and also be drawn inside the yard.
- **GPU budget**: the *GPU budget (per frame)* panel shows each pass group's time from timestamp queries (solver, wind/grass/particles, mist splat + sun volume, culling, shadow map, opaque geometry, multisample resolve, volume march + temporal, post) against the 16.7 ms of 60 fps. *Light → quality* (low / medium / high) sets the mist resolution, march steps, blade density and detail, leaf, tracer and dust counts, bloom levels, samples per pixel and the shadow map (`QUALITY` in `src/volume/yardUniform.ts`):

| Quality | Samples per pixel | Shadow map | Compares per lookup | Blade curve lost, at most |
|---|---:|---:|---:|---:|
| low | 1 | 1024² | 1 | 2 px |
| medium | 4 | 2048² | 4 | 1 px |
| high | 4 | 3072² | 9 | 0.5 px |

Pass order per frame: solver substeps → bake buffers into 3D textures (velocity + ΔT, RH + solid + wetness) → tree sway, grass springs, particles → splat droplets/dust → resolve mist → sun transmittance → cull blades, leaves and droplets → sun shadow map → opaque pass (meshes, crown cores, leaves, grass, ground, sky) → resolve its samples → mist march → temporal → composite, droplets and tracers over it → bloom → tonemap/output. Shared state lives in one uniform (`YardU`, 752 B), whose byte layout is checked against the WGSL struct by `test/volume/yardUniform.test.ts`.

### Anti-aliasing: MSAA or TAA

The opaque pass draws 4 samples per pixel (MSAA). A temporal anti-aliaser was built too and compared: it wins while the camera stands still, and ties or loses once the camera or the foliage moves, because blades and leaves have no motion vectors. The measurements are in [docs/yard-acceptance.md](docs/yard-acceptance.md#anti-aliasing-msaa-or-taa).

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
| Ground / wall impact | Whole drop to vapor + 12 % of its latent heat, splash `0.22 v` per drop | Impact only wets the ground (splash scaled by drop mass / cell air mass); wet ground evaporates at 5 mm/s × wetness × saturation deficit | `splashVaporizes` → `SPLASH_VAPORIZES` (`apply_wet` / `apply_wet_evaporate`) | A volume hose lands thousands of drops per second on a few cells: the slice's rule cooled the ground 24 K (below wet-bulb) and the unscaled splash fed a 40 m/s ground jet. With the [soil column](docs/physics.md#soil-column-water-and-heat-under-the-skin) on, both apps send the water into the soil instead, and it evaporates from there. |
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

The last runs, their tables and before/after images are in [docs/yard-acceptance.md](docs/yard-acceptance.md).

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

**Reproducibility:** use **Share → Copy link** to encode the full state in the URL hash (`#s=…` for the slice, `#y=…` for the yard), or **Export JSON** for offline archives.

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
- Field overlays: velocity, temperature, humidity, buoyancy, vorticity, pressure and ground moisture, with a [colour scale and hover / tap readout](#reading-the-fields); droplet points; velocity arrows; flow tracers
- Multiple emitters (water spray + pure air streams), canvas drag + numeric position controls
- Backyard environment: grass, trees, houses, clouds, ground mist, wet ground
- Presets, advanced solver controls, JSON export/import, URL hash sharing
- Stable-fluids pressure projection (collocated grid + multigrid)
- Solid houses, walls and tree trunks: the gust goes over and around them, spray wets their walls (**Obstacles** toggle)
- **[Scene editor](docs/scenes.md)** in both apps: add, drag, resize, turn and delete houses, walls, fences, trees and blocks, paint walls, import a `.glb` into the yard; undo, example scenes, saved in links and JSON
- **Measure & compare**: probes, cold-pool / front / budget diagnostics against density-current theory, live charts, scenario A/B on one GPU, CSV / PNG / WebM / VTK export, seeded deterministic replay links, Open-Meteo weather import
- **Quality tiers** chosen from the adapter's limits and a startup benchmark (phones and integrated GPUs get a smaller grid instead of an error), a compatibility-mode path for the slice, optional `shader-f16` multigrid
- **Touch and keyboard**: pointer-event emitter dragging, two-finger camera in the volume, keyboard control of emitters and every slider, colour-blind-safe palettes, reduced motion
- **Works offline** as an installable PWA

### Module layout (`src/`)

```
src/
  main.ts       slice app entry: wires the src/slice modules to GpuApp; sliceHarness.ts
  scene/        the scene both apps rasterize: objects (types, limits), defaults (built-in layouts, examples),
                editor (edits, undo), keys, panel, notes
  slice/        slice app: gpu (per-scenario resources, A/B), session (app state), scenarios, frames,
                replay, panel (charts, probes, seed, weather), exports, toolHarness, scale (legends and
                colour range), readout (hover / tap), editor (scene editor), sceneGeometry, wallBrush
  instruments/  GPU probes + diagnostics (layout, ring readback), the readout's one-point sample, CPU twin,
                derived diagnostics, series log
  scale/        the overlays' colour scales: fields and ranges, ramp twins of palette.wgsl, legend,
                range control, readout words and panel
  analysis/     density-current and wet-bulb theory, series store + CSV, legacy VTK writer, Open-Meteo client
  tool/         what both apps' measure panels share: uPlot charts, capture (PNG / WebM), export panel
                (CSV / PNG / WebM / VTK), field readback, instrument settings, diagnostics table,
                probe UI, weather form
  gpu/          GpuApp (device, canvas, device-loss recovery, errors, profiling, frame loop),
                frameClock (sim frames per refresh), renderScale (governor), canvasSize, loopControls,
                quality tiers (tiers, tierSettings, tierMenu), appDevice (the device for a start or a
                recovery), appTypes, shader compilation, readback, status panel
  pwa.ts        offline service-worker registration (production builds only)
  solver/       the shared solver: variant (dimension + policies + prelude), pass graph, substep
  physics/      PhysicsParams schema shared by both apps
  sim/          slice: params, fields, solids, droplets, tracers, step (emitter planning), uniforms, presets,
                state (share codec v2), seed, replay (recorder / player, both apps), base64url
  render/       overlays, webgpu, fieldDiagnostics, grass, trees, sceneData
  ui/           controls, dom, emitters (pointer + keyboard), presets, share, help, viewPrefs (palette,
                reduced motion, slider names)
  shaders/      WGSL (?raw imports); modules.ts lists every module; one source per solver stage,
                dim2/dim3 layers, grid + solver helpers; render, tracers, environment (+ _shapes);
                palette (overlay ramps), yard_common/yard_bind (shared by the yard), yard_foliage (where
                blades, leaves and crown cores stand), yard_sim, yard_mist, yard_cull, vol_scene
                (+ _plants, _composite), yard_post, voxelize
  gltf/         minimal GLB/glTF 2.0 reader and writer (no scene graph, no dependencies)
  volume/       yard volume (volume.html): grid + buffer table, params/presets, yardScene (glTF
                asset → meshes + colliders), voxelize (GPU + CPU reference), terrain (ground height
                table, CPU ground mask, placing the yard on it), pressure hierarchy,
                fields, step, scene (renderer), scenePipelines, sceneUniform, yardUniform, sunShadow (the
                shadow map's view), blueNoise, camera, gestures (touch), input (keyboard, gamepad,
                pointer), probe, panel (controls), tool (measure panel), state (share codec), replay,
                sideSlice (the slice's geometry), scaleUi (legends and colour range), readout,
                share (links, JSON, replay links), yardModel + sceneYard (scene → meshes + colliders),
                models (imported files), yardEditor (scene editor), tiers, harness, main
  styles/       slice.css (index.html), scale.css (both pages: legend, range control, readout), scene.css (both
                pages: scene editor)
test/          Vitest unit tests (CPU pressure checks, solver build, physics schema, GpuApp, frame clock,
               render scale, canvas size, params, state, presets, grid,
               camera + input, glTF, voxelizer, volume terrain, yard uniform layout, sun shadow map, blue noise, instruments layout + CPU twin,
               theory, series/CSV, VTK, weather, seeds and replay, the yard's share codec, legend colours
               against the shaders, colour ranges, readout words, slice geometry)
tools/         Vite plugins (scene-shared.js, the WGSL stripper); yardAsset.ts (shared layout → yard.glb)
scripts/       CI checks: validate-wgsl.mjs (Naga), check-ref-parity.mjs;
               volume-acceptance.mjs, tool-acceptance.mjs, gpu-check.mjs, offline-check.mjs, parity.mjs
               (headless WebGPU runs), yard-bench.mjs (GPU time per pass, on a real GPU), build-yard-asset.mjs;
               type-checked via // @ts-check
ref/           C++ scalar reference + golden-value test (CMake)
index.html      app shell (slice); volume.html = yard volume
eslint.config.js  ESLint flat config (TypeScript + browser/Node globals)
vite.config.ts  Vite + Vitest config
docs/           physics.md (the physics reference), yard-acceptance.md (the yard's measured results)
public/         prototype.html + prototype/ (legacy), gallery/ (preset schematics), models/yard.glb (the yard asset),
                icons/ (app icons for the manifest)
```

### TypeScript quality

Everything TypeScript uses **`strict: true`** plus `noUncheckedIndexedAccess`, `noImplicitOverride`, `exactOptionalPropertyTypes` and `verbatimModuleSyntax` (`tsconfig.json`), ESLint with `@typescript-eslint` (`npm run lint`), and `npm run verify` (lint + typecheck + tests + build). Typed-array indexing in the CPU grid code asserts in-range access with `!`; tests read through the bounds-checked `at()` helper in `test/helpers.ts`. CI runs the same via `.github/workflows/ci.yml`.

### Deploying

`.github/workflows/pages.yml` publishes `dist/` to GitHub Pages on every push to `main` (enable **Settings → Pages → Source: GitHub Actions** once; until then the workflow fails at its first step and says so). The build uses relative asset URLs (`base: './'`), so the same `dist/` (service worker and manifest included, both scoped to their folder) also works from any static folder or sub-path. It ships the shaders without comments or indentation (`tools/wgslStripPlugin.ts`); line breaks are kept, so a `file:line` in a shader error points into the source. The dev server serves them as written.

`python deploy.py` builds and uploads `dist/` over SFTP instead (needs `pip install paramiko`; the settings are in the script's header). It only connects to a server that is already in `~/.ssh/known_hosts`: connect once with `ssh -p 22 ford442@1ink.us` and compare the fingerprint with your host's before accepting it. Assets from earlier builds stay on the server until you pass `--prune`; `--prune --dry-run` lists them without changing anything.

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
