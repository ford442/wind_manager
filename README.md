# wind_manager

An interactive simulation of **evaporative downdraft** — the real effect behind the garden-hose observation: a fine water spray evaporatively cools the air it rises through, that cooled air becomes negatively buoyant and sinks, and the sinking column spreads along the floor as a radial outflow gust (a backyard dry microburst).

The main app is a **WebGPU** coupled air / droplet / temperature solver. Drag emitters on the canvas, tune ambient humidity, toggle latent heat, and watch grass, trees, and flow tracers respond.

## Getting started

### Requirements

| Requirement | Details |
|---|---|
| **Browser** | Chrome 113+, Edge 113+, or another Chromium browser with **WebGPU** enabled |
| **GPU** | Any GPU with a working WebGPU adapter (most discrete and integrated GPUs from the last ~8 years) |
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

#### Shader validation (`npm run check:wgsl`)

No `.wgsl` file is compiled on its own: every module is a list of parts joined with `\n`, e.g. a solver stage is `generated prelude + common + dim2|dim3 + grid + solver + <stage>.wgsl` (see [Solver architecture](#solver-architecture)). `src/shaders/modules.ts` is the one list of every module both apps compile; the apps compile `spec.parts`, and `scripts/validate-wgsl.mjs` loads that same TypeScript module through Vite's module runner and runs [Naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga) on exactly that text, mapping errors back to `file:line`. That is twenty modules: the six solver stages (the five below plus `coalesce`) for **both** variants (slice and volume), the tracers, the environment, the slice renderer, and the yard's simulation, mist, scene, post and voxelization modules. It also fails if a `.wgsl` file is in no module, if a module declares an entry point it does not list (or the reverse), or if TypeScript names an `entry`/`entryPoint` that no module declares.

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

`scripts/check-ref-parity.mjs` stops `ref/` from drifting away from the code it mirrors: the constants in `ref/wind_ref.hpp` must equal those in `common.wgsl`, and so must the `PHYS` table of the TypeScript twins (`src/physics/constants.ts`); the pinned formulas must still appear verbatim in the shaders, the twins and this README; and the test's scenario (`SCENARIO_*` in `ref/wind_ref_test.cpp`: ambient T and RH, dt, cell size) must be the slice's defaults, read from the physics schema itself. If it fires after an intentional change, update `ref/`, change the formula in `ref/derive_goldens.py` and re-run it (`python3 ref/derive_goldens.py`, needs `pip install mpmath`), then update the pin.

#### Solver parity (`npm run parity`)

A refactor of the solver, or of anything that records it, should not change what the apps compute. `scripts/parity.mjs` drives both pages in headless Chromium through their `?harness` APIs (`window.__wmSlice`, `window.__wmVolume`), runs a fixed set of presets from reset, and at fixed frame counts saves every solver field, the diagnostics and probes, and a screenshot. Capture on two revisions (each from its own checkout: Vite serves the working tree) and compare:

```bash
npm run parity -- capture --out .parity/base      # on the old revision (--quick: fewer frames)
npm run parity -- capture --out .parity/new       # on the new one
npm run parity -- compare .parity/new .parity/base
```

Fields are compared relative to their own variation, with gates that tighten toward the first frames (float rounding grows chaotically with sim time); identical buffers are reported as bit-identical. Compare captures taken with the same `--quick` setting when the screenshots matter: a quick capture's last screenshot is at frame 60, a full one's at frame 240. On SwiftShader both apps are deterministic: two captures of one revision are bit-identical in every field.

**Lint policy:** `no-explicit-any` is an error. Prefer typed helpers in `src/ui/dom.ts` and `src/render/webgpu.ts`. If you must suppress a rule, use `// eslint-disable-next-line <rule> -- <reason>` on the next line only — not blanket file disables.

### First 60 seconds

1. **Load a preset** — try *100 ft tree shake* or *Strong vertical hose (left)*.
2. **Watch the temperature overlay** (default) — blue = cooled air sinking; warm colors rise with the spray.
3. **Toggle latent heat OFF** — same spray geometry, but momentum-only updraft instead of downdraft (proof of mechanism).
4. **Click the canvas** to place water emitters; **Shift+click** for pure air streams (momentum only).
5. **Load *Spray into the left house*** — the wall gets wet and the gust sheds along it; toggle **Obstacles** OFF to see the old see-through houses.
6. **Copy link** (Share panel) to bookmark or share an exact experiment.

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
- Substeps per frame for stiff droplet coupling
- Fixed-point atomic accumulation for GPU scatter deposits
- Default grid: 512×128 over a 32 m × 8 m domain (~62 mm cells)

### Extended physics

These optional terms close the gaps that matter most for the downdraft story: the gust front's eddies, the spray's spread of drop sizes, drops merging, trees that the air has to push through, sloping ground, and a sun-heated afternoon the downdraft has to fight. Each one is a toggle under **Extended physics** (the slice's right panel, the volume's own panel) and is **off by default**: a saved state, link or preset that does not name it runs exactly as before, because a term that is off records no pass and each kernel branch it adds tests a coefficient that is then 0. Each term has a CPU twin in `src/physics/` (unit-tested), golden values in `ref/` (see [C++ scalar reference](#c-scalar-reference-npm-run-checkref)) and a preset that shows it.

| Term | Toggle (coefficients) | Where | Presets |
|---|---|---|---|
| Smagorinsky LES | **Smagorinsky LES** (C_s) | `eddy_viscosity` pass + diffusion in `advect` (`advect.wgsl`) | *LES outflow front*; volume: *Hose with Smagorinsky LES (eddy mixing)* |
| Vorticity confinement | **Vorticity confinement (non-physical)** (ε) | `advect` | *Vorticity confinement (non-physical visual knob)* |
| Drop-size distribution | per water emitter: **Size distribution** (scale, shape) | `emit` (`sample_radius`, `droplets.wgsl`) | *Drop-size sorting*; volume: *Fine Rosin–Rammler mist with coalescence* |
| Collision–coalescence | **Collision–coalescence** (E) | `coal_clear`, `coal_pair`, `coal_collide` (`coalesce.wgsl`) | volume: *Fine Rosin–Rammler mist with coalescence* (the slice's spray is too sparse to show it; see below) |
| Canopy | **Canopy drag** (C_d, LAD) | drag in `buoyancy`, interception in `update`, `canopy_evaporate` (`apply_scatter.wgsl`) | *100 ft tree shake*, *Spray into the canopy*; volume: *Hose through the hero crown* |
| Terrain (slice) | **Terrain** (flat, slope, hill, valley; rise) | solid mask (`src/sim/terrain.ts`, `solids.ts`) | *Katabatic drain* |
| Surface energy balance | **Sun-heated ground** (S; slice: sun angle, volume: the sun's elevation and azimuth) | `surface_energy` (`apply_scatter.wgsl`), insolation on the CPU (`src/physics/cellData.ts`) | *Sunny afternoon*; volume: *Sunny afternoon: sun-heated lawn vs the hose* |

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

**This is a visual knob, not physics**, and is labelled so wherever it appears. It re-injects the small eddies the semi-Lagrangian step smears out (Fedkiw et al. 2001), with a force no physical process supplies. Measured on its preset (5 s, ε = 0.6, on vs off): enstrophy rises 13 % while the total kinetic energy stays within 1 %, so it sharpens existing rotation more than it feeds the flow. Use it to make a coarse run look livelier; do not read eddy statistics off a run with it on. |ω| is stored by the `eddy_viscosity` pass (`turb.y`), so the force needs no extra pass.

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

and the emitter panel shows the Sauter radius r₃₂ = E[r³] / E[r²] of what the emitter actually sprays (truncated, by quadrature of the sampler, which also gives the water flow readout its mean drop mass). Size sorting is not coded anywhere: drag goes as r², a drop's inertia and weight as r³, so its stopping distance grows as r². Measured on *Drop-size sorting* (3 s; nozzle at 9.6 m spraying 35° off vertical with an air jet behind it), the drops' mean distance from the nozzle grows with every size class: 0.25 m under 50 µm (those stop at once and evaporate there), 0.45 m at 50–100 µm, 0.67 m at 100–200 µm, 0.95 m at 200–400 µm, 1.2 m at 400–800 µm and 2 m above, and so does their mean height (0.65 m to 1.5 m). Defaults keep the log-uniform sampler.

#### Collision–coalescence

The super-droplet method (Shima et al. 2009), one random pairing per cell and substep:

```
K = E · π (r₁ + r₂)² · |v₁ − v₂|                       collision kernel (swept volume × efficiency E)
p = ξ_j K dt / ΔV · [n (n − 1) / 2] / ⌊n/2⌋               probability for one sampled pair of the n drops in a cell
γ = min(⌊p⌋ + [u < p − ⌊p⌋], ⌊ξ_j / ξ_k⌋)                coalescences (ξ: real drops per parcel, ξ_j ≥ ξ_k)
r′ = (γ r_j³ + r_k³)^(1/3)                                merged radius; mass and momentum are conserved
```

`coal_clear` empties one slot per cell; `coal_pair` lets each drop either park in its cell's slot or take the drop already parked there (compare-and-swap), which makes ⌊n/2⌋ disjoint random pairs; `coal_collide` applies the update. In the slice every drop is one real drop, so a coalescence merges two drops into one; in the volume each parcel carries `dropsPerParcel` drops, and each drop of the parcel with fewer drops absorbs γ drops of the other parcel. Pairs form in whatever order the GPU schedules them, so runs with coalescence on are not bit-reproducible (the parity presets leave it off).

What it does depends on how many real drops share a cell. In the volume's *Fine Rosin–Rammler mist with coalescence* (2 s, on vs off) the merged spectrum leaves 6 % fewer parcels in flight (53 600 vs 57 300) and, with less drop surface to evaporate from, cools the air at the source less (12.3 K vs 13.1 K below ambient). The slice cannot show it: each slice drop is one real drop in a 1 m-deep slab, a spray orders of magnitude sparser than a real one, so p per pair and substep is around 10⁻⁷ and only 0.4 % of a dense slice mist merges in 3 s. The slice keeps the toggle (the kernels are shared) but has no preset for it. Not modelled: breakup, and E's dependence on the two sizes (one E for all pairs).

#### Canopy drag, interception and wet leaves

Tree crowns get a leaf area density LAD (m²/m³, the **Leaf area density** slider): ellipses around each crown in the slice, spheres at each crown of the glTF yard in the volume. LAD lives in the static cell data after the solid mask. Then, in crown cells:

```
F = −C_d · LAD · |u| u                             porous drag, applied as u ← u / (1 + dt · C_d · LAD · |u|)
P = 1 − exp(−G · LAD · |v| dt)                     chance that leaves catch a drop in dt (G = 0.5)
W ≤ W_max = 0.2 kg/m² · LAD                        water held per m³ of crown; the excess drips off
g_v = 0.0071 · √(max(|u|, 0.1 m/s) / 0.05 m)       leaf boundary-layer conductance for vapour (m/s)
Δq = (q_sat(T) − q) · (1 − exp(−LAD · g_v · f_wet · dt)),   f_wet = (W / W_max)^(2/3),   ΔT = −L_v Δq / c_p
```

The semi-implicit drag slows the air through a crown however dense it is, but cannot reverse it. A caught drop's water joins the leaf film (one value per cell, kg/m³; at most what that cell's leaves hold) and the drop dies; `canopy_evaporate` dries the film into its cell with latent cooling, so a wetted crown keeps cooling the air after the spray stops. **100 ft tree shake** now runs with canopy drag on, so the outflow has to move air through the foliage rather than past a picture of it.

Measured, drag on vs off:

- *Spray into the canopy* (slice, 4 s): the leaves hold 3.4 g of water per metre of depth over 418 cells, and the air through the crowns is 41 % slower (0.25 vs 0.42 m/s). Four seconds after the hose stops they still hold all of it: a film that thin covers little of the leaf area (f_wet ≈ 0.03), so it takes about a minute to dry, and the air in the wet cells is only ~0.1 K below ambient.
- *100 ft tree shake* (slice, 15 s): the fence hose sprays up through the leftmost crown, whose leaves catch part of the spray, so the coldest air is 31.2 °C instead of 28.6 °C (34 °C ambient). The air through the crowns is 12 % slower (0.28 vs 0.32 m/s). In neither run does the outflow reach the hero tree within those 15 s (0.01 m/s at its foot).
- *Hose through the hero crown* (volume, 4 s): the leaves catch 18 g. The air in the crowns still moves at centimetres per second, so the drag, which goes as |u|², slows it by only 6 %.

A slice drop loses its launch speed within about a metre, so the slice preset sprays a low crown (0.9–2.5 m up) from 1.5 m away. Aimed at the hero crown, 1.9 m up, its drops never got there. Not modelled: the drag on the trunks' upwind wake (trunks are solid), leaf flutter feeding back on the flow, and the water that drips off (it is not tracked).

#### Terrain (slice)

```
slope:   z(x) = H · clamp((x/W − 0.1) / 0.8, 0, 1)
hill:    z(x) = H · (1 − smoothstep(|x/W − 0.5| / 0.35))
valley:  z(x) = H · smoothstep(|x/W − 0.5| / 0.35)
```

The profile (rise H up to 3 m) is voxelized into the solid mask as whole cells (mask value `TERRAIN_ID + 1`). The pressure solve, the walls, advection, tracers and spray therefore treat it like any solid; houses and trunks stand on it, emitters are kept above it, drops that hit it splash on the column's own ground row, and the scene draws it as earth. The four edge columns stay level, so the open side boundaries never copy from a terrain cell. There is no katabatic force: cold air on a slope is denser than the air beside it at the same height, so buoyancy and the pressure solve drain it downhill on their own. The along-slope push is about g (ΔT / T) sin θ, 0.015 m/s² for a 4 K pool on the 3 m slope's 6.7°, so the drain builds over seconds. Measured on *Katabatic drain*, with a fountain at mid-slope spraying for 4 s and then stopping: over the next 8 s the cold pool's downhill edge advances from 3.1 m to 5.5 m below the source, its uphill edge stays 0.8 m above it, and the air in the lowest 40 cm moves downhill (0.17 to 0.09 m/s). In the slice a house or a trunk is a solid box down to the ground, a dam across the drainage path, so the preset turns obstacles off. Limits: the ground is a staircase of 6 cm steps. On the 6.7° slope a step comes every 8 cells and the drain gets over them. On the steepest flanks of *hill* and *valley* (up to 22°) a step comes every 2–3 cells and traps a thin cold layer: in the same test on a valley flank the pool stayed within 1 m of its source for 12 s. Cut cells would fix that. The yard volume stays flat (its glTF lawn is flat).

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

`surface_energy` steps T_s semi-implicitly (LW linearized about T_s; H and G implicit), so it is stable at any dt, and heats the air cell above by `H · dt / (ρ c_p Δy)`. In the volume, the wet ground's evaporation E also moistens that cell, in place of the wet-ground rule (which takes the same 5 mm/s transfer at the air's temperature and cools the air instead of the skin); in the slice, drops already vaporize on impact, so wet ground only cools the skin. The skin starts in equilibrium with its sunlight (the afternoon has been going for hours): with the sun 35° from the zenith, an open dry lawn on a 30 °C day sits near 53 °C while full shade sits just below the air (29 °C), so the sunlit lawn heats the air the cold outflow runs into. The air takes a while to answer. Measured on *Sunny afternoon* (32 °C air, x = 8–30 m, away from the hose): after 10 s the lowest 25 cm of air is 1.5 K above ambient, but nothing rises yet (updrafts under 0.07 m/s). By 20 s plumes break away (up to 0.7 m/s). By 40 s updrafts reach 1.2 m/s, a fifth of the air in the lowest 2.5 m is more than 0.5 K above ambient, and the lowest 25 cm is 3 K warmer. Shaded ground stays below the air. Not modelled: transpiration (the lawn is dry; a watered lawn would stay much cooler), heat conduction below one skin layer, clouds.

### What is *not* modeled

- Clouds and the microphysics beyond collision–coalescence: condensational growth, breakup, ice; a size-dependent collision efficiency
- RANS closures, wall-damped or dynamic Smagorinsky, backscatter
- Transpiration, soil moisture and heat below one skin layer, cloud shading (the sky is always clear)
- Terrain in the yard volume, sloping (cut) cells instead of a staircase, moving obstacles
- Coriolis, large-scale weather forcing

---

## Yard volume (`volume.html`)

The slice above is 32 m × 8 m: its "radial" outflow is a left-right density current and the houses are a backdrop. `volume.html` is the yard you stand in: **the same solver with the extra `k` index**, the same hose, a first-person camera, sunlight on the mist, and the gust visibly moving grass, leaves, smoke and dust.

- **Solver**: the slice's solver (`src/solver/`, one WGSL source per stage), built for `DIM = 3` with the volume's policies (see [Solver architecture](#solver-architecture)): emit, droplet update, scatter, advect, buoyancy, boundaries, multigrid projection, all on the GPU in one command buffer per frame. `src/volume/step.ts` adds only the volume's emitter planning. Emitters are disks in the x–z plane spraying a cone (tilt + azimuth + half-angle), not infinite lines.
- **Scene from glTF, solids from the scene**: houses, the fence, trunks and posts come from `public/models/yard.glb` (built from the shared layout by `npm run build:yard`, editable in any glTF editor). `src/gltf/gltf.ts` is a ~400-line GLB/glTF 2.0 reader (positions, normals, indices, node transforms, `extras`), not a scene graph. Nodes tagged `extras.wind.solid` are voxelized into the solver's mask by a compute pass (`voxelize.wgsl`): closed meshes by a parity ray per (i, k) column, thin shells (fence boards) by a triangle–box test. `voxelizeCpu` is the same algorithm in TypeScript; the unit tests and `check:volume` compare the two cell by cell. Changing the grid re-voxelizes; nothing about a house is hand-coded any more.
- **Camera** (`src/volume/camera.ts`, `YardCamera`, unit-tested): *orbit* (drag orbits, right/shift-drag pans, wheel zooms) or *walk* (click the yard for pointer lock; mouse looks, `WASD`/arrows move, `Q`/`E` turn, `R`/`F` look up/down, `Shift` runs, `Esc` releases). Walking is a damped velocity at 1.6 m/s (4.2 running) with a 0.25 m body that slides along solid cells. A gamepad with the standard mapping works in both modes: left stick moves, right stick looks, triggers zoom, LB or L3 runs. The input mapping (`keyboardInput`, `gamepadInput`, dead zones) is pure and tested.
- **Lighting**: a sun at a set elevation and azimuth with a clear-sky model (`sunSky`: Kasten–Young air mass, Rayleigh-ish reddening), sky light, and shadows from a low-resolution **sun transmittance volume** (compute, half the mist resolution) that houses, trunks, crowns, droplets and haze all write into. The lawn, siding, roofs, bark and fence are procedural in the shader; wet ground darkens and glosses.
- **Mist** (`yard_mist.wgsl`, `yard_sim.wgsl`): single-scattering raymarch over droplet extinction plus humidity haze. Droplets are splatted onto a mist grid finer than the solver's (×1, ×1.5 or ×2 by quality) as extinction (`Q_ext = 2`, σ = n·2πr²); haze follows Hänel's growth law σ₀(1 − RH)^−γ above ambient, so the cold saturated outflow is visible as a low veil. The droplet phase function is a two-lobe Henyey–Greenstein (0.88·HG(0.86) + 0.12·HG(−0.25)) plus a rainbow lobe near 138°: looking toward the sun through the spray is the bright forward glow of a real hose. The march runs at half resolution with 64 × 64 void-and-cluster **blue-noise** jitter rotated by the golden ratio each frame, is reprojected and blended into a history (neighbourhood clamp, α = 0.12), and is upsampled depth-aware onto the full-resolution frame. The thermal ramp of the first volume is still there (*View → temperature*).
- **HDR**: everything renders into an `rgba16float` target. The canvas is `rgba16float` with `toneMapping: { mode: 'extended' }` where the browser supports it (checked with `getConfiguration()`; elsewhere it falls back to `standard`). Bloom is a mip chain (13-tap down, tent up) above a soft threshold, so only sunlit spray and the sun blooms. The output pass tonemaps with AgX (default), ACES or a plain clamp; on an HDR display the highlights above 1.0 extend into the display's headroom instead of being clipped. SDR output is dithered with the same blue noise.
- **Grass and foliage** (`grass_update`, `vs_grass`, `vs_leaves`): blades are generated on the GPU on a world-space lattice around the camera (no vertex buffer), thinned with distance. Each 2 × 2 blade tile is a spring–damper (ω = 9 rad/s, ζ = 0.22) driven by the velocity texture at blade height, so the front flattens the lawn as it passes and the grass springs back after it. Tree crowns sway from the wind loading on trunk and crown (as before), and each leaf card flutters with the local wind speed sampled from the same texture.
- **Wind made visible**: thousands of 3D tracers advected by the GPU velocity (RK2), drawn as streaks along their motion and coloured by speed, respawned preferentially where the air moves; and optional **dust**: dry ground cells loft particles where the near-ground wind exceeds a threshold u_t (rate ∝ ((u − u_t)/u_t)³, fully suppressed where the spray has wet the ground). The default u_t = 0.3 m/s is far below real lift-off (several m/s) so that a hose's gentle front shows; *View → dust lift-off wind* raises it. Dust settles at 4 cm/s and is splatted into the mist grid as its own extinction, so the march lights and shadows it with the same sun volume: on a dry lawn the outflow front is a visible brown edge.
- **Side view**: the strip under the yard is the z slice through the hose, drawn with the slice app's temperature (or speed) ramp and hatched solids, so the latent-heat on/off comparison still has its picture.
- **GPU budget**: the *GPU budget (per frame)* panel shows each pass group's time from timestamp queries (solver, wind/grass/particles, mist splat + sun volume, opaque geometry, volume march + temporal, post) against the 16.7 ms of 60 fps. *Light → quality* (low / medium / high) sets the mist resolution, march steps, blade density, leaf, tracer and dust counts and bloom levels (`QUALITY` in `src/volume/yardUniform.ts`).

Pass order per frame: solver substeps → bake buffers into 3D textures (velocity + ΔT, RH + solid + wetness) → tree sway, grass springs, particles → splat droplets/dust → resolve mist → sun transmittance → opaque pass (sky, ground, meshes, crowns, leaves, grass, droplets, tracers) → mist march → temporal → composite → bloom → tonemap/output. Shared state lives in one uniform (`YardU`, 640 B), whose byte layout is checked against the WGSL struct by `test/volume/yardUniform.test.ts`.

### Grid budget and buffer sizes

The budget is about 10⁵ cells over 32 m × 8 m × 16 m (x along the yard, y up, z across). Taken literally, the suggested 256 × 48 × 8 gives 125 mm × 167 mm × **2 m** cells: eight cells for the whole 16 m depth, which cannot carry a front in +z. The default keeps the cell count and uses cubes. The literal slab is still offered, and every kernel takes per-axis spacing.

| Grid | Cells | Spacing | All buffers | Largest storage buffer |
|---|---:|---|---:|---|
| **96 × 24 × 48** (default) | 110,592 | ⅓ m cubes | 31.5 MiB | droplets 6.10 MiB |
| 128 × 32 × 64 | 262,144 | ¼ m cubes | 56.7 MiB | pressure graph 8.00 MiB |
| 256 × 48 × 8 | 98,304 | 125 × 167 × 2000 mm | 29.4 MiB | droplets 6.10 MiB |

`volumeBufferTable` (`src/volume/grid.ts`) lists the byte size of every buffer for a grid. `main.ts` checks it against the adapter's `maxStorageBufferBindingSize` and `maxBufferSize` **before** creating the device or any buffer, requests exactly the limits it uses (8 storage buffers per stage, as the slice), and re-checks it on every grid change. The panel shows the table under *GPU buffers*. Per cell: velocity 16 B (`vec4f`), T, q 4 B each, the solid mask and leaf area density 4 B each (plus sunlight and ground row per floor cell), canopy water 4 B in `wet` and `accWet` each, eddy viscosity and |ω| 8 B, a coalescence slot 8 B, scatter accumulators 8 + 12 B, pressure graph 32 B. The droplet cap stays at 200,000 (32 B each, plus a 4 B coalescence partner). The extended-physics buffers cost 3.8 MiB on the default grid and are allocated whether or not a term is on, so toggling one never reallocates.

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
| Ground / wall impact | Whole drop to vapor + 12 % of its latent heat, splash `0.22 v` per drop | Impact only wets the ground (splash scaled by drop mass / cell air mass); wet ground evaporates at 5 mm/s × wetness × saturation deficit | `splashVaporizes` → `SPLASH_VAPORIZES` (`apply_wet` / `apply_wet_evaporate`) | A volume hose lands thousands of drops per second on a few cells: the slice's rule cooled the ground 24 K (below wet-bulb) and the unscaled splash fed a 40 m/s ground jet. |
| Water flow | Drops per second per metre of depth | Parcels: each computational drop carries `dropsPerParcel` real drops | `drop_mult` in `dim2.wgsl` (1) / `dim3.wgsl` | A point source spreads its outflow over a circle; it needs ~220 g/s (13 L/min, a hose on full) for a gust the slice gets from a line source. Parcels give that flow inside the same 200,000-drop cap. |

### Checking it

```bash
npm test                           # CPU: operator = −D_f G_f, Galerkin levels, V-cycle settings, voxelizer, glTF, camera, uniform layout (runs in CI)
npm run check:volume -- --shots shots                 # headless Chromium + WebGPU acceptance run (local)
npm run check:volume -- --shots shots --before main   # …plus before | after images against another revision
```

`check:volume` starts a Vite server, opens `volume.html?harness` (offscreen rendering, no frame loop, `window.__wmVolume` API), checks that the glTF colliders are in the mask and that the GPU voxelization equals the CPU reference, runs each experiment for 20 s of sim time, and probes the GPU fields every 2 s. The physics runs draw only the side view; the shots render the full lit yard, paused, at the end of each experiment (orbit view), plus a first-person shot from beside the hose toward the sun and a wind shot (tracers and dust, no mist). `--before REV` checks out `REV` in a temporary git worktree, serves it on its own Vite server, runs the same presets for the same sim time with that revision's harness, and writes `compare-<shot>.png` (before | after). `--quality low|medium|high` picks the render tier for the shots. On a machine without a GPU it uses SwiftShader (`--use-webgpu-adapter=swiftshader`). Set `PLAYWRIGHT_MODULE=/path/to/playwright/index.mjs` if Playwright is installed globally. `--dt 0.0167` doubles the substep for a faster software run.

Last run (SwiftShader, default grid, `--dt 0.0167`, 20 s per experiment, shots at *medium*, `--before 248b224`): **17 / 17 checks pass.** The solver itself is unchanged; its numbers moved slightly from the first volume's (−z front 6.3 m instead of 6.7 m, crown sway 3.5 cm instead of 2.7 cm) because the solids now come from the asset: the back fence is new and the trunks are voxelized from meshes.

| Done when | Measured |
|---|---|
| The yard's solids come from the glTF asset | 9 colliders (3 houses, 5 trunks, the back fence) voxelized on the GPU into 681 solid cells of 110,592; the CPU reference gives the same mask (0 cells differ) |
| Vertical hose: outflow moves in +x and +z along the ground | Ground front (outward speed > 0.15 m/s) reaches 7.0 m in +x, 6.0 m in +z, 6.3 m in −x, 6.3 m in −z by t = 20 s; 0.4 m/s at 2 m; ground 15 K below ambient (wet-bulb) |
| …and the hero tree responds when that front arrives | Gust at the tree's base 0.21 m/s at t = 12 s (4.2 m from the hose). Outward crown sway ≤ 0.34 cm while its base is calm, 3.47 cm after the front arrives |
| Latent heat OFF does not produce that front | Same spray: no front in any direction, no cooling, and the tree is drawn 1.0 cm *toward* the hose (entrainment) instead of pushed away |
| A house stops velocity in 3D as in 2D | Hose aimed at the left house: |u| = 0 in all 681 solid cells and 0 into every solid face; cold air piles against the wall in the side view |
| 60 fps on the default grid on a mid-range GPU | **Not verified: no GPU here.** SwiftShader (CPU) takes ~0.77 s per frame for the solver + bake + side view and seconds per frame for the full yard (grass blades and droplets are the heaviest layers in software), which says nothing about a GPU. On a GPU with `timestamp-query`, the *GPU budget* panel shows each pass group against 16.7 ms: that is the number to check, and *Light → quality* is the knob. |

| Latent heat ON (orbit) | Latent heat OFF (orbit) |
|---|---|
| ![Yard volume, latent heat on: lit spray, tracer streaks spreading along the lawn to the hero tree](public/gallery/volume-latent-on.jpg) | ![Yard volume, latent heat off: the same spray, tracers only in a column over the hose](public/gallery/volume-latent-off.jpg) |
| **First person, beside the hose, toward the sun** | **Wind only: tracers and dust** |
| ![First person: the spray column, the sun with bloom, outflow streaks across the lawn](public/gallery/volume-first-person.jpg) | ![Tracers spreading from the hose and a dust veil lifted from the dry lawn past the wet patch](public/gallery/volume-wind.jpg) |

Before | after (`check:volume --before 248b224`, same preset, same sim time):

![Before: the first volume's temperature ray march; after: the lit yard](public/gallery/compare-volume-latent-on.jpg)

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

**Pass graph.** Each stage is a `ComputePass { module, entry, bindings, dispatch }` (`src/solver/graph.ts`). `bindings` reads a *view* (one half of the vel/T/q ping-pong, one multigrid level), and the scheduler keeps one bind group per (pass, view), built when the buffers change, so nothing is allocated per frame. `src/solver/solver.ts` defines the substep (emit → air_inject → update → [coalescence] → apply → wetness → [canopy] → [surface energy] → [eddy viscosity] → advect → buoyancy → boundaries → divergence → V-cycles → project; a bracketed pass is recorded only while its extended-physics term is on) and the per-frame upload ring; `src/sim/step.ts` and `src/volume/step.ts` keep only their emitter planning (and the slice's tracers).

**Shared parameters.** `src/physics/params.ts` is one schema (label, unit, range, step, default, format) for the parameters both apps share: ambient T and RH, latent heat, obstacles, dt, substeps, pressure cycles, relaxation and damping, and the extended-physics toggles and coefficients (both apps build their **Extended physics** panel from it, `src/ui/physicsExtras.ts`). It provides both apps' defaults (the volume's day is hotter and drier), the sliders' ranges and labels, the decode and clamping of saved states and share links, the shared part of both `Params` uniforms, and the C++ reference's scenario (`check:ref`).

**GPU lifecycle.** `src/gpu/app.ts` (`GpuApp`) owns what both pages used to repeat: adapter and device with the limits the app needs, canvas configuration and resize, `uncapturederror` routing, timestamp-query profiling (the HUD's GPU time per span) and the frame loop, paused while the tab is hidden. **A lost device is recovered without a reload**: the app requests a new device and rebuilds every GPU resource from the current parameters (simulation restarts from t = 0), retrying with backoff. If the device is lost three times within 30 s it stops and the panel offers *Retry*; a validation error stops the loop and offers *Restart GPU*. The harness APIs expose `loseDevice()` to test this.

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
| **Drop-size sorting** | Rosin–Rammler spray: big drops fly farthest and highest, small ones stop near the nozzle and evaporate | — |
| **Spray into the canopy** | Foliage catches the spray and slows the air through the crown; the wet leaves dry slowly | — |
| **Katabatic drain** | Fountain halfway up a 3 m slope: its cold pool drains downhill | — |
| **Sunny afternoon** | Sun-heated lawn, cool shade under trees and houses; thermals break away after 10–20 s | — |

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

### Module layout (`src/`)

```
src/
  main.ts       slice app on GpuApp (thin: resources, frame recording, UI wiring); sliceHarness.ts
  gpu/          GpuApp (device, canvas, device-loss recovery, errors, profiling, frame loop),
                shader compilation, readback, status panel
  solver/       the shared solver: variant (dimension + policies + prelude), pass graph, substep
  physics/      PhysicsParams schema shared by both apps
  sim/          slice: params, fields, solids, droplets, tracers, step (emitter planning), uniforms, presets, state
  render/       overlays, webgpu, fieldDiagnostics, grass, trees, sceneData
  ui/           controls, dom, emitters, presets, share, help
  shaders/      WGSL (?raw imports); modules.ts lists every module; one source per solver stage,
                dim2/dim3 layers, grid + solver helpers; render, tracers, environment;
                yard_common/yard_bind (shared by the yard), yard_sim, yard_mist, vol_scene,
                yard_post, voxelize
  gltf/         minimal GLB/glTF 2.0 reader and writer (no scene graph, no dependencies)
  volume/       yard volume (volume.html): grid + buffer table, params/presets, yardScene (glTF
                asset → meshes + colliders), voxelize (GPU + CPU reference), pressure hierarchy,
                fields, step, scene (renderer), yardUniform, blueNoise, camera, probe, harness, main
test/          Vitest unit tests (CPU pressure checks, solver build, physics schema, GpuApp, params, state, presets, grid,
               camera + input, glTF, voxelizer, yard uniform layout, blue noise)
tools/         Vite plugin that builds scene-shared.js; yardAsset.ts (shared layout → yard.glb)
scripts/       CI checks: validate-wgsl.mjs (Naga), check-ref-parity.mjs;
               volume-acceptance.mjs, parity.mjs (headless WebGPU runs), build-yard-asset.mjs; type-checked via // @ts-check
ref/           C++ scalar reference + golden-value test (CMake)
index.html      app shell (slice); volume.html = yard volume
eslint.config.js  ESLint flat config (TypeScript + browser/Node globals)
vite.config.ts  Vite + Vitest config
public/         prototype.html (legacy), gallery/ (preset schematics), models/yard.glb (the yard asset)
```

### TypeScript quality

Everything TypeScript uses **`strict: true`** plus `noUncheckedIndexedAccess`, `noImplicitOverride`, `exactOptionalPropertyTypes` and `verbatimModuleSyntax` (`tsconfig.json`), ESLint with `@typescript-eslint` (`npm run lint`), and `npm run verify` (lint + typecheck + tests + build). Typed-array indexing in the CPU grid code asserts in-range access with `!`; tests read through the bounds-checked `at()` helper in `test/helpers.ts`. CI runs the same via `.github/workflows/ci.yml`.

### Deploying

`.github/workflows/pages.yml` publishes `dist/` to GitHub Pages on every push to `main` (enable **Settings → Pages → Source: GitHub Actions** once). The build uses relative asset URLs (`base: './'`), so the same `dist/` also works from any static folder or sub-path.

| Area | Module(s) | Notes |
|---|---|---|
| Sim uniforms | `sim/simParamsUniform.ts`, `volume/uniforms.ts`, `physics/params.ts` | 64-byte `Params` layouts documented; match `dim2.wgsl` / `dim3.wgsl`; shared fields written by `writePhysicsUniform` |
| WebGPU helpers | `render/webgpu.ts` | Pipelines, blend targets, readback buffers |
| Diagnostics | `render/fieldDiagnostics.ts` | GPU→CPU field scan for HUD stats |
| Stylized scene | `render/environment.ts`, `shaders/environment.wgsl` | Grass, trees, houses, clouds, mist, ground wetness drawn in WebGPU from the velocity buffer; no CPU readback |
| WGSL imports | `shaders/wgsl.ts` | `WgslSource` branded `?raw` strings |
| DOM | `ui/dom.ts` | Typed `$` / `$input` / `$button` helpers |

**Policy:** no `any` in `src/`; `@ts-expect-error` only when `@webgpu/types` lags the runtime API (document the reason). Remaining follow-ups: typed render/tracer uniform packers (`overlays.ts`, `tracers.ts`), migrate remaining UI files to `ui/dom.ts`.

---

## Roadmap

See open issues: https://github.com/ford442/wind_manager/issues

The garden-hose downdraft observation remains the north star — making the invisible visible and playing with the forces that move the world.
