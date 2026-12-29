# Physics reference

What the simulation computes. The [README](../README.md) covers running and using it. `scripts/check-ref-parity.mjs` pins formulas on this page to the shaders and `ref/` ([C++ scalar reference](../README.md#c-scalar-reference-npm-run-checkref)).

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

An optional uniform wind through both domains, **off (0 m/s) by default**: with no wind every kernel takes the same branch it always did, and a saved state or link that does not name it loads calm. Set it with **Wind speed** and **Wind from** (the Ambient section, or the yard's Experiment panel), or from [imported weather](../README.md#measure-compare-export). Both travel with share links and replay logs, and presets reset to calm.

**Direction** is meteorological: where the wind blows *from*, in degrees clockwise from north. Solver axes are x east, y up, z south (the yard's back fence is its north side), so a wind of speed V from θ moves the air at

```
u = (−V sin θ, 0, V cos θ)
```

(`windVector`, `src/physics/wind.ts`). The slice is an east–west section seen from the south: it takes only the east component, so a wind from due north or south does nothing there.

**Edges.** A side the wind blows in through is prescribed: air at the wind velocity with ambient T and q. The other open sides stay zero-gradient, and their sponge (8 % off the side-normal velocity per substep) acts only on the departure from the wind, as does the velocity damping, `u ← w + (u − w)(1 − damp · dt)`, so a uniform wind neither decays nor needs a forcing. A reset starts with the wind already blowing in every fluid cell.

**Projection.** The yard's face projection already takes the side cells' own velocity as their flux. The slice's collocated projection keeps the side rows closed, so for a wind those rows carry its flux instead (`side_flux`, `pressure.wgsl`): the wind on the upwind side, and downwind what takes the same air out again. Each y parity is its own system closed at the top, so this balance is what keeps the right-hand side solvable where terrain makes the two side columns unequal. The *max outflow* and *gust front* diagnostics, and the yard probe's fronts, are measured relative to the wind.

**Limits.** The wind is uniform in height (no boundary-layer profile; the floor is free-slip), steady, and has no gusts or turbulence. A change mid-run acts at once on the sides, but the flow takes several seconds to follow (the order of one pass of the wind through the domain: in the slice at 3 m/s the mean is at half speed after about 0.5 s and within 2 % after 5 s); **Reset** starts with it established. Around houses and trees the yard's approximate projection leaves more divergence than in still air, in proportion to the speed.

### Extended physics

These optional terms close the gaps that matter most for the downdraft story: the gust front's eddies, the spray's spread of drop sizes, drops merging, trees that the air has to push through, sloping ground, and a sun-heated afternoon the downdraft has to fight. Each one is a toggle under **Extended physics** (the slice's right panel, the volume's own panel) and is **off by default**: a saved state, link or preset that does not name it runs exactly as before, because a term that is off records no pass and each kernel branch it adds tests a coefficient that is then 0. Each term has a CPU twin in `src/physics/` (unit-tested), golden values in `ref/` (see [C++ scalar reference](../README.md#c-scalar-reference-npm-run-checkref)) and a preset that shows it.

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

The profile (rise H up to 3 m) is voxelized into the solid mask as whole cells (mask value `TERRAIN_ID + 1`). The pressure solve, the walls, advection, tracers and spray therefore treat it like any solid; the scene's objects stand on it, emitters are kept above it, drops that hit it splash on the column's own ground row, and the scene draws it as earth. The four edge columns stay level, so the open side boundaries never copy from a terrain cell. There is no katabatic force: cold air on a slope is denser than the air beside it at the same height, so buoyancy and the pressure solve drain it downhill on their own. Limits: the ground is a staircase of 6 cm steps, which adds some form drag to the drainage flow.

**In the yard volume** (`src/volume/terrain.ts`) the same four profiles, with the same rise, run along the yard's 32 m length (x) and are the same at every z, so the side view is a cross-section of the yard's ground. Flat is the default, and on flat ground every terrain path is skipped: the yard is the glTF asset as authored and the solver computes exactly what it did before (`npm run parity`). One table defines the ground for every consumer: the f32 height at the centre of each (i, k) column of the current grid.

- **Mask**: cell (i, j, k) is ground when its centre is at or below the column's height, `(j + ½) · h_y ≤ H(i, k)` in f32 (one rounded product and a compare, exact on both sides). The GPU pass `voxelize_terrain` (`voxelize.wgsl`) writes it after the colliders and `voxelizeGroundCpu` is its CPU twin; `check:volume` compares the two cell for cell on every grid. Ground cells take mask value 255 (id 254, above every collider id), so the ground wins where a collider reaches into it. They fill the side columns too: every profile is level within 0.1 W of both x ends (more than the three cleared edge columns on every grid), so the open boundaries copy from cells with the same ground.
- **Solver**: the ground is a solid like a house, so the pressure solve, the walls, advection and the tracers need nothing new. The ground layer each pass reads (wet-ground evaporation, the skin, splashes, the probes) is the column's first air row above the terrain (`ground_row`, as in the slice). A drop that hits the ground lands on that row (splash and wetting, as on the floor); one that hits a house or trunk still runs down to its foot. The sun on the skin follows the smooth surface's tilt.
- **Drawn surface**: bilinear between the column centres (`groundAt` in TypeScript, `ground_at` in `yard_bind.wgsl`), level beyond the outermost ones; for these profiles that is exactly the line through the column heights. The ground mesh, grass, dust, mist shadows, the camera and the side view's surface line all read it. The staircase's top in a column is within half a cell of it (⅙ m on the default grid); `check:volume` reads the rendered depth back and compares it with the table.
- **The yard on the ground**: houses, walls, blocks, trunks, imported models and their colliders are raised whole to the lowest ground under them, snapped down to a whole row of the default grid, so a house's uphill side is dug into the slope; a tree's trunk, collider, crown and sway band move together. Nodes tagged `extras.wind.ground: "follow"` (fences and their posts) are cut at the column-centre planes and draped, each vertex raised by the ground under it.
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

Checks: the closures, the starting column and five steps through every branch are golden values (`ref/derive_goldens.py`, `ref/goldens.inc`) for the C++ reference, its WebAssembly build and the TypeScript twin; `test/physics/soil.test.ts` covers bounds, budgets, the starting state and the trends (dry ground never evaporates and stays hot; saturated ground drains, evaporates and stays more than 8 K cooler; a minute of hose soaks dry ground, cools it more than 10 K, and over the next hours the surface water evaporates, the top layer dries and the skin warms back up); `npm run check:gpu` runs the WGSL kernel against the twin in both apps, then the short slice runs (dry, saturated, sprinkler, recovery) and the volume hose run described under [GPU checks](../README.md#gpu-checks-npm-run-checkgpu).

### What is *not* modeled

- Clouds and the microphysics beyond collision–coalescence: condensational growth, breakup, ice; a size-dependent collision efficiency
- RANS closures, wall-damped or dynamic Smagorinsky, backscatter
- Transpiration and roots, lateral water flow below ground and runoff routing (the soil column is one-dimensional, one loam everywhere), cloud shading (the sky is always clear)
- Sloping (cut) cells instead of a staircase of whole ones (see [Terrain](#terrain)), moving obstacles
- A wind profile with height, gusts or turbulent inflow (the [ambient wind](#ambient-wind) is uniform and steady)
- Coriolis, large-scale weather forcing
