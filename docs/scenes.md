# Scenes and the scene editor

What the wind hits is data: a list of objects that both apps rasterize into the solver's solid mask. **Edit scene** (under the canvas of `index.html` and `volume.html`) changes it while the sim runs or is paused.

## The scene

`src/scene/objects.ts` defines one typed list, `params.scene`:

| Object | Slice | Yard |
|---|---|---|
| house | walls and a gable roof | the same, any footprint and angle |
| wall, block | a rectangle; blocks may hang above the ground | a box, at any angle |
| fence | a thin rectangle | a row of boards, draped over the ground |
| tree | a trunk (the crown is drawn, not solid) | a trunk and a drag crown |
| model | – | an imported `.glb`, by reference |

`null` means the built-in layout, which is never written into a link; the first edit replaces it with a list. Lists are immutable, so undo is a list of lists, and lengths are rounded to 0.1 mm once, so a saved scene comes back exactly.

**Capacities instead of fixed counts.** A scene holds up to 64 objects (`MAX_OBJECTS`, `MAX_SOLIDS` in `common.wgsl`), 16 trees and 4 imported models in the yard. The slice's shapes are a storage buffer with a runtime count; each object has two wetness slots. The yard takes up to 254 colliders. An edit past a limit is refused, with the reason under the canvas.

## Editing

| | Slice | Yard |
|---|---|---|
| Mouse, one finger | drag to move, handles to resize, **Wall brush** to paint | drag to move over the ground, round handle to turn (5° steps, Shift 0.5°) |
| Keys on the focused canvas | `N` / `P` select, arrows move (Shift: 0.5 m), `[` `]` width, `-` `=` height, `H` `W` `F` `T` `B` add, `D` duplicate, `Delete`, `Ctrl+Z` / `Ctrl+Shift+Z`, `Esc` | the same, and `,` `.` turn |
| Panel | exact numbers, examples (windbreak, courtyard, street canyon), undo / redo, default scene | the same, and import with its scale and solid parts |

While editing, the emitters (slice) and the camera (yard) only get the pointer where no object is. A brush stroke becomes as few blocks as cover it.

**Rules the editor keeps.** Objects stay two cells clear of the slice's open sides and three of the yard's (one more row at the top), because the boundary pass copies from the cells next to the edge. In the slice an object keeps its height when it is moved up a hill; where it reaches the open rows it is cut, and the panel says so. An edit rewrites the mask, and with it the coarse pressure levels, before the next step; wind inside a new solid is removed, and air where a solid was starts at rest.

**Thinner than a cell.** The grid cannot hold a 5 cm fence in ⅓ m cells: it becomes one cell thick, so it blocks more than is drawn, and a gap between two objects can close or stay open with the grid. The panel names every object thinner than a cell on the current grid, and every one that ended up with no cell at all.

## Importing a model (yard)

Drop a `.glb` (or a self-contained `.gltf`) on the yard, or use **Import .glb…**. Units are metres, y up. A model larger than the yard is scaled down to fit. Each part (a node with a mesh) can be made solid or left open; parts tagged `extras.wind.solid` start as the file says, untagged files start all solid. A closed part at least a cell thick is filled; a thin or open part becomes a shell one cell thick, which lets air through only at its openings.

The file is untrusted. `readModel` (`src/volume/models.ts`) and the reader (`src/gltf/gltf.ts`) refuse it, leaving the scene as it was, when it

- is larger than 16 MB, or has more than 5,000 nodes, 200 parts, 100,000 triangles or 300,000 vertices;
- points to another file or URL: nothing is ever fetched;
- needs an extension the reader does not have (Draco, meshopt), or has an index, offset or count out of range;
- would take more colliders or voxelizer work than one update allows.

What is read but not used (textures, skins, animations, lines) is listed in the panel. Not supported: textures, moving parts, a model's own lights.

## Saving

| | Scene | Imported models |
|---|---|---|
| Link, replay link | yes | named; the page that opens the link says which file is missing, outlines its place, and fills it in when the same file is dropped |
| **Export JSON** (yard) | yes | yes, whole |

Links and files from before scenes load the default layout. A replay link holds the edits made during the run and repeats them at the same frames.

## How the yard is voxelized

`src/volume/sceneYard.ts` turns the scene into the same meshes and colliders as the `yard.glb` asset, placed on the ground by `placeYard`. `voxelize.wgsl` and its CPU twin `voxelizeCpu` snap vertices to 1/64 of a cell and decide with integers, so they agree cell for cell and neighbouring triangles leave no gap between them, whatever the angle.

## Checking it

```bash
npm run check:scene                   # both apps; -- --only slice|yard, --shots DIR
```

`scripts/scene-acceptance.mjs` edits both pages with mouse, touch and keyboard in headless Chromium, compares the GPU masks with the CPU's on every grid, runs edited, imported and sealed scenes under wind and spray (fields finite, no wind into a solid face), restores scenes from links, files and a replay link, and feeds the importer malformed and oversized files. The default scenes are covered by `npm run parity`.
