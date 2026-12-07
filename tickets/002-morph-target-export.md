# 002: Morph-target export (pial → inflated)

Status: done (PR #4)
Needs first: none

## Goal
Each cortex patch GLB carries a glTF morph target named `inflated`, so Unity can animate the cortex from pial to inflated with one blend-shape weight (the voice tool `inflate(amount)`).

## Owns (create or modify only these)
- `mesh_surfaces.py`: new `--morph inflated` option (off by default) and the code behind it
- `tests/test_morph.py`
- `requirements.txt`: only if you add a glTF writer such as `pygltflib` (pin a minimum version)
- `AGENTS.md`: one line under "Run it" showing the new flag

## Reads (don't modify)
- `tests/test_surfaces.py`: `fake_subject`, `lia_affine`. Import them, don't copy them. Write the inflated surface into the fake subject from your own test.
- `mesh_masks.py`: `ras_to_gltf_axes`, `save_outputs`

## Input
A FastSurfer subject folder with `surf/?h.pial` (or `?h.white` with `--surface white`) **and** `surf/?h.inflated`. FreeSurfer writes the inflated surface with the **same vertex count and faces** as pial/white, vertex for vertex. Both are in tkr RAS, mm.

## Output (the contract)
For every `ctx-*.glb` written by `mesh_surfaces.py --morph inflated`:
- The single mesh primitive has `targets: [{ "POSITION": <accessor> }]`, **one** target. `POSITION` holds **displacements** (inflated − base), as glTF requires, in the same frame and units as the base vertices: glTF axes, metres, `origin.json` subtracted. The accessor has `min`/`max` (required by the glTF spec for POSITION).
- `mesh.extras.targetNames = ["inflated"]` (the convention glTFast and three.js read for blend-shape names) and `mesh.weights = [0]`.
- The base mesh (vertices, faces, normals, colours) is byte-for-byte what it is without `--morph`, apart from the added target. Vertex order doesn't change.
- `manifest.json` entries for those patches gain `"morph_targets": ["inflated"]`. Other entries are unchanged.
- `scene.glb` doesn't need the morph (trimesh drops it). Unity loads the per-structure GLBs. Note this in the docstring.

Missing `?h.inflated` with `--morph inflated` → exit with an error naming the missing file. Don't write partial output.

## Behaviour
1. Read the inflated surface for the hemisphere. Check that its vertex count equals the base surface's, or fail with both counts.
2. Transform it exactly like the base surface: `tkr_to_scanner`, minus `origin_mm`, `ras_to_gltf_axes`, then mm → m at export. Reuse the existing code path, don't duplicate the maths.
3. **Without decimation** (`--hemi-faces 0`, the default): the morph vertex for patch vertex `v` is inflated[original index of `v`]. `split_regions` already knows each patch's original vertex indices (`used`).
4. **With decimation:** each surviving vertex takes the inflated position of its **nearest original base vertex** (the same `cKDTree` query that `hemisphere_mesh` already does for labels). Return that index mapping from `hemisphere_mesh` instead of querying twice.
5. Don't recompute normals for the target. POSITION only.

## Tests (`tests/test_morph.py`)
- **Exact delta, undecimated:** fake subject with inflated = pial × 1.3 about the sphere centre. For one patch, read the GLB back (pygltflib or a minimal reader) and check that base + delta equals the expected inflated position in the scene frame within 1e-6 m, vertex count equals the base count, and `extras.targetNames == ["inflated"]`.
- **Decimated:** `--hemi-faces 500`. Every delta equals (inflated[nearest original] − base vertex) within 1e-6 m. Vertex counts match.
- **Manifest:** cortex entries have `morph_targets == ["inflated"]`. Subcortical entries kept from an existing manifest don't have it.
- **Missing inflated:** non-zero exit and an error naming `lh.inflated`.
- **Default unchanged:** without `--morph`, the GLBs have no `targets`.

## Out of scope
Unity code; white→pial or other targets (keep the code general enough for a second name, but only ship `inflated`); separating the hemispheres at the midline (Unity does that); viewer.html support.

## Done when
- `python -m pytest -q tests` passes (all old tests too).
- Reviewer: run on the real subject (`masks/<scan>_fastsurfer`, reviewer's machine), drag a `ctx-lh-*.glb` into a glTF viewer that has a morph slider (e.g. gltf-viewer.donmccurdy.com), and the patch inflates smoothly while staying in place on the hemisphere.
