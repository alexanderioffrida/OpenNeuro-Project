# AGENTS.md

## What this is
The OpenNeuro Project is an experimental space for me to develop skills in building with agents using a meaningful harness, employing methods such as segmentation, scikit-image, trimesh, vggt, and unity, and using the cloud for tasks with Claude.

## Run it
- Install: `pip install -r requirements.txt` then `modal setup` (one-time login)
- Segment (Modal), for every `data/**/*_T1w.nii.gz`:
  - `modal run seg_modal.py` runs TotalSegmentator (CPU) and FastSurfer `--seg_only` (L4 GPU). `--step total` or `--step brain` runs one.
  - `modal run --detach seg_modal.py --step surf` runs the full FastSurfer pipeline with cortical surfaces (CPU, ~1 h). Needs the `freesurfer-license` Modal secret. Writes `masks/<scan>_fastsurfer/` and a copy to the `openneuro-fastsurfer` Modal volume. Not part of the default `all`.
  - `FASTSURFER_GPU=none` runs the FastSurfer GPU function on CPU instead.
- Mesh:
  - Body: `python mesh_masks.py masks/<scan>_mask.nii.gz meshes/<sub>`
  - Brain, subcortical from the volume and cortex from the surfaces:
    `python mesh_masks.py masks/<scan>_brain.nii.gz meshes/<sub>_brain --exclude-group cortex`
    then `python mesh_surfaces.py masks/<scan>_fastsurfer meshes/<sub>_brain` (`--surface white` for the white-matter surface, `--hemi-faces N` to decimate)
- View: `python3 -m http.server 8000 --bind 127.0.0.1`, then open `http://127.0.0.1:8000/viewer.html?dir=meshes/<folder>`
- Tests: `python -m pytest -q tests`

## Conventions
- Every mask in `masks/` has a `<mask>_labels.json` sidecar (`{"source", "labels": {id: {name, color?}}}`) written by `seg_modal.py`. `mesh_masks.py` reads names and colours from it; `labels.py` holds that logic.
- Segmentation tools live only in Modal images, never locally. Anything the meshing step needs from them (names, colours) goes into the sidecar.
- `manifest.json` entries carry `group` (cortex / subcortical / ventricle / white_matter / cerebellum / brainstem / csf, or null), `hemisphere` and `color`. Volume meshes also carry `voxels` / `volume_ml`. Surface patches carry `area_cm2` / `source` instead.
- Mesh axes follow glTF: +X = patient left, +Y = superior, +Z = anterior, i.e. (x, y, z) = (−R, S, A), in metres (`ras_to_gltf_axes` in `mesh_masks.py`). **This changed on 2026-12-06:** manifests and meshes made earlier that day used (R, S, −A), so left structures had negative x. Re-mesh anything older before comparing centroids.
- Cortex comes from FastSurfer's pial surfaces split by `?h.aparc.DKTatlas.annot` (one patch per region, plus `ctx-?h-medialwall`), not from the volume labels.

## Gotchas
- TotalSegmentator `total_mr` label 50 (`brain`) is the whole intracranial volume, CSF included. ~1,300–1,700 ml is normal. Brain regions come from FastSurfer (`*_brain.nii.gz`).
- `--step brain` uses `--keepgeom`, so `*_brain.nii.gz` shares the T1's voxel grid. `--keepgeom` is incompatible with surfaces, so `--step surf` outputs are in FastSurfer's conformed 1 mm LIA space. Alignment works because every step goes through scanner RAS.
- FreeSurfer surfaces are in tkr RAS, a frame tied to the conformed volume's voxel grid (LIA axes, centre voxel at 0). `tkr_to_scanner` in `mesh_surfaces.py` uses FreeSurfer's general formula, scanner = `orig.affine @ inv(orig.header.get_vox2ras_tkr())` with `mri/orig.mgz`. Don't simplify it to `tkr + c_ras`: that is only right for scans with no tilt, and is about a centimetre off at 12° (`test_tkr_to_scanner_handles_oblique_scans`).
- Scenes line up only if they share an origin. `mesh_masks.py` writes `origin.json` (scanner RAS mm subtracted before the axis swap) into its output folder. `mesh_surfaces.py` reuses the folder's `origin.json`, so run `mesh_masks.py` first. `--origin other/origin.json` puts another scene on the same origin. Body (`meshes/<sub>`) and brain (`meshes/<sub>_brain`) still each have their own origin.
- FastSurfer's `surf/?h.pial` are symlinks to `?h.pial.T1`. Copying or tarring them without following links gives broken files.
- Mesh in millimetres and convert to metres last. Quadric decimation (`fast_simplification`) is much rougher on metre-scale coordinates.
- Modal creates every function in the app on each run, so a GPU function the account can't use blocks the CPU steps too.

## Don't
- Never commit `license.txt` (the FreeSurfer licence) or put it in code. It lives in the `freesurfer-license` Modal secret.
- Never commit `.env`, `data/` (raw OpenNeuro scans) or `masks/` (derived volumes and FastSurfer subject folders). All three are gitignored.
- Don't commit large meshes (e.g. `meshes/*_brain/`, ~20 MB scenes) to plain git; they belong in Git LFS once it's set up.
- Don't install TotalSegmentator or FastSurfer locally to get at their data. Add it to the sidecar on Modal instead.
- Don't hand-edit files in `meshes/`. They're generated; change the scripts and re-mesh.
