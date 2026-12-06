# AGENTS.md

## What this is
The OpenNeuro Project is an experimental space for me to develop skills in building with agents using a meaningful harness, employing methods such as segmentation, scikit-image, trimesh, vggt, and unity, and using the cloud for tasks with Claude.

## Run it
- Install: `pip install -r requirements.txt` then `modal setup` (one-time login)
- Segment (Modal): `modal run seg_modal.py` runs TotalSegmentator on CPU and FastSurfer on an L4 GPU for every `data/**/*_T1w.nii.gz`. `--step total` or `--step brain` runs one.
- Mesh: `python mesh_masks.py masks/<scan>_mask.nii.gz meshes/<sub>` (body) and `python mesh_masks.py masks/<scan>_brain.nii.gz meshes/<sub>_brain` (brain regions)
- Tests: `python -m pytest -q tests`

## Conventions
- Every mask in `masks/` has a `<mask>_labels.json` sidecar (`{"source", "labels": {id: {name, color?}}}`) written by `seg_modal.py`. `mesh_masks.py` reads names and colours from it; `labels.py` holds that logic.
- Segmentation tools live only in Modal images, never locally. Anything the meshing step needs from them (names, colours) goes into the sidecar.
- `manifest.json` entries carry `group` (cortex / subcortical / ventricle / white_matter / cerebellum / brainstem / csf, or null) and `hemisphere` for Unity.

## Gotchas
- TotalSegmentator `total_mr` label 50 (`brain`) is the whole intracranial volume, CSF included. ~1,300–1,700 ml is normal. Brain regions come from FastSurfer (`*_brain.nii.gz`).
- FastSurfer runs with `--keepgeom` so its output shares the T1's voxel grid with the TotalSegmentator mask. Each `mesh_masks.py` run centres meshes on its own mask's centroid, so body and brain scenes are offset from each other.

## Don't
[*hard limits: never commit .env, never touch data/raw/, etc.*]