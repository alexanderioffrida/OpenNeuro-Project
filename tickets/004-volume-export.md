# 004: Label volume + ventricle distance export

Status: done (PR #3)
Needs first: none

## Goal
Export the brain label volume and a "distance to the nearest ventricle" map as small binary files with one matrix to the scene frame. The trajectory evaluators (Python 005, C# 006) then sample them without any NIfTI or axis logic of their own.

## Owns (create or modify only these)
- `export_volume.py` (CLI + importable `export_volume(...)` and `write_volume(folder, labels, distance, ...)`)
- `tests/test_volume.py`
- `.gitattributes`: add `meshes/**/*.bin filter=lfs diff=lfs merge=lfs -text`
- `AGENTS.md`: one line under "Run it"

## Reads (don't modify)
- `mesh_masks.py`: `ras_to_gltf_axes`, `read_origin`
- `labels.py`: `read_labels`, `sidecar_path`, `group` (the **ventricle set is every label whose `group(label, name) == "ventricle"`**; don't hard-code ids)

## Input
```
python export_volume.py masks/<scan>_brain.nii.gz meshes/<sub>_brain/volume --origin meshes/<sub>_brain/origin.json [--margin-vox 10]
```
`*_brain.nii.gz` is an integer label volume (FastSurfer aparc.DKTatlas+aseg, T1 voxel grid, possibly oblique and anisotropic), with its `_labels.json` sidecar.

## Output (the contract)
Folder with three files:
- `labels.bin`: uint16 label per voxel.
- `ventricle_dist.bin`: uint16, distance from the voxel centre to the nearest ventricle voxel centre in **units of 0.1 mm**. 0 inside a ventricle. Clamped to 65535.
- `volume.json`:
```json
{
  "shape": [nx, ny, nz],
  "layout": "x-fastest (Fortran order), little-endian",
  "labels_file": "labels.bin", "labels_dtype": "uint16",
  "distance_file": "ventricle_dist.bin", "distance_dtype": "uint16", "distance_scale_mm": 0.1,
  "voxel_size_mm": [sx, sy, sz],
  "voxel_to_gltf": [[...4x4...]],
  "voxel_to_unity": [[...4x4...]],
  "labels": {"17": "Left-Hippocampus", "...": "..."},
  "ventricle_labels": [4, 5, 14, 15, 31, 43, 44, 63],
  "crop_offset_vox": [i0, j0, k0],
  "source": "masks/..._brain.nii.gz",
  "origin_mm": [..]
}
```
- `voxel_to_gltf` maps **cropped** voxel indices (i, j, k, 1) to the scene frame of `manifest.json`: glTF axes, metres, `origin.json` subtracted. It includes the crop offset, the NIfTI affine, `ras_to_gltf_axes` and ×0.001.
- `voxel_to_unity` = diag(−1, 1, 1, 1) · `voxel_to_gltf` (glTFast negates X on import).
- Byte index of voxel (i, j, k) = `i + nx·(j + ny·k)`.
- `labels` lists only labels present in the crop, from the sidecar. 0 isn't listed.

## Behaviour
1. Crop to the bounding box of `labels > 0`, grown by `--margin-vox` (default 10) and clipped to the volume.
2. Distance: `scipy.ndimage.distance_transform_edt(~ventricle_mask, sampling=voxel_size_mm)`, computed on the crop. With no ventricle voxels, fail with a clear error.
3. Refuse a non-integer label image. Values > 65535 → refuse.
4. Print the shape, the file sizes, and the minimum and maximum of each axis in the scene frame.

## Tests (`tests/test_volume.py`, synthetic only)
Build a 40×36×32 NIfTI in a temp dir with an **oblique, anisotropic** affine (12° tilt, voxels 1.0 × 1.2 × 0.9 mm, as in `tests/test_surfaces.py::lia_affine` style), containing:
- a "Left-Hippocampus" (17) box
- a "Left-Lateral-Ventricle" (4) slab
- some zero border

Write a matching `_labels.json` and an `origin.json`. Then check:
- **Frame:** for 3 voxels, `voxel_to_gltf @ [i,j,k,1]` equals `ras_to_gltf_axes(affine @ [i+i0, j+j0, k+k0, 1] − origin)/1000` within 1e-9. `voxel_to_unity` has negated X.
- **Layout:** reading `labels.bin` back with `np.fromfile(...).reshape(shape, order="F")` reproduces the cropped labels. File sizes are `prod(shape)·2` bytes.
- **Distance:** inside the slab it's 0. At a voxel known to be d mm from the slab along one axis, it's d within 0.1 mm.
- **Crop:** the margin is respected and clipped at the volume edge.
- `ventricle_labels == [4]` (from `labels.group`, not hard-coded). A volume without ventricles fails.

## Out of scope
Trajectories, Unity loading, head/scalp meshes, compression.

## Done when
- `python -m pytest -q tests` passes.
- Reviewer runs it on `masks/sub-01_ses-mri_T1w_brain.nii.gz`. Then, for `Left-Hippocampus`, the mean of its voxels pushed through `voxel_to_gltf` is within ~2 mm of `centroid_m` in `meshes/sub-01_brain/manifest.json`.
