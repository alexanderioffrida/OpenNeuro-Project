# 007: Room geometry for our own video_to_scan.py

Status: done (PR #9)
Needs first: none

## Goal
A VGGT reconstruction comes out in an arbitrary frame and scale: the first camera's frame, with no gravity and no units. This ticket writes the pure-numpy step that turns it into a real room: +Y up, floor at y = 0, metric scale from one tape-measured height, footprint centred, and the desk found. `video_to_scan.py` (written separately; it does frames, VGGT and fusion) calls this on its fused mesh, and Unity places the brain on the desk from the report.

Write it from this spec. Don't copy or adapt code from other repositories (AGENTS.md → Tickets).

## Owns (create or modify only these)
- `room_geometry.py`
- `tests/test_room_geometry.py`

## Reads (don't modify)
- `mesh_masks.py`: only to follow the repo's style. No functions are needed from it.

## Input
```python
room_frame(vertices, faces, cam_positions, cam_up, *, ceiling_m=None, desk_m=None,
           desk_range_m=(0.55, 1.0)) -> dict
apply(transform, vertices) -> vertices
```
- `vertices` (N×3 float), `faces` (M×3 int): the fused mesh in VGGT's world frame (OpenCV convention: right-handed, the first camera at the origin looking +Z with image-down +Y). Normals aren't given. Compute face normals from the winding; the fusion step orients faces so their normals point toward the cameras.
- `cam_positions` (K×3), `cam_up` (K×3): each camera's centre and its **image-up** direction (−Y camera axis) in the same frame.
- Exactly one of `ceiling_m` or `desk_m` sets the scale. Pass neither → refuse ("a video has no scale; measure the ceiling or desk height").

## Output (the contract)
```json
{
  "transform": [[...4x4...]],
  "scale": 1.87,
  "up_in": [0.02, -0.99, 0.11],
  "floor_m": 0.0,
  "ceiling_m": 2.61,
  "ceiling_found": true,
  "desk": {"height_m": 0.74, "center_m": [0.8, 0.74, -1.2], "size_m": [1.4, 0.7], "yaw_deg": 12.0, "area_m2": 0.95},
  "scaled_from": "ceiling",
  "check": {"desk_height_m": 0.74, "ceiling_height_m": 2.61},
  "bbox_m": [[xmin, 0.0, zmin], [xmax, ymax, zmax]]
}
```
- `transform` is a **similarity** with a proper rotation (det > 0, no mirror): input frame → metres, +Y up, floor at y = 0, footprint (x, z) bounding box centred on 0. The output stays right-handed, so it's directly glTF.
- `desk` is null if no candidate is found. `ceiling_m` is null and `ceiling_found` false when no ceiling is visible: that's allowed when scaling from the desk, and an error when scaling from the ceiling.
- `check` reports whichever height was not used for scale, so the user can compare it with the tape measure.

## Behaviour
1. **Up:**
   - Start from the mean of `cam_up` (normalised).
   - Refine 3 times: take the faces whose normal is within 25°, then 15°, then 8° of ±up (both floor-like and ceiling-like). Set up = the area-weighted mean of those normals, with ceiling-like ones flipped. Then normalise.
   - Fail if fewer than 2 % of the total area is horizontal ("could not find a floor").
2. **Rotation:** the minimal rotation taking up → +Y (Rodrigues). Yaw is left as is.
3. **Heights:**
   - Take a histogram of horizontal faces' heights along up (area-weighted, bin = 1 % of the vertical extent).
   - **Floor:** the lowest bin cluster whose normals face **up** holding ≥ 15 % of the largest cluster's area.
   - **Ceiling:** the highest cluster whose normals face **down** with the same threshold.
4. **Scale:**
   - From the ceiling: `ceiling_m / (ceiling − floor)`.
   - From the desk: before the scale is known, the desk is the **largest-area** up-facing horizontal patch above the floor cluster (grouped as in step 6). Area ranking doesn't depend on scale, so a chair seat loses to the desk. Then scale = `desk_m / (desk − floor)`.
5. **Translate:** floor → y = 0, then centre the (x, z) bounding box of all vertices on 0.
6. **Desk (after scaling):**
   - Take up-facing horizontal faces with height in `desk_range_m`.
   - Group them into connected patches (faces sharing vertices, or a 2 cm grid flood fill).
   - The desk is the patch with the largest area, if ≥ 0.15 m².
   - `height_m` = area-weighted mean height.
   - `size_m` / `yaw_deg` = the minimum-area rectangle of the patch's (x, z) points, long side first. Yaw is about +Y, of the long side from +X.
7. Everything is numpy/scipy only: no open3d, torch or trimesh needed for this file (trimesh is allowed in tests to build meshes).

## Tests (`tests/test_room_geometry.py`, synthetic)
Build a box room 4.0 × 3.0 m, ceiling 2.6 m, with a 1.4 × 0.7 m desk top at 0.74 m rotated 12°, plus a 0.45 m chair seat. Normals face inward/up toward the room centre. Then apply a **random similarity** (random rotation incl. tilt, scale 0.3–3, offset) to get the "VGGT frame". Give 20 cameras around the room at 1.5 m height with up ≈ true up + 5° noise.
- `ceiling_m=2.6`: floor 0 ± 1 mm, desk `height_m` 0.74 ± 0.01, `size_m` (1.4, 0.7) ± 0.02, `yaw_deg` ±1° (modulo 180), `check.desk_height_m` reported, det(rotation) > 0.
- `desk_m=0.74` (scaling from the desk): `ceiling_m` 2.6 ± 0.03.
- The chair seat isn't picked as the desk. The desk isn't picked as the floor.
- No ceiling faces (an open-top room) + `ceiling_m` → clear error. + `desk_m` → works, `ceiling_found` false.
- Neither or both scale arguments → error. Fewer than 2 % horizontal area → "could not find a floor".
- `apply(transform, v)` matches the transform applied by hand.

## Out of scope
Frame extraction, VGGT, fusion, GLB writing, Modal. `video_to_scan.py` and `room_modal.py` are written by the project owner.

## Done when
- `python -m pytest -q tests` passes. `room_geometry.py` imports only numpy/scipy.
- Reviewer runs it on the first real scan, and `check` agrees with the tape measure within ~3 cm.
