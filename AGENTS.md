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
  - `--morph inflated` adds an `inflated` glTF morph target to every `ctx-*.glb` (needs `surf/?h.inflated`), e.g. `python mesh_surfaces.py masks/<scan>_fastsurfer meshes/<sub>_brain --morph inflated`
- Volume (labels + ventricle distance for trajectory checks): `python export_volume.py masks/<scan>_brain.nii.gz meshes/<sub>_brain/volume --origin meshes/<sub>_brain/origin.json`
- Electrodes (BIDS iEEG → scene frame + fitted sEEG shafts): `python ieeg.py <sub>_space-<X>_electrodes.tsv meshes/<sub>_brain/electrodes.json --origin meshes/<sub>_brain/origin.json`
- Trajectory (regions crossed + ventricle margin, scene-frame metres): `python trajectory.py meshes/<sub>_brain/volume --entry x y z --target x y z [--json]`
- Room scan (VGGT on Modal, L4): `modal run room_modal.py --video data/room/<name>.mov --ceiling <m>` (or `--desk <m>`; one tape-measured height sets the scale) writes `meshes/room/` (`room.glb` for Unity, `scene.glb` + `manifest.json` for the viewer, `room.json`, and `vggt.npz`, VGGT's raw output, gitignored). `--sweep 24,48,72,96` compares frame counts in parallel; `--gpu L40S` if an L4 runs out of memory.
 - Re-fuse without the GPU (CPU, seconds): `modal run room_modal.py --refuse meshes/room --trunc 8 --conf-percentile 60 --voxel-divisor 120 --out meshes/room/t8` reruns fusion, room geometry and output from `vggt.npz` (same scale as the scan unless `--ceiling`/`--desk`). `python video_to_scan.py meshes/room/vggt.npz meshes/room/t8 ...` does the same locally if `open3d` is installed.
- View: `python3 -m http.server 8000 --bind 127.0.0.1`, then open `http://127.0.0.1:8000/viewer.html?dir=meshes/<folder>`
- Unity: `python sync_unity.py meshes/sub-01_brain` copies the GLBs and JSON into `unity/Assets/StreamingAssets/meshes/` (gitignored), then press Play in Unity. Project setup and scene layout: `unity/README.md`.
- Tests: `python -m pytest -q tests` and `dotnet test unity-tests` (.NET 8 SDK)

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

## Tickets (Devin and other agents)
Work handed to another agent is a ticket in `tickets/NNN-name.md` (template: `tickets/000-template.md`; the overall plan is `PLAN.md`).
- **Scope:** create or modify only the files under the ticket's **Owns** list. Read anything under **Reads**, but don't change it. If the work needs another file changed, stop and say why in the PR instead of changing it.
- **Contract:** the ticket's **Output** section (JSON shape, file layout, function or C# signature) is the interface other tickets build on. Match it exactly. If it's wrong or ambiguous, say so in the PR and don't quietly change it.
- **Tests must run on a plain Linux box** with `pip install -r requirements.txt` and the .NET 8 SDK: no GPU, no Unity editor, no network, no Modal token or secrets. Use small fixtures under `tests/fixtures/` (or `unity-tests/fixtures/`), made by hand or by a committed script. Never use `data/`, `masks/` or real scans.
- **One ticket per branch and PR**, named `ticket/NNN-short-name`. The PR description restates the ticket's **Done when** and pastes the test output. Leave the ticket's `Status:` line for the reviewer to update.
- **Pure C# lives in `unity/Assets/Scripts/Core/`.** No `UnityEngine` references there, so `unity-tests/` (a plain `dotnet test` NUnit project that compiles those files) can test it. C# must compile under Unity 6: C# 9 at most (`LangVersion 9.0`), no implicit usings, no file-scoped namespaces, no `System.Text.Json` (use Newtonsoft.Json). Unity glue (MonoBehaviours) lives in `unity/Assets/Scripts/Scene/` and stays thin: scene logic goes in `Core/Scene/ViewState.cs`, and every scene action (keyboard panel, inspector, voice tools) goes through `SceneController`.
- **Frames:** Python tickets work in the scene frame used by `manifest.json`: glTF axes, metres, after subtracting `origin.json` (`ras_to_gltf_axes` and `read_origin` in `mesh_masks.py`). Reuse those helpers rather than reimplementing them. Unity's frame differs only by negated X (glTFast's import), and that conversion happens in Unity glue code, not in `Core/`.
- **Electrode planning margin:** flag a trajectory that comes within **3 mm** of any `ventricle`-group label (1–2 mm natural brain shift plus voxel error). Keep it a parameter (`margin_mm=3.0`), not a hard-coded constant inside the maths.
- Don't copy code from other repositories (for example `changxlu/nychackathon`, which has no licence). Write from the ticket's spec.

## Don't
- Never commit `license.txt` (the FreeSurfer licence) or put it in code. It lives in the `freesurfer-license` Modal secret.
- Never commit `.env`, `data/` (raw OpenNeuro scans) or `masks/` (derived volumes and FastSurfer subject folders). All three are gitignored.
- Don't commit large meshes (e.g. `meshes/*_brain/`, ~20 MB scenes) to plain git; they belong in Git LFS once it's set up.
- Don't install TotalSegmentator or FastSurfer locally to get at their data. Add it to the sidecar on Modal instead.
- Don't hand-edit files in `meshes/`. They're generated; change the scripts and re-mesh.
