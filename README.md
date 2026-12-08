# OpenNeuro Project

A brain from a public MRI scan, turned into 3D meshes and placed **life-size on a desk** in a 3D scan of a real room, in Unity. Next: a voice guide you can talk to ("show me the hippocampus") and stereo-EEG electrode-path planning.

It's also a testbed for building with AI agents. Most of the code is written by **Claude Code** and **Devin**, working from tickets with exact output formats and tests that must pass before anything merges.

<p align="center">
  <img src="docs/images/brain-surface.png" width="49%" alt="Cortex split into 31 DKT atlas regions per hemisphere">
  <img src="docs/images/brain-deep.png" width="49%" alt="Deep structures with the cortex hidden: ventricles, thalamus, basal ganglia, hippocampus, brainstem, cerebellum">
</p>
<p align="center"><sub>sub-01 from OpenNeuro: the cortex split into DKT atlas regions (left), and with the cortex hidden, the deep structures (right). Rendered by <code>viewer.html</code>.</sub></p>

## How it works

```
MRI (OpenNeuro, BIDS) ──► Modal: FastSurfer + TotalSegmentator ──► label volumes + cortical surfaces
                                                                            │
                                             Python: marching cubes, smoothing, decimation, glTF
                                                                            ▼
phone video of a room ──► Modal GPU: VGGT ──► TSDF fusion ──► room frame ──► meshes/ (GLB + JSON)
                                                                            │
                                    ┌───────────────────────────────────────┴──────────────┐
                                    ▼                                                      ▼
                          viewer.html (three.js)                           Unity 6 (URP + glTFast)
                                                                  brain on the desk ⇄ voice agent (next)
```

1. **Segment** ([`seg_modal.py`](seg_modal.py)): FastSurfer labels about 100 brain structures (GPU) and builds the cortical surfaces. TotalSegmentator does the body. Both run only inside Modal containers.
2. **Mesh** ([`mesh_masks.py`](mesh_masks.py), [`mesh_surfaces.py`](mesh_surfaces.py)): one GLB per structure (97 in all). Subcortical structures come from the label volume. The cortex is FastSurfer's pial surface split by the DKT atlas, with an optional *inflated* morph target. A `manifest.json` lists each structure's group, hemisphere, colour, volume or area, and centroid.
3. **Room** ([`video_to_scan.py`](video_to_scan.py), [`room_modal.py`](room_modal.py), [`room_geometry.py`](room_geometry.py)):
   - The sharpest frames go to **VGGT** on an L4 GPU. It returns camera poses and depth maps in one forward pass.
   - Open3D TSDF fusion merges the depth maps into a mesh.
   - The room is turned upright, the floor and desk are found, and the scale comes from one tape-measured height.
4. **Unity** ([`unity/`](unity/README.md)):
   - The brain loads at runtime (1 unit = 1 m) and sits on the desk facing the viewer.
   - Every action (highlight, fade, isolate, opacity) goes through one `SceneController`, which the keyboard panel uses now and the voice agent will use later.
5. **Electrode planning** ([`export_volume.py`](export_volume.py), [`trajectory.py`](trajectory.py)): for a straight path from an entry point to a target, it lists every region crossed and flags any path that comes within **3 mm** of a ventricle. The same evaluator exists in Python and C#, and both are checked against one shared golden test file.

## Stack

| Layer | Tools |
|---|---|
| Data | OpenNeuro (BIDS T1w MRI; BIDS iEEG electrodes via [`ieeg.py`](ieeg.py)) |
| Cloud compute | [Modal](https://modal.com): L4 GPUs, container images, volumes, secrets, parallel `.map` |
| Segmentation | FastSurfer, TotalSegmentator |
| 3D reconstruction | VGGT (PyTorch, bf16), Open3D (TSDF / Poisson), ffmpeg |
| Geometry | nibabel, scikit-image, scipy, trimesh, fast-simplification, numpy |
| Formats | glTF/GLB (Git LFS), JSON sidecars (`manifest.json`, `origin.json`, `room.json`) |
| Viewing | three.js ([`viewer.html`](viewer.html)), Unity 6 + URP + glTFast + Input System |
| Voice (in progress) | ElevenLabs Agents with client tools ([`voice/tools.json`](voice/tools.json)) |
| Tests | pytest, NUnit (`dotnet test`) |
| Agents | Claude Code, Devin, under [`AGENTS.md`](AGENTS.md) |

## Working with agents

- **[`AGENTS.md`](AGENTS.md)** holds the shared rules: coordinate frames (glTF axes, metres), conventions, gotchas, what never gets committed.
- **[`tickets/`](tickets/)** is how work gets handed out. Each ticket lists the files it owns, the files it may only read, an exact output contract (JSON shape or function signature), and tests that run on a plain Linux box with no GPU, network or secrets. That lets several agents work in parallel without touching each other's files.
- **Pure C# lives in `unity/Assets/Scripts/Core/`**, with no Unity references, so scene logic (name resolution, view state, quiz, voice-tool routing, trajectories) is tested with `dotnet test` on Linux. MonoBehaviours in `Scene/` stay thin.
- Tickets 001–011 are merged. The tests are the merge gate: **156 Python tests and 182 C# tests**.

## Run it

```bash
pip install -r requirements.txt && modal setup

modal run seg_modal.py                                   # segment every data/**/*_T1w.nii.gz
python mesh_masks.py masks/<scan>_brain.nii.gz meshes/<sub>_brain --exclude-group cortex
python mesh_surfaces.py masks/<scan>_fastsurfer meshes/<sub>_brain

modal run room_modal.py --video data/room/<name>.mov --desk 0.74    # one measured height sets the scale

python3 -m http.server 8000 --bind 127.0.0.1             # then open
# http://127.0.0.1:8000/viewer.html?dir=meshes/<sub>_brain

python sync_unity.py meshes/<sub>_brain                  # then press Play in Unity (see unity/README.md)

python -m pytest -q tests && dotnet test unity-tests
```

The full list of commands is in [`AGENTS.md`](AGENTS.md) → *Run it*, and the roadmap is in [`PLAN.md`](PLAN.md).

## Status

| | |
|---|---|
| MRI → 97 brain meshes, browser viewer | ✅ |
| Room scan pipeline (VGGT → metric room) | ✅ works; reshooting the room for a cleaner scan |
| Unity: brain life-size on a desk, control panel | ✅ (placeholder desk until the new scan) |
| Electrode-path evaluator (Python + C#) | ✅ (Unity planning UI next) |
| Voice guide (ElevenLabs) | 🔜 tools and router done; audio connection next |
| Real sEEG implants from OpenNeuro iEEG datasets | 🔜 |

## Data

The MRI is `sub-01` from a public [OpenNeuro](https://openneuro.org) dataset. Raw scans (`data/`) and segmentations (`masks/`) are never committed. Only the derived meshes are, via Git LFS. The volumes and areas come from automated segmentation of one scan: they are estimates, not medical information.

## License

[MIT](LICENSE)
