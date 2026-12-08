# Unity scene (Phase 2)

Unity 6.6 (Backup 6.3 LTS), Universal 3D (URP). 1 unit = 1 m. The brain loads at runtime from `Assets/StreamingAssets/meshes/<folder>/`, which `sync_unity.py` fills from `meshes/`.

## One-time setup (on the Mac)

1. **Create the project files.** Unity Hub won't create a project in a folder that isn't empty, and `unity/` already holds the scripts. So:
   - Hub → New project → **Universal 3D**. Location: the repo root. Name: `unity-tmp`.
   - Quit Unity, then from the repo root:
     ```
     rsync -a --exclude Library unity-tmp/ unity/ && rm -rf unity-tmp
     ```
   - Hub → Add → Add project from disk → `unity/`. Open it.
2. **Packages** (Window → Package Manager → + → Add package by name):
   - `com.unity.cloud.gltfast`
   - `com.unity.nuget.newtonsoft-json`

    The Input System comes with the URP template. If Unity asks to enable the new input backends, say yes.
3. **Meshes:** from the repo root, `git lfs pull` then `python sync_unity.py meshes/sub-01_brain`.
4. The Console should show no compile errors. `Assets/Scripts/Core` is the pure C# from the tickets, and `Assets/Scripts/Scene` is the Unity glue.

## Build the scene by hand (`Assets/Scenes/Desk.unity`)

| GameObject | How | Settings |
|---|---|---|
| `Floor` | 3D Object → Plane | position 0,0,0 (a plane is 10 × 10 m at scale 1) |
| `Desk` | 3D Object → Cube | position 0, 0.37, 0; scale 1.6, 0.74, 0.8. This is a placeholder for the scanned room's desk. |
| `DeskAnchor` | Create Empty (**not** a child of Desk, which is scaled) | position 0, 0.74, 0 |
| `Chair` | Create Empty | position 0, 0, -0.9 (where you'd sit) |
| `Ruler` | Cube | scale 0.1, 1, 0.1, beside the desk. A 1 m check by eye. |
| `Brain` | Create Empty, scale 1 | add **BrainLoader** (folder `sub-01_brain`) and **BrainPlacer** (Desk Anchor → DeskAnchor, Face Towards → Chair) |
| `Main Camera` | existing | position 0, 1.2, -0.9, rotation 30, 0, 0; add **OrbitCamera** |
| `Scene` | Create Empty | add **SceneController** (Brain, Orbit) and **ScenePanel** |

Press Play. The brain loads (a few seconds), sits on the desk facing the chair, and the camera glides to frame it.

## Checks (Phase 2 done when)

- **Size:** the brain is about 0.17 m long, front to back, next to the 1 m ruler. BrainPlacer logs the size.
- **Axes:** select `Brain/subcortical/Left-Caudate` before any rotation (set Face Towards empty, Extra Yaw 0, and press Play). Its bounds centre is at **negative X** (glTFast negates X, so Unity +X = patient right). The brain's front is +Z.
- **Panel:** `left hippocampus` + Enter (camera turns, cortex fades, it pulses), `ventricles` → Isolate, `cortex` + opacity 0.3 → Set, `hipocampus` (suggestions), Esc (reset). Drag to orbit, scroll to zoom.

## Later

- Swap the placeholder `Desk` for `room.glb` (`python sync_unity.py meshes/room`) and set `DeskAnchor` from `room.json`.
- The voice agent's client tools call `SceneController`'s methods and say the strings they return.
