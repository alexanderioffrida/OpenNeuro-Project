# PLAN: room scan → Unity, a brain on the desk, a voice guide, electrode planning

**Goal.** Film a room, reconstruct it with VGGT on a Modal GPU, and open it in Unity at metric scale with the brain of `sub-01` from a public OpenNeuro dataset (`meshes/sub-01_brain`, not my own MRI) sitting life-size on the desk. An ElevenLabs voice agent drives the scene through tools: "show me the hippocampus" → camera turns to it, cortex fades, it's highlighted, the agent explains what it does. It can also set opacity, inflate the cortex, quiz me, and walk me through **stereo-EEG electrode planning**: straight paths from a skull entry point to a target, listing every region crossed and flagging ventricle near-misses. Real implantations from OpenNeuro's BIDS iEEG datasets come later.

**What this is for:** learning VGGT, Modal GPUs, Unity scene setup, voice agents with tools, and working with Devin as a teammate. Educational only, not clinical planning. There's no vessel imaging, and real sEEG planning is driven by avoiding vessels.

**Already true:** brain meshes are glTF axes, metres, one GLB per structure plus `manifest.json` (name, group, hemisphere, colour, volume/area). Cortex is 31 DKT patches per hemisphere from the pial surface. Hippocampus, amygdala, ventricles etc. are volume meshes. So the brain needs **no scale factor** in Unity.

**Decided (2026-12-07):** desktop first (VR is a stretch goal). We write **our own `video_to_scan.py`** rather than depend on Dextra's. The electrode **ventricle margin is 3 mm**, which covers the 1–2 mm the brain naturally shifts between imaging and implantation, plus about 1 mm of voxel error.

```
phone video ─► video_to_scan.py + room_modal.py (Modal GPU) ─► meshes/room/room.glb + room.json (floor y=0, desk)
FastSurfer subject ─► mesh_surfaces.py --morph inflated ─► ctx-*.glb with an "inflated" morph target
*_brain.nii.gz ─► export_volume.py ─► labels.bin + ventricle_dist.bin + volume.json (voxel→Unity matrix)
T1 ─► head surface ─► head.glb (entry points get picked on it)
OpenNeuro iEEG ─► ieeg.py ─► electrodes.json (shafts, contacts, scene coords)
                                   │
                                   ▼
      unity/ (Unity 6.3 LTS, URP, glTFast)  Room · DeskAnchor · Brain · Head · SceneController
                                   ▲ client tools                    ▲ server tools (webhooks)
                     ElevenLabs agent (Unity SDK)  ──────────────►  Modal web endpoints
```

---

## Roles: who does what

| | Does | Doesn't |
|---|---|---|
| **Me (+ Claude)** | The learning parts: film, run VGGT, build the Unity scene by hand, configure the ElevenLabs agent, review every PR | Grind out parsers and exporters with a clear spec |
| **Devin** | Well-scoped tickets: own files, fixtures, stated output format, tests that run on Linux with no GPU, Unity editor or secrets | Touch Modal secrets, the FreeSurfer licence, `data/`, `masks/`, Unity scenes/`.meta` files |
| **Modal** | GPU (VGGT), long CPU jobs (FastSurfer surf), fan-out with `.map` (many iEEG subjects, frame-count sweeps, entry-point sweeps), small web endpoints for agent server tools | Hold anything that has to run during a live conversation, unless it's a warm endpoint |
| **ElevenLabs** | Voice, turn-taking, tool choice, explanations from a reviewed knowledge base | Compute geometry. Unity and Modal return facts and the agent narrates them |

---

## Phase 0: Film the room (≈15 min)

A video has no scale, so `video_to_scan.py` takes it from **one measured height**: the ceiling (`--ceiling`) or the desk top (`--desk`). Tape-measure both: one sets the scale and the other checks it.
- Hold the phone upright (up is estimated from the cameras and refined from the floor).
- Walk slowly round the room's edge for 60–90 s, pointing inward. Show floor and ceiling (the script refuses the video without both). Circle the desk from 3–4 angles.
- Use lots of light, lock exposure if you can, and move slowly (blur is the main failure). No people, mirrors, or screens with anything private.
- Save to `data/room/<name>.mov` (gitignored).

## Phase 1: VGGT on Modal → `meshes/room/` (learn: VGGT, GPU sizing)

**Our own `video_to_scan.py`**, written from scratch (Dextra's repo has no license, so don't copy from it). It's three files, so the GPU part stays small and the geometry stays testable:

| File | Who | Does |
|---|---|---|
| `room_geometry.py` | Devin, ticket **007** | pure numpy: estimate up, find floor/ceiling/desk, scale from a measured height, centre the room. Output: one similarity transform + a report |
| `video_to_scan.py` | me | ① **frames:** decode at a few fps and keep the **sharpest frame in each of N time windows** (Laplacian variance), not blindly even frames. ② **VGGT** under bf16 autocast, using **depth + camera heads** (the VGGT authors report these as more accurate than the point-map head). ③ **fusion:** confidence filter, then **TSDF integration** (Open3D) with voxel ≈ median depth / 200. Rooms are open shells, which Poisson tends to balloon, and TSDF keeps vertex colour. Poisson stays as a fallback flag. ④ `room_geometry` → upright, metric, floor at y = 0. ⑤ decimate **in mm** then back to m (AGENTS.md gotcha), write GLB with vertex colours + `room.json` |
| `room_modal.py` | me | Modal wrapper, in the style of `seg_modal.py`. Image: Python 3.11, `ffmpeg libgl1 libgomp1 git`, torch, open3d, VGGT at a pinned commit. A `vggt-weights` Volume at `HF_HOME` caches the ~5 GB checkpoint (VGGT-1B weights are non-commercial, which is fine for learning) |

- **GPU:** VGGT's published figures (bf16) are ~11 GB at 50 frames and ~21 GB at 100. Default **L4, 48 frames**, with `--gpu L40S/A100` as fallback. Log peak memory and timings to `room.json`.
- **Up direction:** average the cameras' up axes over **all** frames (the phone is held roughly upright the whole time, which is sturdier than trusting frame 1), then refine it from the dominant horizontal surface normals.
- **Modal for scale, part 1:** `--sweep 24,48,72,96` runs one `.map` across frame counts in parallel and writes a table of memory, time, and desk-height error. That's the fastest way to *learn* how VGGT scales.
- **Done when:** `room.json` desk height is within ~3 cm of the tape measurement, and `viewer.html?dir=meshes/room` looks like my room.

## Phase 2: Unity scene, room + brain at life size (learn: scene setup)

Unity runs on my Mac. Cloud sessions and Devin can write and compile-check C#, but can't open the editor.
- `unity/` in this repo, **Unity 6.3 LTS** (the ElevenLabs Unity SDK needs 6.3+; Dextra's project uses 6000.3.30f1), Universal 3D (URP), `com.unity.cloud.gltfast`. Add a Unity `.gitignore` and LFS for `unity/**/*.glb`.
- **First by hand:** drop `room.glb` in at the origin and put a 1 m cube beside the desk (1 unit = 1 m). Copy the brain GLBs + manifest in with a `sync_unity.py` (never hand-edit generated meshes) and parent them under `Brain` at scale 1.
- **Axes check:** glTFast negates X on import, so expect Unity **+X = patient right, +Y = superior, +Z = anterior**. Verify that `Left-Caudate` lands at negative X. Rotate `Brain` (yaw only) to face the chair.
- **Scripts:** `ManifestLoader` (ticket 001), `BrainPlacer` (brain's lowest bound sits on `DeskAnchor` from `room.json`, optionally on a 2 cm plinth), `OrbitCamera` (`FocusOn(target)` with a smooth turn), and **`SceneController`**: the one API that keyboard, inspector buttons and the voice agent all call.
- **Done when:** the brain sits on the desk at real size facing the chair, and every SceneController method works from the keyboard.

## Phase 3: Voice guide, core tools (learn: ElevenLabs agents)

- **Transport:** the official **ElevenLabs Unity SDK** (`io.elevenlabs.agents`, git URL install, Unity 6.3+). It handles mic, playback and client-tool dispatch in-engine. Fallback: Dextra's pattern, a voice window relaying tool calls to Unity over `ws://localhost`. *Unverified:* elevenlabs.io was blocked from the cloud session, so check the install URL and handler signatures in the docs first.
- **Two kinds of tools:** **client tools** run in Unity (anything that changes the scene). **Server tools** are webhooks to Modal endpoints (heavy compute such as entry-point sweeps, and anything you want logged).
- **Knowledge base:** `brain_facts.md`, generated from `manifest.json` (sub-01's volumes and areas), plus a **reviewed** `region_facts.md` with 2–3 sentences per DKT region and subcortical structure: function, a clinical association, neighbours. Draft with an LLM, then check against a textbook before upload. That's what "explains what the region does" draws on.
- **Prompt rules:** always call a tool before talking about a structure. Speak in short turns. Volumes come from automated segmentation of one scan. Not medical advice.
- **Keys:** no API key in Unity or git. Use a public agent while learning, then signed URLs from a Modal endpoint, with the key in a Modal secret. Note: sub-01's structure names and volumes get sent to ElevenLabs.

**Tool set** (every tool returns a short factual string the agent can say; unknown names return the closest matches):

| Tool | Type | Params | Effect |
|---|---|---|---|
| `highlight_region` | client | `region` | **Composite:** camera turns to it, occluders fade (cortex → 0.15 if the target is deep), pulse + label. Returns name, group, hemisphere, volume/area, and a facts key |
| `set_opacity` | client | `target`, `alpha` | target = structure, group, `hemisphere:left`, `all` |
| `show` / `hide` / `isolate` | client | `target` | visibility |
| `inflate` | client | `amount 0–1` | blends cortex pial → inflated (Phase 4) |
| `quiz_start` | client | `scope?` (group/lobe/region) | Unity picks a region, highlights it **unlabelled**, and keeps the answer and score |
| `quiz_answer` | client | `guess` | returns correct/incorrect + the true name. The agent then explains |
| `plan_trajectory` … | client | see Phase 5 | electrode planning |
| `suggest_entries` | server | `target` | Modal sweep (Phase 5) |
| `reset_scene` / `get_scene_state` | client | – | reset; what's visible/focused/planned |

Name resolution ("left hippocampus" → `Left-Hippocampus`, "superior frontal" → both `ctx-?h-superiorfrontal`, lobes → DKT groups) lives in **one** pure-C# function with tests (ticket 001).

**Done when:** "show me the hippocampus" makes the camera turn, the cortex fade, the hippocampus pulse, and the agent explain it with sub-01's volume.

## Phase 4: Inflate (morph targets)

FastSurfer's full `--step surf` run already writes `surf/?h.inflated`, which has the **same vertices and faces** as `?h.pial`. So "inflated" is a glTF morph target on each cortex patch, and Unity (glTFast → blend shapes) drives it with one weight.
- `mesh_surfaces.py --morph inflated` (ticket 002) adds a target per patch. With decimation, each kept vertex takes the inflated position of its nearest original pial vertex (the same KD-tree lookup already used for labels).
- Inflated hemispheres overlap at the midline. Unity also slides each hemisphere ±X by `amount × k`.
- **Done when:** "inflate the brain" animates the cortex smoothly and region colours stay on their regions.

## Phase 5: Electrode planning, sEEG-style (the "operations")

**Model:** an electrode is a straight segment from an **entry** point on the head surface to a **target** point. Evaluating it means sampling every 0.5 mm along the segment and reporting:
- **length** (mm), and **regions crossed, in order** (label run-lengths: name, entry depth, exit depth)
- **minimum distance to any ventricle** (the manifest's `ventricle` group: lateral, inferior-lateral, 3rd, 4th, choroid plexus) and the depth where it happens. **Flag** if under `margin_mm` = **3 mm**. Natural brain shift is 1–2 mm, and the distance map is accurate to about half a voxel.
- later flags (not in the first tickets): crosses a sulcus/CSF, angle to the skull normal > 30°

**Data, computed once in Python, used by Unity:**
- `export_volume.py` (ticket 004): from `masks/<scan>_brain.nii.gz`, crop to the brain and write `labels.bin` (uint16) and `ventricle_dist.bin` (mm, from a Euclidean distance transform on the ventricle labels), plus `volume.json` with `shape`, the `labels` map, and **`voxel_to_gltf` and `voxel_to_unity` 4×4s** (scanner RAS → minus `origin.json` → glTF axes → metres; Unity's also negates X). All the frame logic lives in one tested place, so Unity only does `inverse(matrix) * point`.
- **Head surface** for picking entry points: threshold + fill + marching cubes on the T1, meshed into the brain scene's origin (`--origin meshes/sub-01_brain/origin.json`). It's a new small step in `mesh_masks.py` or a sidecar script.
- **Reference implementation** `trajectory.py` (Python, ticket 005) + **shared JSON fixtures** (`tests/fixtures/trajectories/`: a small synthetic volume, cases, and a golden `expected.json`). The Unity `TrajectorySampler.cs` (ticket 006) must match the same fixtures. That cross-language contract test catches axis and frame bugs.

**Unity:** click the head to set the entry (MeshCollider raycast). Pick the target from a region name (its centroid, or the deepest voxel of that label) or by click. Draw a cylinder (0.8 mm, the usual sEEG diameter) with contact rings every 3.5 mm. Colour it green or red by the flags, and turn on a ventricle ghost when flagged.

**Voice tools:** `plan_trajectory(target, entry?)`, `move_entry(direction, mm)`, `evaluate_trajectory()`, `clear_trajectories()`. "Run me through electrode placement" is a guided script in the prompt: choose a target, the agent proposes an entry, evaluates it, explains what the path crosses, then I adjust.

**Modal for scale, part 2:** `suggest_entries(target)` sweeps thousands of candidate entry points over the head surface in parallel and scores them (ventricle margin, length, angle, sulci crossed), returning the top 3. Exposed as an ElevenLabs **server tool** at a Modal web endpoint.

**Done when:** "plan an electrode to the left hippocampus" draws a path, lists the regions it crosses, and says "it passes 2.1 mm from the left lateral ventricle, which is under my 3 mm margin".

## Phase 6: Real implantations from OpenNeuro BIDS iEEG

BIDS iEEG gives `*_electrodes.tsv` (`name x y z size …`) + `*_coordsystem.json` (`iEEGCoordinateSystem`, `iEEGCoordinateUnits`), often alongside a T1w.
- **Candidates to verify** (OpenNeuro was blocked from the cloud session): ds004100 (HUP epilepsy iEEG, SEEG + ECoG) and ds003029 (multicenter epilepsy iEEG). The criteria are sEEG, a T1w, and electrodes in a T1-aligned space (ACPC/scanner-style) rather than template-only.
- `ieeg.py` (ticket 003) → `electrodes.json`, grouped into shafts.
- **Modal for scale, part 3:** run `seg_modal.py` (brain + surf) across those subjects' T1s with `.map`. That's N one-hour FastSurfer runs in parallel instead of in a row.
- Uses: (a) see a real implantation in Unity, (b) **validate the planner**: fit a line per shaft and run `trajectory.py` on it. Its region list should agree with the dataset's contact labels where they're provided. (c) Template-space electrodes onto *my* brain needs registration, which is a later step.
- Voice: `load_implant(dataset, subject)`, `describe_shaft(name)`.

## Phase 7: stretch
VR (Quest/OpenXR, walking up to the desk). A guided tour (lobes → ventricles → deep grey matter). Body scan standing in the room. A LiDAR room scan to compare against VGGT.

---

## Working with Devin

**Setup (once):** connect Devin to this GitHub repo with a branch-per-ticket and PR workflow. Make sure it reads `AGENTS.md`, or paste it into Devin's Knowledge if it doesn't. Its machine needs `pip install -r requirements.txt` and the .NET 8 SDK. **No Modal token, no FreeSurfer licence, no ElevenLabs key.** If a ticket seems to need one, it's scoped wrong.

The rules are in **AGENTS.md → "Tickets"**, and the tickets are in **`tickets/`** (template: `tickets/000-template.md`):

| # | Ticket | Needs first |
|---|---|---|
| 001 | Unity manifest loader + name resolver (pure C#, `dotnet test`) | – |
| 002 | Morph-target export (`mesh_surfaces.py --morph inflated`) | – |
| 003 | BIDS iEEG electrode TSV parser (`ieeg.py`) | – |
| 004 | Label volume + ventricle distance export (`export_volume.py`) | – |
| 005 | Trajectory evaluator, Python reference (`trajectory.py`) | 004 |
| 006 | Trajectory evaluator in C#, must match 005's golden file | 001, 005 |
| 007 | Room geometry for our `video_to_scan.py` (`room_geometry.py`) | – |
| 008 | `room.json` reader + desk anchor in Unity's frame, scale warnings (pure C#) | – |
| 009 | `brain_facts.md` generator for the agent's knowledge base (`brain_facts.py`) | – |
| 010 | Quiz state machine (pure C#) | – |
| 011 | Voice tool definitions (`voice/tools.json`) + router (pure C#) | – |

001–007 are done. 008–011 own separate files and can run in parallel. Review loop: Devin opens a PR → run `/code-review` on it here → I check the result by eye → merge → tick the ticket's status line.

---

## Order and parallel tracks
```
me:     P0 film → P1 video_to_scan + VGGT → P2 Unity by hand → P3 voice core → P5 planning UI → P6 implants
devin:  001–004, 007  →  005  →  006 (done)  ·  008, 009, 010, 011 (now)
modal:  frame sweep (P1) · surf for iEEG subjects (P6) · suggest_entries endpoint (P5)
```

## Open questions
1. Should CSF / sulcus crossings get their own flag later, or just be listed as regions?
2. iEEG: should I pick the dataset once OpenNeuro is reachable, or do you have one in mind?

## Risks
- **Room scale** hangs on one measured height. Scale from the ceiling, check against the desk (or the reverse). `room.json` reports both heights, so a disagreement shows up.
- **Frame bugs** between the volume, surfaces, Unity and BIDS coordinates. Mitigation: one `voxel_to_unity` matrix, the shared Python/C# fixtures, and the Left-Caudate-at-negative-X check.
- **Morph targets after decimation** are approximate. If it looks bad, export cortex undecimated (Phase 4 default).
- **Agent hallucinating anatomy:** keep facts in the reviewed KB, have tools return numbers, and tell the prompt to say "I don't know".
- **Mesh size:** brain ~20 MB + room ~15–30 MB is fine for desktop. Decimate harder for Quest.
