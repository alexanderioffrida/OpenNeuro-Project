# 003: BIDS iEEG electrode TSV parser

Status: done (PR #6)
Needs first: none

## Goal
Turn an OpenNeuro BIDS iEEG `*_electrodes.tsv` + `*_coordsystem.json` into `electrodes.json` in our scene frame, grouped into sEEG shafts with a fitted straight line each. Unity draws real implantations from it (voice: `load_implant`, `describe_shaft`), and the trajectory evaluator (ticket 005) checks our planner against real shafts.

## Owns (create or modify only these)
- `ieeg.py` (CLI + importable functions)
- `tests/test_ieeg.py`
- `tests/fixtures/ieeg/`: small hand-written BIDS files (TSV + JSON), no real patient data
- `AGENTS.md`: one line under "Run it"

## Reads (don't modify)
- `mesh_masks.py`: `ras_to_gltf_axes`, `read_origin` (reuse, don't reimplement)
- BIDS spec, iEEG section: `electrodes.tsv` columns `name x y z size` (required), optional `group hemisphere type material manufacturer impedance dimension`. `coordsystem.json` keys `iEEGCoordinateSystem`, `iEEGCoordinateUnits`, `IntendedFor`.

## Input
```
python ieeg.py <sub-X[_ses-Y]_space-Z_electrodes.tsv> <out/electrodes.json> --origin meshes/<sub>_brain/origin.json [--coordsystem path] [--margin-straight-mm 1.5]
```
- The coordsystem file is found next to the TSV by replacing `_electrodes.tsv` with `_coordsystem.json`. `--coordsystem` overrides that.
- `origin.json` comes from the mesh folder of **the same subject's** T1 (made by `mesh_masks.py`).
- Values may be `n/a` (BIDS for missing). Tab-separated. Column order is free.

## Output (the contract)
```json
{
  "source": "sub-01_ses-01_space-ACPC_electrodes.tsv",
  "coord_system": "ACPC",
  "units_in": "mm",
  "frame": "scene glTF metres, origin.json subtracted",
  "assumes": "coordinates are in the T1 used for meshing (scanner RAS)",
  "electrodes": [
    {"name": "LA1", "shaft": "LA", "index": 1, "position_m": [0.0213, -0.0102, 0.0055],
     "size_mm2": 5.0, "type": "depth", "hemisphere": "L"}
  ],
  "shafts": [
    {"name": "LA", "contacts": ["LA1", "LA2"], "n_localised": 12, "straight": true, "fit_rmse_mm": 0.31,
     "tip_m": [..], "outer_m": [..], "direction": [..], "length_mm": 38.5}
  ]
}
```
- `position_m` is null for unlocalised contacts (`n/a`). `size_mm2`, `type` and `hemisphere` are copied when present, else null. Never infer hemisphere from x: the scene origin isn't the midline.
- Shaft fields:
  - `tip_m` / `outer_m`: the lowest- and highest-index localised contacts, **projected onto the fitted line**.
  - `direction`: unit vector tip → outer.
  - `length_mm`: tip → outer.
  - `straight`: `fit_rmse_mm ≤ --margin-straight-mm` (default 1.5) and ≥ 2 localised contacts.
  - For a shaft that isn't straight (grids, strips), set `tip_m`, `outer_m` and `direction` to null.
- Rounding: metres to 4 decimals (0.1 mm), mm to 2.

## Behaviour
1. **Units:** `iEEGCoordinateUnits` `m`, `cm`, `mm` → convert to mm. `pixels` or `n/a` → refuse.
2. **Coordinate systems:**
   - Accept `ScanRAS` and `ACPC` as-is (scanner RAS of the subject's T1). For `ACPC`, add a warning to stderr: it is only right if the meshed T1 is the dataset's ACPC-aligned T1.
   - Refuse `Pixels`, and any template (`MNI*`, `fsaverage*`, `Talairach`, etc.), with "template space: needs registration to the subject (not supported yet)".
   - `Other`: refuse unless `--assume-scanras` is passed.
3. **Scene frame:** `ras_to_gltf_axes(mm − origin_mm) / 1000`.
4. **Shaft and index:** use the `group` column when present and not `n/a`. Otherwise split the name into prefix + trailing integer (`LA12` → `LA`, 12; `RHH10` → `RHH`; `LA'3` → `LA'`). A name without a trailing number becomes a shaft of its own with index 0. Sort contacts by index.
5. **Line fit:** least squares through the localised contacts (SVD of the centred points). The RMSE is the perpendicular distance in mm.
6. Duplicate electrode names → refuse, naming them.

## Tests
- `sEEG` fixture: 2 shafts × 8 contacts on known lines (one through the scene origin, one oblique), `ScanRAS`, mm, with `origin.json` [10, 20, 30]. Check: positions in the scene frame against a hand computation using `ras_to_gltf_axes`; `tip_m` equals contact 1; `length_mm` is right; `straight` is true; RMSE ≈ 0.
- Noisy shaft (±0.3 mm jitter) is still straight. A 4×4 grid fixture (type `grid`, one group) is `straight: false` with null line fields.
- `n/a` contact: `position_m` null, excluded from the fit, `n_localised` = 7.
- Units `m` and `cm` give the same output as `mm`.
- `ACPC` gives the same numbers as `ScanRAS` plus a stderr warning. `MNI152NLin2009cAsym`, `Pixels` and `Other` (without the flag) each exit non-zero with the message above.
- Name parsing: `LA'3`, `RHH10`, `G_12`, `REF` → the right shafts and indices. A `group` column overrides the name prefix.

## Out of scope
Downloading from OpenNeuro, registration, template spaces, Unity drawing, anatomical labels per contact (ticket 005 does that).

## Done when
- `python -m pytest -q tests` passes.
- Reviewer runs it on one real OpenNeuro sEEG subject (reviewer's machine) and the shafts look straight and plausible in `viewer.html` or Unity.
