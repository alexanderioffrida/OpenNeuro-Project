# 009: `brain_facts.md` generator for the voice agent's knowledge base

Status: done (PR #11)
Needs first: none

## Goal
A script that turns a brain `manifest.json` into a short Markdown file of **my** numbers (volumes, areas, left/right asymmetry, ranks), with readable names, ready to upload to the ElevenLabs agent's knowledge base. When the agent says "your left hippocampus is 4.1 ml, about 3% larger than the right", the number comes from here. Region *function* text is a separate, human-reviewed `region_facts.md` and is not part of this ticket.

## Owns (create or modify only these)
- `brain_facts.py`
- `tests/test_brain_facts.py`
- `tests/fixtures/brain_facts/` (a small hand-written manifest)

## Reads (don't modify)
- `meshes/sub-01_brain/manifest.json`: the real input (97 entries); read it, don't copy it into fixtures
- `labels.py`: how `group` and `hemisphere` are assigned
- `tickets/001-unity-manifest-loader.md`: the lobe table (use the same one)
- AGENTS.md → Conventions (manifest fields)

## Input
`manifest.json`: an array of `{label, name, group, hemisphere, color, triangles, centroid_m, volume_ml?, voxels?, area_cm2?, source?, morph_targets?}`. Cortex patches have `area_cm2` and no `volume_ml`. The others have `volume_ml`.

## Output (the contract)
CLI: `python brain_facts.py meshes/sub-01_brain/manifest.json meshes/sub-01_brain/brain_facts.md [--subject "sub-01"]`

Functions:
```python
def spoken_name(name: str) -> str            # "Left-Hippocampus" -> "left hippocampus"; "ctx-rh-parsopercularis" -> "right pars opercularis"
def asymmetry(left: float, right: float) -> float   # (L - R) / ((L + R) / 2) * 100, in percent
def build(manifest: list[dict], subject: str) -> str   # the Markdown text
```

The Markdown, in this order:
```markdown
# Brain facts: sub-01

These numbers come from automated segmentation (FastSurfer) of one MRI scan of this person.
They are estimates, not a diagnosis, and not medical advice.
Volumes are in millilitres (ml); cortical areas are pial-surface areas in square centimetres (cm²).

## Totals
- Subcortical grey matter (16 structures): 52.3 ml
- Ventricles (8): 21.0 ml
- ...
- Cortex, left hemisphere: 1,012 cm²; right: 1,003 cm²

## Subcortical
| Structure | Spoken name | Left | Right | Asymmetry (L−R) |
|---|---|---|---|---|
| Hippocampus | hippocampus | 4.1 ml | 4.0 ml | +2.5% |
...

## Ventricles
(same table shape; unpaired structures such as 3rd-Ventricle get one row with the value under "Left" blank and "Right" blank, and the volume in a "Volume" note column, see Behaviour 4)

## Cortex by lobe
### Frontal
| Region | Spoken name | Left | Right | Asymmetry (L−R) |
...
### Parietal / Temporal / Occipital / Cingulate / Insula

## Largest and smallest
- Largest subcortical structure: ...
- Smallest: ...
- Largest cortical region (both hemispheres added): ...
```

## Behaviour
1. **Spoken names.** Volume structures: drop `Left-`/`Right-` into a leading "left"/"right", replace `-`/`_` with spaces, lowercase, and expand: `Inf-Lat-Vent` → "inferior lateral ventricle", `VentralDC` → "ventral diencephalon", `3rd-Ventricle` → "third ventricle", `4th-Ventricle` → "fourth ventricle", `WM-hypointensities` → "white matter hypointensities", `Accumbens-area` → "nucleus accumbens", `Cerebellum-Cortex` → "cerebellar cortex", `Cerebellum-White-Matter` → "cerebellar white matter", `Cerebral-White-Matter` → "cerebral white matter", `Brain-Stem` → "brainstem", `CSF` → "cerebrospinal fluid". Cortex: `ctx-lh-`/`ctx-rh-` → "left"/"right" plus the DKT region's readable name from a table in the code covering all 31 DKT regions and `medialwall` ("medial wall"), e.g. `caudalanteriorcingulate` → "caudal anterior cingulate", `parsopercularis` → "pars opercularis", `lateralorbitofrontal` → "lateral orbitofrontal", `transversetemporal` → "transverse temporal". An unknown cortex region falls back to the raw name, with no error.
2. **Pairing:** structures pair by the name without its hemisphere prefix. The table row's first column is that base name (`Hippocampus`, `superiorfrontal`). The "Spoken name" column has no hemisphere word.
3. **Numbers:** volumes to 1 decimal (`4.1 ml`), areas to the nearest whole cm² with thousands separators (`1,012 cm²`), asymmetry with a sign and 1 decimal (`+2.5%`, `-0.4%`). If either side is missing or zero, the asymmetry cell is `–`.
4. **Unpaired structures** (hemisphere null: `3rd-Ventricle`, `4th-Ventricle`, `Brain-Stem`, `CSF`, `WM-hypointensities`) go in their group's section as a bullet list *below* that group's table: `- third ventricle: 1.2 ml`.
5. **Sections** follow the manifest's `group`: `subcortical`, `ventricle`, `cerebellum`, `white_matter`, `brainstem`, `csf`, then cortex by lobe (the ticket 001 table). `medialwall` and any region not in a lobe go under `### Other`. Skip a section with no entries. Within a table, rows are sorted by base name.
6. **Totals:** one bullet per group present (sum of `volume_ml`, count), then the cortex area per hemisphere.
7. **Largest/smallest:** by `volume_ml` among `subcortical`, and by left + right `area_cm2` among cortex regions (excluding `medialwall`).
8. Output is deterministic (same input, same bytes), UTF-8, ends with a newline, and has no timestamp.
9. Refuse (`SystemExit` with a clear message) an empty manifest or a file that isn't a JSON array.

## Tests (must pass with `python -m pytest -q tests`)
Fixture `tests/fixtures/brain_facts/manifest.json`, hand-written with about 12 entries: both hippocampi (4.1 / 4.0 ml), both thalami, `3rd-Ventricle`, both lateral ventricles, `Brain-Stem`, `ctx-lh-superiorfrontal` / `ctx-rh-superiorfrontal` (areas), `ctx-lh-insula` only (no right), `ctx-lh-medialwall`, `ctx-rh-madeupregion`.
- `spoken_name` table: the expansions in Behaviour 1, plus the cortex examples.
- `asymmetry(4.1, 4.0)` ≈ 2.469. `asymmetry(0, 0)` and a missing side → shown as `–`.
- `build`: has the disclaimer lines, `| Hippocampus | hippocampus | 4.1 ml | 4.0 ml | +2.5% |`, a `third ventricle: ` bullet, insula's right cell blank with `–` asymmetry, `madeupregion` under `### Other` without crashing, and section order as in Behaviour 5.
- Determinism: building twice gives identical text.
- CLI on the fixture writes the file. Empty `[]` → exits with a message.
- (Reads the real manifest only if present; skip otherwise.) All 97 real entries appear somewhere in the output.

## Out of scope
- `region_facts.md` (function descriptions, which a person writes and reviews)
- Uploading to ElevenLabs, or any network call
- Changing `manifest.json` or `labels.py`

## Done when
- `python -m pytest -q tests` passes, with the output in the PR
- The PR includes the generated `brain_facts.md` for `sub-01` **in the PR description only** (not committed), so the reviewer can read it
