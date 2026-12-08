"""Turn a brain manifest.json into brain_facts.md: this person's volumes, cortical areas, left/right
asymmetry and ranks, with readable names, for the voice agent's knowledge base.

    python brain_facts.py meshes/sub-01_brain/manifest.json meshes/sub-01_brain/brain_facts.md [--subject sub-01]

Region *function* text is a separate, human-reviewed region_facts.md and is not written here.
"""
import argparse
import json
import sys
from pathlib import Path

DISCLAIMER = (
    "These numbers come from automated segmentation (FastSurfer) of one MRI scan of this person.\n"
    "They are estimates, not a diagnosis, and not medical advice.\n"
    "Volumes are in millilitres (ml); cortical areas are pial-surface areas in square centimetres (cm²)."
)

DASH = "–"

# Volume structures (name without Left-/Right-) whose spoken form isn't just the words of the name.
VOLUME_WORDS = {
    "Inf-Lat-Vent": "inferior lateral ventricle",
    "VentralDC": "ventral diencephalon",
    "3rd-Ventricle": "third ventricle",
    "4th-Ventricle": "fourth ventricle",
    "WM-hypointensities": "white matter hypointensities",
    "Accumbens-area": "nucleus accumbens",
    "Cerebellum-Cortex": "cerebellar cortex",
    "Cerebellum-White-Matter": "cerebellar white matter",
    "Cerebral-White-Matter": "cerebral white matter",
    "Brain-Stem": "brainstem",
    "CSF": "cerebrospinal fluid",
}

# The 31 DKT atlas regions, plus FastSurfer's medial wall patch.
DKT_WORDS = {
    "caudalanteriorcingulate": "caudal anterior cingulate",
    "caudalmiddlefrontal": "caudal middle frontal",
    "cuneus": "cuneus",
    "entorhinal": "entorhinal",
    "fusiform": "fusiform",
    "inferiorparietal": "inferior parietal",
    "inferiortemporal": "inferior temporal",
    "isthmuscingulate": "isthmus cingulate",
    "lateraloccipital": "lateral occipital",
    "lateralorbitofrontal": "lateral orbitofrontal",
    "lingual": "lingual",
    "medialorbitofrontal": "medial orbitofrontal",
    "middletemporal": "middle temporal",
    "parahippocampal": "parahippocampal",
    "paracentral": "paracentral",
    "parsopercularis": "pars opercularis",
    "parsorbitalis": "pars orbitalis",
    "parstriangularis": "pars triangularis",
    "pericalcarine": "pericalcarine",
    "postcentral": "postcentral",
    "posteriorcingulate": "posterior cingulate",
    "precentral": "precentral",
    "precuneus": "precuneus",
    "rostralanteriorcingulate": "rostral anterior cingulate",
    "rostralmiddlefrontal": "rostral middle frontal",
    "superiorfrontal": "superior frontal",
    "superiorparietal": "superior parietal",
    "superiortemporal": "superior temporal",
    "supramarginal": "supramarginal",
    "transversetemporal": "transverse temporal",
    "insula": "insula",
    "medialwall": "medial wall",
}

# Ticket 001's lobe table (NameResolver.Lobes). medialwall is in none of them.
LOBES = {
    "Frontal": ["superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "parsopercularis",
                "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal",
                "precentral", "paracentral"],
    "Parietal": ["superiorparietal", "inferiorparietal", "supramarginal", "postcentral", "precuneus"],
    "Temporal": ["superiortemporal", "middletemporal", "inferiortemporal", "transversetemporal",
                 "entorhinal", "parahippocampal", "fusiform"],
    "Occipital": ["lateraloccipital", "lingual", "cuneus", "pericalcarine"],
    "Cingulate": ["rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate",
                  "isthmuscingulate"],
    "Insula": ["insula"],
}

# Volume groups in section order: (group, section heading, totals label)
VOLUME_GROUPS = [
    ("subcortical", "Subcortical", "Subcortical grey matter ({n} structures)"),
    ("ventricle", "Ventricles", "Ventricles ({n})"),
    ("cerebellum", "Cerebellum", "Cerebellum ({n})"),
    ("white_matter", "White matter", "White matter ({n})"),
    ("brainstem", "Brainstem", "Brainstem ({n})"),
    ("csf", "CSF", "Cerebrospinal fluid ({n})"),
]

PREFIXES = (("ctx-lh-", "left", True), ("ctx-rh-", "right", True), ("Left-", "left", False), ("Right-", "right", False))


def split_name(name):
    """'Left-Hippocampus' -> ('left', 'Hippocampus', False); 'ctx-rh-insula' -> ('right', 'insula', True);
    '3rd-Ventricle' -> (None, '3rd-Ventricle', False)."""
    for prefix, side, cortex in PREFIXES:
        if name.startswith(prefix):
            return side, name[len(prefix):], cortex
    return None, name, False


def base_spoken(base, cortex):
    """The spoken form of a name without its hemisphere: 'Inf-Lat-Vent' -> 'inferior lateral ventricle'."""
    if cortex:
        return DKT_WORDS.get(base, base)
    if base in VOLUME_WORDS:
        return VOLUME_WORDS[base]
    return base.replace("-", " ").replace("_", " ").lower()


def spoken_name(name: str) -> str:
    """'Left-Hippocampus' -> 'left hippocampus'; 'ctx-rh-parsopercularis' -> 'right pars opercularis'."""
    side, base, cortex = split_name(name)
    words = base_spoken(base, cortex)
    return f"{side} {words}" if side else words


def asymmetry(left: float, right: float) -> float:
    """(L - R) / ((L + R) / 2) * 100, in percent. NaN when L + R is 0."""
    mean = (left + right) / 2
    return float("nan") if mean == 0 else (left - right) / mean * 100


def fmt_volume(ml):
    return "" if ml is None else f"{ml:.1f} ml"


def fmt_area(cm2):
    return "" if cm2 is None else f"{int(round(cm2)):,} cm²"


def fmt_asymmetry(left, right):
    if not left or not right:
        return DASH
    a = round(asymmetry(left, right), 1) + 0.0   # + 0.0 turns -0.0 into 0.0
    return f"{a:+.1f}%"


def table(rows, first_column, value, fmt):
    """rows: [(base, cortex, left entry or None, right entry or None)], already sorted."""
    lines = [f"| {first_column} | Spoken name | Left | Right | Asymmetry (L−R) |", "|---|---|---|---|---|"]
    for base, cortex, left, right in rows:
        lv = None if left is None else left.get(value)
        rv = None if right is None else right.get(value)
        lines.append(f"| {base} | {base_spoken(base, cortex)} | {fmt(lv)} | {fmt(rv)} | {fmt_asymmetry(lv, rv)} |")
    return lines


def pair(entries):
    """Paired rows (sorted by base name) and unpaired entries (hemisphere null, sorted by name)."""
    rows, unpaired = {}, []
    for e in entries:
        side, base, cortex = split_name(e["name"])
        if side is None or e.get("hemisphere") is None:
            unpaired.append(e)
            continue
        row = rows.setdefault(base, [base, cortex, None, None])
        row[2 if side == "left" else 3] = e
    ordered = [tuple(rows[b]) for b in sorted(rows, key=lambda b: (b.lower(), b))]
    return ordered, sorted(unpaired, key=lambda e: (e["name"].lower(), e["name"]))


def section(lines, heading, entries, first_column, value, fmt):
    if not entries:
        return
    rows, unpaired = pair(entries)
    lines += ["", heading]
    if rows:
        lines += [""] + table(rows, first_column, value, fmt)
    if unpaired:
        lines.append("")
        lines += [f"- {spoken_name(e['name'])}: {fmt(e.get(value))}" for e in unpaired]


def lobe_of(entry):
    _, base, _ = split_name(entry["name"])
    for lobe, regions in LOBES.items():
        if base in regions:
            return lobe
    return "Other"


def check_manifest(manifest):
    if not isinstance(manifest, list):
        raise SystemExit("manifest: expected a JSON array of entries")
    if not manifest:
        raise SystemExit("manifest: no entries")
    for i, e in enumerate(manifest):
        if not isinstance(e, dict) or not isinstance(e.get("name"), str) or not e["name"]:
            raise SystemExit(f"manifest entry {i}: expected an object with a 'name'")


def build(manifest: list, subject: str) -> str:
    """The Markdown text of brain_facts.md."""
    check_manifest(manifest)
    by_group = {}
    for e in manifest:
        by_group.setdefault(e.get("group"), []).append(e)
    cortex = by_group.get("cortex", [])
    known = {g for g, _, _ in VOLUME_GROUPS} | {"cortex"}
    other = [e for g, es in by_group.items() if g not in known for e in es]

    lines = [f"# Brain facts: {subject}", "", DISCLAIMER, "", "## Totals"]
    for g, _, label in VOLUME_GROUPS:
        entries = by_group.get(g)
        if entries:
            total = sum(e.get("volume_ml") or 0 for e in entries)
            lines.append(f"- {label.format(n=len(entries))}: {total:.1f} ml")
    if cortex:
        # the medial wall is the cut that closes the surface, not cortex, so it is left out of the totals
        area = {side: sum(e.get("area_cm2") or 0 for e in cortex
                          if e.get("hemisphere") == side and split_name(e["name"])[1] != "medialwall")
                for side in ("left", "right")}
        lines.append(f"- Cortex, left hemisphere: {fmt_area(area['left'])}; right: {fmt_area(area['right'])}")

    for g, heading, _ in VOLUME_GROUPS:
        section(lines, f"## {heading}", by_group.get(g, []), "Structure", "volume_ml", fmt_volume)

    if cortex:
        lines += ["", "## Cortex by lobe"]
        for lobe in list(LOBES) + ["Other"]:
            section(lines, f"### {lobe}", [e for e in cortex if lobe_of(e) == lobe], "Region", "area_cm2", fmt_area)

    section(lines, "## Other structures", other, "Structure", "volume_ml", fmt_volume)

    ranks = []
    subcortical = [e for e in by_group.get("subcortical", []) if e.get("volume_ml") is not None]
    if subcortical:
        ordered = sorted(subcortical, key=lambda e: (e["volume_ml"], e["name"]))
        biggest = sorted(subcortical, key=lambda e: (-e["volume_ml"], e["name"]))[0]
        ranks.append(f"- Largest subcortical structure: {spoken_name(biggest['name'])} ({fmt_volume(biggest['volume_ml'])})")
        ranks.append(f"- Smallest: {spoken_name(ordered[0]['name'])} ({fmt_volume(ordered[0]['volume_ml'])})")
    regions = {}
    for e in cortex:
        _, base, _ = split_name(e["name"])
        if base != "medialwall" and e.get("area_cm2") is not None:
            regions[base] = regions.get(base, 0) + e["area_cm2"]
    if regions:
        base = sorted(regions, key=lambda b: (-regions[b], b))[0]
        ranks.append(f"- Largest cortical region (both hemispheres added): {base_spoken(base, True)} "
                     f"({fmt_area(regions[base])})")
    if ranks:
        lines += ["", "## Largest and smallest"] + ranks

    return "\n".join(lines) + "\n"


def default_subject(manifest_path):
    folder = Path(manifest_path).resolve().parent.name
    return folder[: -len("_brain")] if folder.endswith("_brain") else folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", help="a brain manifest.json")
    parser.add_argument("out", help="the brain_facts.md to write")
    parser.add_argument("--subject", help="subject shown in the title (default: the manifest's folder without _brain)")
    args = parser.parse_args(argv)
    if Path(args.out).resolve() == Path(args.manifest).resolve():
        raise SystemExit(f"{args.out}: refusing to overwrite the input manifest")

    try:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SystemExit(f"{args.manifest}: not valid JSON ({e})")
    text = build(manifest, args.subject or default_subject(args.manifest))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out}: {len(manifest)} entries, {len(text.splitlines())} lines")


if __name__ == "__main__":
    main()
