"""Label-ID sidecars: map segmentation IDs to names, colours, hemisphere and group.

A mask `X.nii.gz` (or `X.mgz`) may have a sidecar `X_labels.json`:
    {"source": "...", "labels": {"17": {"name": "Left-Hippocampus", "color": [220, 216, 20, 255]}}}
`color` is optional. The sidecar is written on Modal, where the segmentation
tools are installed, so meshing never needs TotalSegmentator or FreeSurfer locally.
"""
import json
from pathlib import Path

MASK_SUFFIXES = (".nii.gz", ".nii", ".mgz")

# FreeSurfer subcortical grey-matter structures, without the Left-/Right- prefix
SUBCORTICAL = {"Thalamus", "Thalamus-Proper", "Caudate", "Putamen", "Pallidum",
               "Hippocampus", "Amygdala", "Accumbens-area", "VentralDC"}


def mask_stem(path):
    name = Path(path).name
    for suffix in MASK_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return Path(path).stem


def sidecar_path(mask_path):
    return Path(mask_path).with_name(mask_stem(mask_path) + "_labels.json")


def write_labels(path, labels, source):
    """labels: {id: {"name": str, "color": [r, g, b, a]?}}"""
    body = {"source": source, "labels": {str(k): v for k, v in sorted(labels.items())}}
    Path(path).write_text(json.dumps(body, indent=2))


def read_labels(path):
    body = json.loads(Path(path).read_text())
    return {int(k): v for k, v in body["labels"].items()}


def parse_lut(text, keep=None):
    """Parse a FreeSurferColorLUT.txt: `id name r g b a` per line, where FreeSurfer's
    a is transparency (0 = opaque). Returns {id: {"name", "color": rgba, 255 = opaque}}."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 6 or not parts[0].isdigit():
            continue
        label = int(parts[0])
        if keep is not None and label not in keep:
            continue
        r, g, b, a = (int(p) for p in parts[2:6])
        out[label] = {"name": parts[1], "color": [r, g, b, 255 - a]}
    return out


def hemisphere(name):
    lower = name.lower()
    if lower.startswith(("left-", "ctx-lh-", "lh-")) or lower.endswith("_left"):
        return "left"
    if lower.startswith(("right-", "ctx-rh-", "rh-")) or lower.endswith("_right"):
        return "right"
    return None


def group(label, name):
    """Coarse anatomical group for FreeSurfer-style labels; None for anything else."""
    if 1000 <= label < 3000 or name.startswith("ctx"):
        return "cortex"
    base = name.split("-", 1)[1] if name.startswith(("Left-", "Right-")) else name
    if base in SUBCORTICAL:  # before the ventricle check: "VentralDC" contains "Vent"
        return "subcortical"
    if "Vent" in name or "choroid-plexus" in name:
        return "ventricle"
    if "Cerebellum" in name:
        return "cerebellum"
    if "White-Matter" in name or "WM-hypointensities" in name:
        return "white_matter"
    if name == "Brain-Stem":
        return "brainstem"
    if name == "CSF":
        return "csf"
    return None
