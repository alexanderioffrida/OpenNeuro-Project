import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from labels import group, hemisphere, parse_lut, read_labels, sidecar_path, write_labels

ROOT = Path(__file__).resolve().parents[1]

LUT = """\
#No. Label Name:                            R   G   B   A
0   Unknown                                 0   0   0   0
17  Left-Hippocampus                        220 216 20  0
53  Right-Hippocampus                       220 216 20  0
1028 ctx-lh-superiorfrontal                 20  220 160 0
"""


def test_sidecar_path_strips_compound_suffix():
    assert sidecar_path("masks/a_mask.nii.gz") == Path("masks/a_mask_labels.json")
    assert sidecar_path("masks/a_brain.mgz") == Path("masks/a_brain_labels.json")


def test_parse_lut_keeps_present_ids_and_inverts_alpha():
    labels = parse_lut(LUT, keep={17, 1028})
    assert labels == {17: {"name": "Left-Hippocampus", "color": [220, 216, 20, 255]},
                      1028: {"name": "ctx-lh-superiorfrontal", "color": [20, 220, 160, 255]}}


def test_labels_round_trip_with_int_keys(tmp_path):
    write_labels(tmp_path / "x.json", {50: {"name": "brain"}}, source="test")
    assert read_labels(tmp_path / "x.json") == {50: {"name": "brain"}}


@pytest.mark.parametrize("name, side", [
    ("Left-Hippocampus", "left"), ("ctx-rh-insula", "right"), ("kidney_left", "left"),
    ("Brain-Stem", None), ("brain", None),
])
def test_hemisphere(name, side):
    assert hemisphere(name) == side


@pytest.mark.parametrize("label, name, expected", [
    (1028, "ctx-lh-superiorfrontal", "cortex"),
    (17, "Left-Hippocampus", "subcortical"),
    (28, "Left-VentralDC", "subcortical"),  # contains "Vent" but is not a ventricle
    (4, "Left-Lateral-Ventricle", "ventricle"),
    (14, "3rd-Ventricle", "ventricle"),
    (2, "Left-Cerebral-White-Matter", "white_matter"),
    (8, "Left-Cerebellum-Cortex", "cerebellum"),
    (16, "Brain-Stem", "brainstem"),
    (24, "CSF", "csf"),
    (50, "brain", None),
])
def test_group(label, name, expected):
    assert group(label, name) == expected


def test_mesh_masks_uses_sidecar_names_and_colours(tmp_path):
    data = np.zeros((40, 40, 40), np.int16)
    data[5:15, 10:30, 10:30] = 17   # +x voxels sit on the patient's left in a LAS-like affine below
    data[25:35, 10:30, 10:30] = 53
    affine = np.diag([-1.0, 1.0, 1.0, 1.0])  # x index increases toward patient left
    mask = tmp_path / "s_brain.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), mask)
    write_labels(sidecar_path(mask), parse_lut(LUT, keep={17, 53}), source="test")

    out = tmp_path / "meshes"
    subprocess.run([sys.executable, str(ROOT / "mesh_masks.py"), str(mask), str(out)], check=True, cwd=ROOT)

    manifest = {m["name"]: m for m in json.loads((out / "manifest.json").read_text())}
    assert set(manifest) == {"Left-Hippocampus", "Right-Hippocampus"}
    left = manifest["Left-Hippocampus"]
    assert (left["label"], left["group"], left["hemisphere"]) == (17, "subcortical", "left")
    assert left["color"] == [220, 216, 20, 255]
    assert (out / "Left-Hippocampus.glb").exists() and (out / "scene.glb").exists()
