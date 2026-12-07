"""Build the synthetic trajectory fixtures: a 48^3 oblique label volume and the test cases.

  python tests/fixtures/trajectories/make_fixtures.py [--out DIR] [--update-expected]

Writes volume/ (via export_volume.write_volume) and cases.json. --update-expected also rewrites
expected.json from trajectory.evaluate. Only do that deliberately: ticket 006's C# tests compare against it.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from export_volume import ventricle_distance, voxel_to_gltf_matrix, write_volume  # noqa: E402
from labels import group  # noqa: E402

N = 48
ORIGIN_MM = [12.5, -20.0, 33.0]
NAMES = {2: "Left-Cerebral-White-Matter", 4: "Left-Lateral-Ventricle", 17: "Left-Hippocampus"}
B_BOX = (slice(20, 30), slice(20, 30), slice(20, 30))  # region B voxels, label 17
SLAB_K = slice(36, 40)                                 # ventricle voxels k = 36..39, all i and j
TILT_DEG = 10.0
STEP_MM, MARGIN_MM = 0.5, 3.0

# entry / target as voxel coordinates (continuous). Offsets of 0.25 keep every sample away from the
# nearest-voxel rounding boundary at .5, and paths that would sit at a constant ventricle distance lean
# 0.25 voxel toward it, so the closest sample is unique. Float noise then can't change a label or
# min_ventricle_at_mm between implementations (test_fixture_cases_are_robust_to_float_noise checks both).
CASES = {
    "through_B": ((5.25, 25, 24.75), (45.25, 25, 25)),         # A -> B -> A; B boundaries at i = 19.5 and 29.5
    "clear_5mm": ((5.25, 10, 30.75), (40.25, 10, 31)),         # along the slab, ending 5 voxels from k = 36
    "near_2mm": ((5.25, 10, 33.75), (40.25, 10, 34)),          # the same, 2 voxels from the slab
    "through_ventricle": ((10, 10, 10.25), (10, 10, 45.25)),   # crosses the slab
    "exits_volume": ((10.25, 10, 9.75), (60.25, 10, 10)),      # target beyond i = 47
    "zero_length": ((10, 10, 10), (10, 10, 10)),
}


def affine():
    """1 mm voxels, rotated 10 degrees about the scanner x axis, with an offset."""
    t = np.radians(TILT_DEG)
    a = np.eye(4)
    a[:3, :3] = [[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]
    a[:3, 3] = [-30.0, -15.0, 5.0]
    return a


def build_labels():
    labels = np.full((N, N, N), 2, np.uint16)
    labels[B_BOX] = 17
    labels[:, :, SLAB_K] = 4
    return labels


def scene_m(voxel_to_gltf, voxel):
    return [float(c) for c in (voxel_to_gltf @ np.append(np.asarray(voxel, float), 1.0))[:3]]


def build(out, update_expected=False):
    out = Path(out)
    labels = build_labels()
    ventricles = [l for l, name in NAMES.items() if group(l, name) == "ventricle"]
    voxel_to_gltf = voxel_to_gltf_matrix(affine(), (0, 0, 0), ORIGIN_MM)
    write_volume(out / "volume", labels, ventricle_distance(labels, ventricles, (1.0, 1.0, 1.0)),
                 voxel_to_gltf=voxel_to_gltf, voxel_size_mm=(1.0, 1.0, 1.0), label_names=NAMES,
                 ventricle_labels=ventricles, source="tests/fixtures/trajectories/make_fixtures.py",
                 origin_mm=ORIGIN_MM)
    cases = [{"name": name, "entry_m": scene_m(voxel_to_gltf, entry), "target_m": scene_m(voxel_to_gltf, target),
              "margin_mm": MARGIN_MM, "step_mm": STEP_MM} for name, (entry, target) in CASES.items()]
    (out / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    if update_expected:
        from trajectory import evaluate, load_volume
        volume = load_volume(out / "volume")
        expected = {c["name"]: evaluate(volume, c["entry_m"], c["target_m"], c["margin_mm"], c["step_mm"])
                    for c in cases}
        (out / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="output folder (default: this folder)")
    parser.add_argument("--update-expected", action="store_true", help="also rewrite expected.json")
    args = parser.parse_args()
    build(args.out, args.update_expected)


if __name__ == "__main__":
    main()
