import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from trajectory import affine_inverse, evaluate, lerp, load_volume, round_half_up, trilinear

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "trajectories"
CASES = {c["name"]: c for c in json.loads((FIXTURES / "cases.json").read_text())}
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


@pytest.fixture(scope="module")
def volume():
    return load_volume(FIXTURES / "volume")


def run_case(volume, name, **overrides):
    c = CASES[name]
    kwargs = {"margin_mm": c["margin_mm"], "step_mm": c["step_mm"], **overrides}
    return evaluate(volume, c["entry_m"], c["target_m"], **kwargs)


def test_through_b_region_boundaries(volume):
    r = run_case(volume, "through_B")
    assert [x["label"] for x in r["regions"]] == [2, 17, 2]
    assert r["regions"][1]["name"] == "Left-Hippocampus"
    # entry at voxel i = 5.25; B's nearest-voxel boundaries are at i = 19.5 and 29.5
    assert abs(r["regions"][1]["from_mm"] - 14.25) <= 0.5
    assert abs(r["regions"][1]["to_mm"] - 24.25) <= 0.5
    assert r["regions"][0]["from_mm"] == 0.0 and r["regions"][-1]["to_mm"] == r["length_mm"]
    assert r["length_mm"] == 40.0 and r["flags"] == []
    assert r["target_label"] == "Left-Cerebral-White-Matter"


def test_clear_and_near_ventricle(volume):
    clear, near = run_case(volume, "clear_5mm"), run_case(volume, "near_2mm")
    assert abs(clear["min_ventricle_mm"] - 5.0) <= 0.3 and clear["flags"] == []
    assert abs(near["min_ventricle_mm"] - 2.0) <= 0.3 and near["flags"] == ["ventricle_margin"]


def test_through_ventricle(volume):
    r = run_case(volume, "through_ventricle")
    assert r["flags"] == ["enters_ventricle", "ventricle_margin"]
    assert r["min_ventricle_mm"] == 0.0
    assert [x["name"] for x in r["regions"]] == ["Left-Cerebral-White-Matter", "Left-Lateral-Ventricle",
                                                "Left-Cerebral-White-Matter"]


def test_exits_volume(volume):
    r = run_case(volume, "exits_volume")
    assert r["flags"] == ["target_outside_volume"]
    assert r["target_label"] is None
    assert r["regions"][-1]["to_mm"] < r["length_mm"]  # label-0 samples outside aren't a region


def test_zero_length(volume):
    r = run_case(volume, "zero_length")
    assert r["samples"] == 2 and r["length_mm"] == 0.0
    assert r["regions"] == [{"name": "Left-Cerebral-White-Matter", "label": 2, "from_mm": 0.0, "to_mm": 0.0}]


def test_golden_expected(volume):
    assert set(EXPECTED) == set(CASES)
    for name in CASES:
        assert run_case(volume, name) == EXPECTED[name], name


def test_margin_is_a_parameter(volume):
    assert run_case(volume, "near_2mm", margin_mm=1.5)["flags"] == []
    assert run_case(volume, "clear_5mm", margin_mm=6.0)["flags"] == ["ventricle_margin"]


def test_margin_is_strict(volume):
    exact = run_case(volume, "near_2mm")["min_ventricle_mm"]
    assert run_case(volume, "near_2mm", margin_mm=exact - 1e-6)["flags"] == []


def test_sampling_rule(volume):
    c = CASES["through_B"]
    r = evaluate(volume, c["entry_m"], c["target_m"], step_mm=0.7)
    length = math.dist(c["entry_m"], c["target_m"]) * 1000
    assert r["samples"] == math.ceil(length / 0.7) + 1 and r["step_mm"] == 0.7


def test_unknown_label_name(volume):
    volume.names.pop(17)
    try:
        r = run_case(volume, "through_B")
    finally:
        volume.names[17] = "Left-Hippocampus"
    assert r["regions"][1]["name"] == "label-17"


def test_trilinear_clamps_and_interpolates():
    grid = np.arange(8, dtype=float).reshape((2, 2, 2), order="F")  # value = i + 2j + 4k
    assert trilinear(grid, [0.5, 0.5, 0.5]) == 3.5
    assert trilinear(grid, [-3.0, 0.0, 9.0]) == 4.0  # clamped to (0, 0, 1)
    assert trilinear(grid, [0.25, 1.0, 0.0]) == 2.25


def test_flat_distance_field_interpolates_to_itself():
    grid = np.full((3, 3, 3), 3.0)
    for v in ([0.1, 0.7, 1.3], [0.3, 0.3, 0.3], [1.9, 0.01, 0.99]):
        assert trilinear(grid, v) == 3.0
    assert lerp(3.0, 3.0, 0.7) == 3.0 and lerp(1.0, 2.0, 0.25) == 1.25


def test_last_sample_is_the_target_exactly(volume, monkeypatch):
    import trajectory
    seen = []
    real = trajectory.nearest_voxel
    monkeypatch.setattr(trajectory, "nearest_voxel", lambda vol, v: seen.append(v) or real(vol, v))
    entry, target = [0.0123, -0.0045, 0.0071], [0.0301, 0.0177, -0.0093]
    evaluate(volume, entry, target)
    m = volume.gltf_to_voxel
    assert seen[-1] == [m[r, 0] * target[0] + m[r, 1] * target[1] + m[r, 2] * target[2] + m[r, 3] for r in range(3)]


def test_round_half_up():
    assert round_half_up(0.25, 1) == 0.3 and round_half_up(2.125, 2) == 2.13 and round_half_up(14.04, 1) == 14.0
    assert round_half_up(0.49999999999999994, 0) == 0.0  # floor(y + 0.5) would give 1.0
    assert round_half_up(-0.25, 1) == -0.3


def test_affine_inverse(volume):
    assert np.allclose(volume.gltf_to_voxel, np.linalg.inv(volume.voxel_to_gltf), rtol=0, atol=1e-9)
    assert np.allclose(volume.gltf_to_voxel @ volume.voxel_to_gltf, np.eye(4), rtol=0, atol=1e-12)
    grid = np.array([[-0.001, 0, 0, 0.0425], [0, 0.001, 0, -0.012], [0, 0, 0.001, 0.0335], [0, 0, 0, 1]])
    inv = affine_inverse(grid)
    assert inv[0, 0] == -1000.0 and inv[1, 1] == 1000.0 and inv[2, 2] == 1000.0
    # a scene point at an exact half voxel lands on .5, so floor(v + 0.5) takes the upper voxel
    assert (inv @ grid @ [5.5, 7.5, 9.5, 1.0])[:3].tolist() == [5.5, 7.5, 9.5]
    with pytest.raises(ValueError, match="affine"):
        affine_inverse(np.ones((4, 4)))


def test_fixture_cases_are_robust_to_float_noise(volume):
    """ticket 006 must match expected.json exactly: no sample may sit within 1e-6 voxel of a nearest-voxel
    rounding boundary, and the closest-ventricle sample must win by more than 1e-6 mm (or tie exactly)."""
    for name, c in CASES.items():
        r = run_case(volume, name)
        entry, target = np.array(c["entry_m"]), np.array(c["target_m"])
        dists = []
        for s in range(r["samples"]):
            p = entry + (target - entry) * (s / (r["samples"] - 1))
            v = (volume.gltf_to_voxel @ np.append(p, 1.0))[:3]
            assert np.abs((v - 0.5) - np.round(v - 0.5)).min() > 1e-6, (name, s)
            index = np.floor(v + 0.5).astype(int)
            if np.all(index >= 0) and np.all(index < volume.shape):
                dists.append(trilinear(volume.distance_mm, v))
        best = int(np.argmin(dists))
        for j, d in enumerate(dists):
            assert j == best or d - dists[best] > 1e-6 or (j > best and d == dists[best]), (name, j)


def test_cli_json_matches_evaluate(volume):
    c = CASES["through_B"]
    out = subprocess.run([sys.executable, str(ROOT / "trajectory.py"), str(FIXTURES / "volume"),
                          "--entry", *map(repr, c["entry_m"]), "--target", *map(repr, c["target_m"]), "--json"],
                         check=True, capture_output=True, text=True, cwd=ROOT).stdout
    assert json.loads(out) == EXPECTED["through_B"]
    text = subprocess.run([sys.executable, str(ROOT / "trajectory.py"), str(FIXTURES / "volume"),
                           "--entry", *map(repr, c["entry_m"]), "--target", *map(repr, c["target_m"])],
                          check=True, capture_output=True, text=True, cwd=ROOT).stdout
    assert "Left-Hippocampus" in text and "flags: none" in text


def test_cli_accepts_negative_scientific_notation(volume):
    out = subprocess.run([sys.executable, str(ROOT / "trajectory.py"), str(FIXTURES / "volume"),
                          "--entry", "-1e-05", "0.001", "-2.5E-3", "--target", "-0.01", "-1e-3", "0.002", "--json"],
                         check=True, capture_output=True, text=True, cwd=ROOT).stdout
    assert json.loads(out) == evaluate(volume, [-1e-05, 0.001, -2.5e-3], [-0.01, -1e-3, 0.002])


def test_make_fixtures_reproduces_committed_files(tmp_path):
    subprocess.run([sys.executable, str(FIXTURES / "make_fixtures.py"), "--out", str(tmp_path), "--update-expected"],
                   check=True, cwd=ROOT)
    for rel in ("volume/labels.bin", "volume/ventricle_dist.bin", "volume/volume.json", "cases.json",
                "expected.json"):
        assert (tmp_path / rel).read_bytes() == (FIXTURES / rel).read_bytes(), rel
