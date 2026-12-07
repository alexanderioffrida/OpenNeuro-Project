import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ieeg import TEMPLATE_ERROR, fit_line, load_electrodes, split_name
from mesh_masks import ras_to_gltf_axes, read_origin

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "ieeg"
SEEG = FIXTURES / "sub-01_space-ScanRAS_electrodes.tsv"
GRID = FIXTURES / "sub-01_space-Other_electrodes.tsv"
ORIGIN = FIXTURES / "origin.json"
ORIGIN_MM = read_origin(ORIGIN)


def ras_mm(name):
    """The fixture's hand-written positions: LA from the scene origin toward -R in 3.5 mm steps,
    RHH oblique in (2, 1, 2) mm steps."""
    shaft, k = name.rstrip("0123456789"), int(name.lstrip("LARH")) - 1
    return np.array([10 - 3.5 * k, 20, 30]) if shaft == "LA" else np.array([40 + 2 * k, 5 + k, 12 + 2 * k])


def copy_with(tmp_path, src, system="ScanRAS", units="mm", scale=1.0, edit=None):
    """Copy a fixture with another coordinate system / units (coordinates multiplied by `scale`)."""
    name = src.name.replace("space-ScanRAS", f"space-{system}").replace("space-Other", f"space-{system}")
    lines = src.read_text().splitlines()
    header = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        cells = dict(zip(header, line.split("\t")))
        for k in ("x", "y", "z"):
            if cells[k] != "n/a":
                cells[k] = repr(float(cells[k]) * scale)
        if edit:
            edit(cells)
        rows.append("\t".join(cells[h] for h in header))
    tsv = tmp_path / name
    tsv.write_text("\n".join(["\t".join(header)] + rows) + "\n")
    (tmp_path / name.replace("_electrodes.tsv", "_coordsystem.json")).write_text(
        json.dumps({"iEEGCoordinateSystem": system, "iEEGCoordinateUnits": units}))
    return tsv


def run(tsv, out, *extra):
    return subprocess.run([sys.executable, str(ROOT / "ieeg.py"), str(tsv), str(out), "--origin", str(ORIGIN), *extra],
                          cwd=ROOT, capture_output=True, text=True)


def by_name(items):
    return {i["name"]: i for i in items}


def test_seeg_fixture_positions_and_shafts():
    result = load_electrodes(SEEG, ORIGIN_MM)
    assert result["source"] == SEEG.name and result["coord_system"] == "ScanRAS" and result["units_in"] == "mm"
    assert result["frame"] == "scene glTF metres, origin.json subtracted"
    electrodes = by_name(result["electrodes"])
    assert len(electrodes) == 16
    for name, e in electrodes.items():
        expected = ras_to_gltf_axes((ras_mm(name) - ORIGIN_MM)[None])[0] / 1000
        assert np.allclose(e["position_m"], expected, atol=5e-5)
    assert electrodes["LA1"]["position_m"] == [0.0, 0.0, 0.0]          # the scene origin
    assert electrodes["LA2"]["position_m"] == [0.0035, 0.0, 0.0]       # 3.5 mm toward patient left = +X
    assert electrodes["RHH1"] == {"name": "RHH1", "shaft": "RHH", "index": 1,
                                  "position_m": [-0.03, -0.018, -0.015],   # (-(40-10), 12-30, 5-20) mm
                                  "size_mm2": 5.0, "type": "depth", "hemisphere": "R"}

    shafts = by_name(result["shafts"])
    assert list(shafts) == ["LA", "RHH"]
    la, rhh = shafts["LA"], shafts["RHH"]
    assert la["contacts"] == [f"LA{i}" for i in range(1, 9)] and la["n_localised"] == 8
    for shaft, length in ((la, 24.5), (rhh, 21.0)):
        assert shaft["straight"] is True and shaft["fit_rmse_mm"] == 0.0
        assert shaft["length_mm"] == length
        assert shaft["tip_m"] == electrodes[shaft["contacts"][0]]["position_m"]
        assert shaft["outer_m"] == electrodes[shaft["contacts"][-1]]["position_m"]
    assert la["direction"] == [1.0, 0.0, 0.0]
    assert np.allclose(rhh["direction"], ras_to_gltf_axes(np.array([[2.0, 1, 2]]))[0] / 3, atol=1e-4)


def test_noisy_shaft_is_still_straight(tmp_path):
    rng = np.random.default_rng(3)

    def jitter(cells):
        if cells["name"].startswith("RHH"):
            for k in ("x", "y", "z"):
                cells[k] = repr(float(cells[k]) + rng.uniform(-0.3, 0.3))

    result = load_electrodes(copy_with(tmp_path, SEEG, edit=jitter), ORIGIN_MM)
    rhh = by_name(result["shafts"])["RHH"]
    assert rhh["straight"] is True and 0 < rhh["fit_rmse_mm"] <= 0.3
    assert abs(rhh["length_mm"] - 21.0) < 1.0


def test_grid_is_not_straight_and_name_without_number_is_its_own_shaft():
    result = load_electrodes(GRID, ORIGIN_MM, assume_scanras=True)
    shafts = by_name(result["shafts"])
    grid = shafts["GRID"]
    assert grid["n_localised"] == 16 and grid["contacts"][:3] == ["G1", "G2", "G3"]
    assert grid["straight"] is False and grid["fit_rmse_mm"] > 1.5
    assert grid["tip_m"] is None and grid["outer_m"] is None and grid["direction"] is None
    assert by_name(result["electrodes"])["G1"]["type"] == "grid"
    ref = by_name(result["electrodes"])["REF"]
    assert ref["shaft"] == "REF" and ref["index"] == 0 and ref["position_m"] is None
    assert ref["size_mm2"] is None and ref["type"] is None and ref["hemisphere"] is None
    assert shafts["REF"]["n_localised"] == 0 and shafts["REF"]["straight"] is False


def test_unlocalised_contact_is_excluded_from_the_fit(tmp_path):
    def drop(cells):
        if cells["name"] == "RHH4":
            cells["x"] = cells["y"] = cells["z"] = "n/a"

    result = load_electrodes(copy_with(tmp_path, SEEG, edit=drop), ORIGIN_MM)
    assert by_name(result["electrodes"])["RHH4"]["position_m"] is None
    rhh = by_name(result["shafts"])["RHH"]
    assert rhh["n_localised"] == 7 and len(rhh["contacts"]) == 8
    assert rhh["straight"] is True and rhh["fit_rmse_mm"] == 0.0 and rhh["length_mm"] == 21.0


@pytest.mark.parametrize("units, scale", [("m", 0.001), ("cm", 0.1)])
def test_units_m_and_cm_match_mm(tmp_path, units, scale):
    expected = load_electrodes(SEEG, ORIGIN_MM)
    result = load_electrodes(copy_with(tmp_path, SEEG, units=units, scale=scale), ORIGIN_MM)
    assert result["units_in"] == units
    assert result["electrodes"] == expected["electrodes"] and result["shafts"] == expected["shafts"]


@pytest.mark.parametrize("units", ["pixels", "n/a"])
def test_pixel_or_missing_units_are_refused(tmp_path, units):
    result = run(copy_with(tmp_path, SEEG, units=units), tmp_path / "out.json")
    assert result.returncode != 0 and "iEEGCoordinateUnits" in result.stderr


def test_acpc_matches_scanras_with_a_warning(tmp_path):
    scan = run(SEEG, tmp_path / "scan.json")
    acpc = run(copy_with(tmp_path, SEEG, system="ACPC"), tmp_path / "acpc.json")
    assert scan.returncode == acpc.returncode == 0
    assert "warning" not in scan.stderr and "ACPC" in acpc.stderr and "warning" in acpc.stderr
    a, b = (json.loads((tmp_path / f).read_text()) for f in ("scan.json", "acpc.json"))
    assert a["electrodes"] == b["electrodes"] and a["shafts"] == b["shafts"] and b["coord_system"] == "ACPC"


@pytest.mark.parametrize("system", ["MNI152NLin2009cAsym", "fsaverage", "Talairach", "Pixels"])
def test_template_and_pixel_spaces_are_refused(tmp_path, system):
    result = run(copy_with(tmp_path, SEEG, system=system), tmp_path / "out.json")
    assert result.returncode != 0 and TEMPLATE_ERROR in result.stderr
    assert not (tmp_path / "out.json").exists()


def test_other_needs_assume_scanras(tmp_path):
    refused = run(GRID, tmp_path / "out.json")
    assert refused.returncode != 0 and "--assume-scanras" in refused.stderr
    accepted = run(GRID, tmp_path / "out.json", "--assume-scanras")
    assert accepted.returncode == 0, accepted.stderr
    assert json.loads((tmp_path / "out.json").read_text())["coord_system"] == "Other"


def test_coordsystem_override_and_cli_output(tmp_path):
    tsv = tmp_path / "renamed_electrodes.tsv"
    shutil.copy(SEEG, tsv)
    result = run(tsv, tmp_path / "out" / "electrodes.json", "--coordsystem",
                 str(FIXTURES / "sub-01_space-ScanRAS_coordsystem.json"))
    assert result.returncode == 0, result.stderr
    assert "LA" in result.stdout and "16 contacts, 2 shafts" in result.stdout
    assert json.loads((tmp_path / "out" / "electrodes.json").read_text())["source"] == "renamed_electrodes.tsv"


def test_margin_straight_mm_is_a_parameter(tmp_path):
    rng = np.random.default_rng(3)

    def jitter(cells):
        for k in ("x", "y", "z"):
            cells[k] = repr(float(cells[k]) + rng.uniform(-0.3, 0.3))

    tsv = copy_with(tmp_path, SEEG, edit=jitter)
    assert all(not s["straight"] for s in load_electrodes(tsv, ORIGIN_MM, margin_straight_mm=0.01)["shafts"])


def test_duplicate_names_are_refused(tmp_path):
    tsv = tmp_path / "sub-01_space-ScanRAS_electrodes.tsv"
    lines = SEEG.read_text().splitlines()
    tsv.write_text("\n".join(lines + [lines[3], lines[12]]) + "\n")
    shutil.copy(FIXTURES / "sub-01_space-ScanRAS_coordsystem.json", tmp_path)
    with pytest.raises(ValueError, match="duplicate electrode names: LA3, RHH4"):
        load_electrodes(tsv, ORIGIN_MM)


@pytest.mark.parametrize("name, expected", [("LA'3", ("LA'", 3)), ("RHH10", ("RHH", 10)), ("G_12", ("G_", 12)),
                                            ("REF", ("REF", 0)), ("LA12", ("LA", 12)), ("7", ("7", 0))])
def test_split_name(name, expected):
    assert split_name(name) == expected


def test_group_column_overrides_name_prefix(tmp_path):
    def regroup(cells):
        cells["group"] = "n/a" if cells["name"] == "RHH8" else ("SHAFT_A" if cells["name"].startswith("LA") else "B")

    src = SEEG.read_text().splitlines()
    plain = tmp_path / "src" / SEEG.name
    plain.parent.mkdir()
    plain.write_text("\n".join([src[0] + "\tgroup"] + [l + "\tx" for l in src[1:]]) + "\n")
    result = load_electrodes(copy_with(tmp_path, plain, edit=regroup), ORIGIN_MM)
    shafts = by_name(result["shafts"])
    assert set(shafts) == {"SHAFT_A", "B", "RHH"}
    assert shafts["SHAFT_A"]["contacts"] == [f"LA{i}" for i in range(1, 9)]
    assert shafts["B"]["n_localised"] == 7 and shafts["RHH"]["contacts"] == ["RHH8"]
    assert by_name(result["electrodes"])["LA5"] == {**by_name(result["electrodes"])["LA5"], "shaft": "SHAFT_A",
                                                    "index": 5}


def test_fit_line_rmse_is_perpendicular_distance():
    points = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]) + [[0, 0.5, 0], [0, -0.5, 0], [0, 0.5, 0],
                                                                         [0, -0.5, 0]]
    rmse = fit_line(points)[2]
    assert 0 < rmse < 0.5
