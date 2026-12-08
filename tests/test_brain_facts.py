import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from brain_facts import DISCLAIMER, DKT_WORDS, asymmetry, build, main, spoken_name

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "brain_facts" / "manifest.json"
REAL = ROOT / "meshes" / "sub-01_brain" / "manifest.json"


@pytest.fixture
def manifest():
    return json.loads(FIXTURE.read_text())


@pytest.fixture
def text(manifest):
    return build(manifest, "sub-01")


@pytest.mark.parametrize("name, spoken", [
    ("Left-Hippocampus", "left hippocampus"),
    ("Right-Lateral-Ventricle", "right lateral ventricle"),
    ("Left-Inf-Lat-Vent", "left inferior lateral ventricle"),
    ("Right-VentralDC", "right ventral diencephalon"),
    ("3rd-Ventricle", "third ventricle"),
    ("4th-Ventricle", "fourth ventricle"),
    ("WM-hypointensities", "white matter hypointensities"),
    ("Left-Accumbens-area", "left nucleus accumbens"),
    ("Right-Cerebellum-Cortex", "right cerebellar cortex"),
    ("Left-Cerebellum-White-Matter", "left cerebellar white matter"),
    ("Right-Cerebral-White-Matter", "right cerebral white matter"),
    ("Brain-Stem", "brainstem"),
    ("CSF", "cerebrospinal fluid"),
    ("Left-choroid-plexus", "left choroid plexus"),
    ("ctx-rh-parsopercularis", "right pars opercularis"),
    ("ctx-lh-caudalanteriorcingulate", "left caudal anterior cingulate"),
    ("ctx-lh-lateralorbitofrontal", "left lateral orbitofrontal"),
    ("ctx-rh-transversetemporal", "right transverse temporal"),
    ("ctx-lh-medialwall", "left medial wall"),
    ("ctx-rh-madeupregion", "right madeupregion"),
])
def test_spoken_name(name, spoken):
    assert spoken_name(name) == spoken


def test_dkt_table_has_31_regions_and_the_medial_wall():
    assert len(DKT_WORDS) == 32 and "medialwall" in DKT_WORDS


def test_asymmetry():
    assert asymmetry(4.1, 4.0) == pytest.approx(2.469, abs=1e-3)
    assert asymmetry(4.0, 4.1) == pytest.approx(-2.469, abs=1e-3)
    assert math.isnan(asymmetry(0, 0))


def test_disclaimer_and_title(text):
    assert text.startswith("# Brain facts: sub-01\n\n" + DISCLAIMER + "\n")


def test_paired_row(text):
    assert "| Hippocampus | hippocampus | 4.1 ml | 4.0 ml | +2.5% |" in text
    assert "| Thalamus | thalamus | 8.3 ml | 8.4 ml | -1.2% |" in text


def test_unpaired_bullets_below_their_table(text):
    ventricles = text.split("## Ventricles")[1].split("\n## ")[0]
    assert ventricles.index("| Lateral-Ventricle |") < ventricles.index("- third ventricle: 1.2 ml")
    assert "- brainstem: 23.8 ml" in text


def test_missing_side_is_blank_with_dash(text):
    assert "| insula | insula | 26 cm² |  | – |" in text


def test_zero_side_is_a_dash(manifest):
    manifest[1]["volume_ml"] = 0
    assert "| Hippocampus | hippocampus | 4.1 ml | 0.0 ml | – |" in build(manifest, "sub-01")


def test_other_lobe(text):
    other = text.split("### Other")[1].split("\n## ")[0]
    assert "| madeupregion | madeupregion |  | 5 cm² | – |" in other
    assert "| medialwall | medial wall | 140 cm² |  | – |" in other


def test_section_order(text):
    headings = [line for line in text.splitlines() if line.startswith("#")]
    assert headings == ["# Brain facts: sub-01", "## Totals", "## Subcortical", "## Ventricles", "## Brainstem",
                        "## Cortex by lobe", "### Frontal", "### Insula", "### Other", "## Largest and smallest"]


def test_full_section_order():
    groups = ["csf", "brainstem", "white_matter", "cerebellum", "ventricle", "subcortical"]
    manifest = [{"name": f"X{i}", "group": g, "hemisphere": None, "volume_ml": 1.0} for i, g in enumerate(groups)]
    manifest.append({"name": "ctx-lh-cuneus", "group": "cortex", "hemisphere": "left", "area_cm2": 10.0})
    headings = [line for line in build(manifest, "s").splitlines() if line.startswith("## ")]
    assert headings == ["## Totals", "## Subcortical", "## Ventricles", "## Cerebellum", "## White matter",
                        "## Brainstem", "## CSF", "## Cortex by lobe", "## Largest and smallest"]


def test_totals(text):
    assert "- Subcortical grey matter (4 structures): 24.8 ml" in text
    assert "- Ventricles (3): 21.0 ml" in text
    assert "- Brainstem (1): 23.8 ml" in text
    assert "- Cortex, left hemisphere: 128 cm²; right: 104 cm²" in text


def test_thousands_separator():
    manifest = [{"name": "ctx-lh-superiorfrontal", "group": "cortex", "hemisphere": "left", "area_cm2": 1011.6},
                {"name": "ctx-rh-superiorfrontal", "group": "cortex", "hemisphere": "right", "area_cm2": 1003.2}]
    text = build(manifest, "s")
    assert "- Cortex, left hemisphere: 1,012 cm²; right: 1,003 cm²" in text
    assert "| superiorfrontal | superior frontal | 1,012 cm² | 1,003 cm² | +0.8% |" in text


def test_largest_and_smallest(text):
    assert "- Largest subcortical structure: right thalamus (8.4 ml)" in text
    assert "- Smallest: right hippocampus (4.0 ml)" in text
    assert "- Largest cortical region (both hemispheres added): superior frontal (200 cm²)" in text


def test_rows_sorted_by_base_name(text):
    sub = text.split("## Subcortical")[1].split("\n## ")[0]
    assert sub.index("| Hippocampus |") < sub.index("| Thalamus |")


def test_deterministic(manifest):
    assert build(manifest, "sub-01") == build(json.loads(FIXTURE.read_text()), "sub-01")
    assert build(list(reversed(manifest)), "sub-01") == build(manifest, "sub-01")


def test_cli_writes_the_file(tmp_path, manifest):
    out = tmp_path / "facts" / "brain_facts.md"
    subprocess.run([sys.executable, str(ROOT / "brain_facts.py"), str(FIXTURE), str(out), "--subject", "sub-01"],
                   check=True, capture_output=True)
    data = out.read_bytes()
    assert data == build(manifest, "sub-01").encode("utf-8")
    assert data.endswith(b"\n") and b"\r" not in data


def test_cli_refuses_an_empty_manifest(tmp_path):
    empty = tmp_path / "manifest.json"
    empty.write_text("[]")
    r = subprocess.run([sys.executable, str(ROOT / "brain_facts.py"), str(empty), str(tmp_path / "out.md")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "no entries" in r.stderr
    assert not (tmp_path / "out.md").exists()


def test_cli_refuses_to_overwrite_its_input(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_bytes(FIXTURE.read_bytes())
    r = subprocess.run([sys.executable, str(ROOT / "brain_facts.py"), str(path), str(path)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "overwrite" in r.stderr
    assert path.read_bytes() == FIXTURE.read_bytes()


@pytest.mark.parametrize("body", ['{"name": "x"}', '"x"', "[1]", "{"])
def test_refuses_non_arrays(tmp_path, body):
    path = tmp_path / "manifest.json"
    path.write_text(body)
    with pytest.raises(SystemExit):
        main([str(path), str(tmp_path / "out.md")])


@pytest.mark.skipif(not REAL.exists(), reason="meshes/sub-01_brain/manifest.json not present")
def test_every_real_entry_appears():
    manifest = json.loads(REAL.read_text())
    text = build(manifest, "sub-01")
    for e in manifest:
        name = e["name"]
        base = name.split("-", 2)[2] if name.startswith("ctx-") else name.split("-", 1)[1] \
            if name.startswith(("Left-", "Right-")) else name
        assert f"| {base} |" in text or f"- {spoken_name(name)}: " in text, name
