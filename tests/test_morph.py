import json
import struct
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from mesh_masks import ras_to_gltf_axes, read_origin
from mesh_surfaces import tkr_to_scanner
from tests.test_surfaces import fake_subject

ROOT = Path(__file__).resolve().parents[1]
SCALE = 1.3


def read_glb(path):
    """(gltf JSON, BIN chunk bytes) of a GLB."""
    data = path.read_bytes()
    json_length = struct.unpack_from("<I", data, 12)[0]
    bin_start = 20 + json_length
    bin_length = struct.unpack_from("<I", data, bin_start)[0]
    return json.loads(data[20:bin_start]), data[bin_start + 8:bin_start + 8 + bin_length]


def accessor(gltf, binary, index):
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    assert acc["componentType"] == 5126 and acc["type"] == "VEC3" and "byteStride" not in view
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return np.frombuffer(binary, "<f4", acc["count"] * 3, start).reshape(-1, 3).astype(float)


def base_and_delta(path):
    gltf, binary = read_glb(path)
    (mesh,) = gltf["meshes"]
    (primitive,) = mesh["primitives"]
    base = accessor(gltf, binary, primitive["attributes"]["POSITION"])
    (target,) = primitive["targets"]
    return gltf, base, accessor(gltf, binary, target["POSITION"])


def scene_m(subject, coords, origin_mm):
    """Expected scene-frame position (glTF axes, metres, origin subtracted) of tkr RAS vertices."""
    xform = tkr_to_scanner(nib.load(subject / "mri" / "orig.mgz"))
    return ras_to_gltf_axes(nib.affines.apply_affine(xform, coords) - origin_mm) * 0.001


def make_subject(root):
    sphere = fake_subject(root)
    for hemi in ("lh", "rh"):  # the fake sphere is centred on tkr 0
        nib.freesurfer.write_geometry(root / "surf" / f"{hemi}.inflated", sphere.vertices * SCALE, sphere.faces)
    return sphere


def run(subject, out, *extra, check=True):
    return subprocess.run([sys.executable, str(ROOT / "mesh_surfaces.py"), str(subject), str(out), *extra],
                          check=check, cwd=ROOT, capture_output=True, text=True)


@pytest.fixture
def subject(tmp_path):
    sphere = make_subject(tmp_path / "subj")
    return tmp_path / "subj", sphere


def test_exact_delta_undecimated(subject, tmp_path):
    subj, sphere = subject
    out = tmp_path / "morph"
    run(subj, out, "--morph", "inflated")
    origin = read_origin(out / "origin.json")
    pial, inflated = scene_m(subj, sphere.vertices, origin), scene_m(subj, sphere.vertices * SCALE, origin)

    for name in ("ctx-lh-alpha", "ctx-rh-medialwall"):
        gltf, base, delta = base_and_delta(out / f"{name}.glb")
        assert len(delta) == len(base)
        index = cKDTree(pial).query(base)[1]  # undecimated: every base vertex is exactly a pial vertex
        assert np.abs(pial[index] - base).max() < 1e-6
        assert np.abs(base + delta - inflated[index]).max() < 1e-6
        assert gltf["meshes"][0]["extras"]["targetNames"] == ["inflated"]
        assert gltf["meshes"][0]["weights"] == [0]
        acc = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["targets"][0]["POSITION"]]
        assert np.allclose(acc["min"], delta.min(axis=0)) and np.allclose(acc["max"], delta.max(axis=0))
        # displacements point outward from the sphere centre, as the inflated surface is bigger
        centre = scene_m(subj, np.zeros((1, 3)), origin)[0]
        assert (np.einsum("ij,ij->i", delta, base - centre) > 0).all()


def test_decimated_uses_nearest_original_vertex(subject, tmp_path):
    subj, sphere = subject
    out = tmp_path / "morph"
    run(subj, out, "--morph", "inflated", "--hemi-faces", "500")
    origin = read_origin(out / "origin.json")
    pial, inflated = scene_m(subj, sphere.vertices, origin), scene_m(subj, sphere.vertices * SCALE, origin)
    manifest = {m["name"]: m for m in json.loads((out / "manifest.json").read_text())}

    lh_triangles = 0
    for name in ("ctx-lh-alpha", "ctx-lh-beta", "ctx-lh-medialwall"):
        gltf, base, delta = base_and_delta(out / f"{name}.glb")
        assert len(delta) == len(base)
        nearest = cKDTree(pial).query(base)[1]
        assert np.abs(delta - (inflated[nearest] - base)).max() < 1e-6
        lh_triangles += manifest[name]["triangles"]
    assert lh_triangles <= 500 < len(sphere.faces)


def test_manifest_marks_only_cortex(subject, tmp_path):
    subj, _ = subject
    out = tmp_path / "morph"
    out.mkdir()
    trimesh.creation.box(extents=(0.01, 0.01, 0.01)).export(out / "Left-Thalamus.glb")
    (out / "manifest.json").write_text(json.dumps([
        {"label": 10, "name": "Left-Thalamus", "group": "subcortical", "triangles": 12, "centroid_m": [0, 0, 0]}]))
    run(subj, out, "--morph", "inflated")
    manifest = json.loads((out / "manifest.json").read_text())
    cortex = [m for m in manifest if m["group"] == "cortex"]
    assert cortex and all(m["morph_targets"] == ["inflated"] for m in cortex)
    assert "morph_targets" not in next(m for m in manifest if m["name"] == "Left-Thalamus")


def test_missing_inflated_fails_without_output(subject, tmp_path):
    subj, _ = subject
    (subj / "surf" / "lh.inflated").unlink()
    out = tmp_path / "morph"
    result = run(subj, out, "--morph", "inflated", check=False)
    assert result.returncode != 0
    assert "lh.inflated" in result.stderr
    assert not out.exists() or not any(out.iterdir())


def test_vertex_count_mismatch_names_both_counts(subject, tmp_path):
    subj, sphere = subject
    small = trimesh.creation.icosphere(subdivisions=2, radius=26.0)
    nib.freesurfer.write_geometry(subj / "surf" / "rh.inflated", small.vertices, small.faces)
    result = run(subj, tmp_path / "morph", "--morph", "inflated", check=False)
    assert result.returncode != 0
    assert str(len(small.vertices)) in result.stderr and str(len(sphere.vertices)) in result.stderr


def test_default_has_no_targets_and_morph_only_adds(subject, tmp_path):
    subj, _ = subject
    run(subj, tmp_path / "plain")
    run(subj, tmp_path / "morph", "--morph", "inflated")
    for path in sorted((tmp_path / "plain").glob("ctx-*.glb")):
        plain, plain_bin = read_glb(path)
        morph, morph_bin = read_glb(tmp_path / "morph" / path.name)
        assert all("targets" not in p for m in plain["meshes"] for p in m["primitives"])
        assert "weights" not in plain["meshes"][0]
        # the base mesh is unchanged: same binary data at the front, same accessors and views
        assert morph_bin[:len(plain_bin)] == plain_bin
        assert morph["accessors"][:len(plain["accessors"])] == plain["accessors"]
        assert morph["bufferViews"][:len(plain["bufferViews"])] == plain["bufferViews"]
        assert morph["meshes"][0]["primitives"][0]["attributes"] == plain["meshes"][0]["primitives"][0]["attributes"]
    plain_manifest = json.loads((tmp_path / "plain" / "manifest.json").read_text())
    assert all("morph_targets" not in m for m in plain_manifest)
