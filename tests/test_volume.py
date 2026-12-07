import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from export_volume import export_volume
from labels import write_labels
from mesh_masks import ras_to_gltf_axes

ROOT = Path(__file__).resolve().parents[1]
SHAPE = (40, 36, 32)
VOXEL_MM = np.array([1.0, 1.2, 0.9])
ORIGIN_MM = [3.0, -7.5, 11.0]
HIPPOCAMPUS = (slice(10, 20), slice(20, 28), slice(8, 18))
VENTRICLE = (slice(8, 32), slice(10, 13), slice(6, 26))  # a slab across j, 3 voxels thick


def oblique_affine():
    """12 degree tilt about x, anisotropic voxels, off-centre: like an oblique T1 grid."""
    t = np.radians(12)
    tilt = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    return nib.affines.from_matvec(tilt @ np.diag(VOXEL_MM), [-20.0, 15.0, -10.0])


def make_mask(root, ventricle=True, dtype=np.int16, extra=None):
    data = np.zeros(SHAPE, dtype)
    data[HIPPOCAMPUS] = 17
    if ventricle:
        data[VENTRICLE] = 4
    if extra is not None:
        data[0, 0, 0] = extra
    mask = root / "sub-01_brain.nii.gz"
    nib.save(nib.Nifti1Image(data, oblique_affine()), mask)
    write_labels(root / "sub-01_brain_labels.json",
                 {17: {"name": "Left-Hippocampus"}, 4: {"name": "Left-Lateral-Ventricle"},
                  53: {"name": "Right-Hippocampus"}}, "test")
    (root / "origin.json").write_text(json.dumps({"origin_mm": ORIGIN_MM}))
    return mask, data


@pytest.fixture
def exported(tmp_path):
    mask, data = make_mask(tmp_path)
    meta = export_volume(mask, tmp_path / "volume", tmp_path / "origin.json", margin_vox=3)
    return tmp_path / "volume", meta, data


def read_bin(folder, meta, key):
    return np.fromfile(folder / meta[key], dtype="<u2").reshape(meta["shape"], order="F")


def test_frame_matches_affine_axes_and_origin(exported):
    folder, meta, _ = exported
    v2g = np.array(meta["voxel_to_gltf"])
    v2u = np.array(meta["voxel_to_unity"])
    i0, j0, k0 = meta["crop_offset_vox"]
    for i, j, k in [(0, 0, 0), (7, 13, 21), (29, 23, 25)]:
        ras = (oblique_affine() @ [i + i0, j + j0, k + k0, 1])[:3] - ORIGIN_MM
        expected = ras_to_gltf_axes(ras[None, :])[0] / 1000
        assert np.allclose(v2g @ [i, j, k, 1], np.append(expected, 1), atol=1e-9, rtol=0)
    assert np.allclose(v2u, np.diag([-1, 1, 1, 1]) @ v2g, atol=0)
    assert np.allclose(v2u[0], -v2g[0]) and np.allclose(v2u[1:], v2g[1:])
    assert meta["origin_mm"] == ORIGIN_MM
    assert np.allclose(meta["voxel_size_mm"], VOXEL_MM)


def test_layout_round_trips_the_cropped_labels(exported):
    folder, meta, data = exported
    lo = meta["crop_offset_vox"]
    crop = data[lo[0]:lo[0] + meta["shape"][0], lo[1]:lo[1] + meta["shape"][1], lo[2]:lo[2] + meta["shape"][2]]
    assert np.array_equal(read_bin(folder, meta, "labels_file"), crop)
    for key in ("labels_file", "distance_file"):
        assert (folder / meta[key]).stat().st_size == np.prod(meta["shape"]) * 2
    # byte index of (i, j, k) is i + nx * (j + ny * k)
    nx, ny, _ = meta["shape"]
    flat = np.fromfile(folder / meta["labels_file"], dtype="<u2")
    i, j, k = np.array([15, 20, 15]) - lo
    assert flat[i + nx * (j + ny * k)] == 17
    assert meta["layout"] == "x-fastest (Fortran order), little-endian"
    assert meta["labels_dtype"] == meta["distance_dtype"] == "uint16" and meta["distance_scale_mm"] == 0.1


def test_distance_is_zero_inside_and_metric_outside(exported):
    folder, meta, _ = exported
    dist_mm = read_bin(folder, meta, "distance_file") * meta["distance_scale_mm"]
    lo = np.array(meta["crop_offset_vox"])

    def at(i, j, k):
        return dist_mm[tuple(np.array([i, j, k]) - lo)]

    assert at(20, 11, 15) == 0 and at(8, 10, 6) == 0 and at(31, 12, 25) == 0
    assert abs(at(15, 20, 15) - 8 * 1.2) <= 0.1   # 8 voxels along j from the slab's last row (j = 12)
    assert abs(at(34, 11, 15) - 3 * 1.0) <= 0.1   # 3 voxels along i past i = 31
    assert abs(at(15, 11, 28) - 3 * 0.9) <= 0.1   # 3 voxels along k past k = 25


def test_crop_margin_and_clipping(tmp_path):
    mask, _ = make_mask(tmp_path)
    origin = tmp_path / "origin.json"
    # labels > 0 span i 8..31, j 10..27, k 6..25
    meta = export_volume(mask, tmp_path / "m3", origin, margin_vox=3)
    assert meta["crop_offset_vox"] == [5, 7, 3] and meta["shape"] == [30, 24, 26]
    meta = export_volume(mask, tmp_path / "m7", origin, margin_vox=7)  # k is clipped at both ends
    assert meta["crop_offset_vox"] == [1, 3, 0] and meta["shape"] == [38, 32, 32]
    meta = export_volume(mask, tmp_path / "m10", origin)  # default 10: clipped on every side
    assert meta["crop_offset_vox"] == [0, 0, 0] and meta["shape"] == list(SHAPE)


def test_labels_and_ventricles_come_from_the_sidecar_and_groups(exported):
    _, meta, _ = exported
    assert meta["ventricle_labels"] == [4]
    assert meta["labels"] == {"4": "Left-Lateral-Ventricle", "17": "Left-Hippocampus"}  # 53 isn't present, 0 not listed
    assert meta["labels_file"] == "labels.bin" and meta["distance_file"] == "ventricle_dist.bin"
    assert meta["source"].endswith("sub-01_brain.nii.gz")


def test_refuses_volume_without_ventricles(tmp_path):
    mask, _ = make_mask(tmp_path, ventricle=False)
    with pytest.raises(ValueError, match="ventricle"):
        export_volume(mask, tmp_path / "volume", tmp_path / "origin.json")


def test_refuses_non_integer_and_too_large_labels(tmp_path):
    mask, _ = make_mask(tmp_path, dtype=np.float32, extra=2.5)
    with pytest.raises(ValueError, match="integer"):
        export_volume(mask, tmp_path / "volume", tmp_path / "origin.json")
    mask, _ = make_mask(tmp_path, dtype=np.int32, extra=70000)
    with pytest.raises(ValueError, match="uint16"):
        export_volume(mask, tmp_path / "volume", tmp_path / "origin.json")


def test_cli_writes_folder_and_reports(tmp_path):
    mask, _ = make_mask(tmp_path)
    out = tmp_path / "volume"
    run = subprocess.run([sys.executable, str(ROOT / "export_volume.py"), str(mask), str(out),
                          "--origin", str(tmp_path / "origin.json"), "--margin-vox", "3"],
                         check=True, cwd=ROOT, capture_output=True, text=True)
    assert "shape [30, 24, 26]" in run.stdout and "scene x:" in run.stdout and "bytes" in run.stdout
    assert {p.name for p in out.iterdir()} == {"labels.bin", "ventricle_dist.bin", "volume.json"}

    make_mask(tmp_path, ventricle=False)
    run = subprocess.run([sys.executable, str(ROOT / "export_volume.py"), str(mask), str(out),
                          "--origin", str(tmp_path / "origin.json")], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode != 0 and "ventricle" in run.stderr
