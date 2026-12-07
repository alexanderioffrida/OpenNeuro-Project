import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh

from mesh_surfaces import face_labels, tkr_to_scanner

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["unknown", "alpha", "beta"]
CTAB = np.array([[25, 5, 25, 0, 0], [200, 0, 0, 0, 1], [0, 0, 200, 0, 2]])
LIA = np.array([[-1.0, 0, 0], [0, 0, 1], [0, -1, 0]])


def lia_affine(rotation, c_ras, n):
    """vox2ras of a conformed n^3, 1 mm volume as FreeSurfer writes it: LIA voxel axes (tilted by
    `rotation` for an oblique scan), centre voxel at c_ras."""
    affine = nib.affines.from_matvec(rotation @ LIA, [0, 0, 0])
    affine[:3, 3] = c_ras - affine[:3, :3] @ (np.full(3, n) / 2)
    return affine


def test_tkr_to_scanner_handles_oblique_scans():
    """A voxel's tkr RAS (what surfaces store) must map to that voxel's scanner RAS, tilted or not."""
    t = np.radians(12)
    tilt = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    for rotation in (np.eye(3), tilt):
        orig = nib.MGHImage(np.zeros((32, 32, 32), np.uint8), lia_affine(rotation, np.array([5.0, -12.0, 20.0]), 32))
        voxels = np.array([[0, 0, 0], [31, 5, 17], [16, 16, 16]], float)
        tkr = nib.affines.apply_affine(orig.header.get_vox2ras_tkr(), voxels)
        scanner = nib.affines.apply_affine(tkr_to_scanner(orig), tkr)
        assert np.allclose(scanner, nib.affines.apply_affine(orig.affine, voxels))


def test_face_labels_majority():
    faces = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 4]])
    labels = np.array([5, 5, 7, 7, 9])
    assert face_labels(faces, labels).tolist() == [5, 5, 7, 5]


def fake_subject(root, shift=(10.0, 20.0, 30.0)):
    """Two sphere 'hemispheres' in tkr RAS. Vertices with tkr x > 0 (patient right) are 'alpha', the rest 'beta'.
    Every third vertex near the top is left unlabelled (-1), standing in for the medial wall."""
    (root / "surf").mkdir(parents=True)
    (root / "label").mkdir()
    (root / "mri").mkdir()
    affine = lia_affine(np.eye(3), np.array(shift) + 16.0, 32)  # centre voxel at 16 + shift, as before
    nib.save(nib.MGHImage(np.zeros((32, 32, 32), np.uint8), affine), root / "mri" / "orig.mgz")
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    for hemi in ("lh", "rh"):
        nib.freesurfer.write_geometry(root / "surf" / f"{hemi}.pial", sphere.vertices, sphere.faces)
        labels = np.where(sphere.vertices[:, 0] > 0, 1, 2)
        labels[(sphere.vertices[:, 2] > 18)] = -1
        nib.freesurfer.write_annot(root / "label" / f"{hemi}.aparc.DKTatlas.annot", labels, CTAB, NAMES,
                                   fill_ctab=True)
    return sphere


def test_mesh_surfaces_tiles_hemispheres_and_keeps_subcortical(tmp_path):
    sphere = fake_subject(tmp_path / "subj")
    out = tmp_path / "meshes"
    out.mkdir()
    # an existing mesh folder: one subcortical structure to keep, one volume-cortex entry to replace
    trimesh.creation.box(extents=(0.01, 0.01, 0.01)).export(out / "Left-Thalamus.glb")
    (out / "manifest.json").write_text(json.dumps([
        {"label": 10, "name": "Left-Thalamus", "group": "subcortical", "triangles": 12, "centroid_m": [0, 0, 0]},
        {"label": 1028, "name": "ctx-lh-superiorfrontal", "group": "cortex", "triangles": 1, "centroid_m": [0, 0, 0]},
    ]))

    subprocess.run([sys.executable, str(ROOT / "mesh_surfaces.py"), str(tmp_path / "subj"), str(out)],
                   check=True, cwd=ROOT)
    manifest = {m["name"]: m for m in json.loads((out / "manifest.json").read_text())}

    assert "Left-Thalamus" in manifest and "ctx-lh-superiorfrontal" not in manifest
    assert {"ctx-lh-alpha", "ctx-lh-beta", "ctx-lh-medialwall", "ctx-rh-alpha"} <= set(manifest)
    assert manifest["ctx-lh-alpha"]["label"] == 1001 and manifest["ctx-rh-beta"]["label"] == 2002
    assert manifest["ctx-lh-alpha"]["color"] == [200, 0, 0, 255]

    # the regions tile each hemisphere exactly
    lh = [m for name, m in manifest.items() if name.startswith("ctx-lh-")]
    assert sum(m["triangles"] for m in lh) == len(sphere.faces)

    # origin defaults to the surfaces' centre; 'alpha' is on the patient's right, which is glTF -X
    assert manifest["ctx-lh-alpha"]["centroid_m"][0] < 0 < manifest["ctx-lh-beta"]["centroid_m"][0]
    assert json.loads((out / "origin.json").read_text())["origin_mm"] == [26.0, 36.0, 46.0]  # 16 (tkr) + shift

    # normals point outward and survive the export
    patch = trimesh.load(out / "ctx-lh-beta.glb", force="mesh", process=False)
    outward = np.einsum("ij,ij->i", patch.vertex_normals, patch.vertices)
    assert (outward > 0).mean() > 0.99
