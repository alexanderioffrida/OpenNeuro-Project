"""Cut FastSurfer's cortical surfaces into one GLB per DKT region and add them to a mesh folder.

Each hemisphere's pial surface is one smooth, closed mesh. Its faces are split by the DKT annotation
(majority vote of a face's three corners), so the regions tile the surface exactly: no gaps, no
overlapping walls. Normals come from the whole hemisphere, so shading is continuous across borders.

  python mesh_masks.py masks/<scan>_brain.nii.gz meshes/sub-01_brain --exclude-group cortex
  python mesh_surfaces.py masks/<scan>_fastsurfer meshes/sub-01_brain

Uses the folder's origin.json (from mesh_masks.py) so cortex and subcortical meshes line up, and
replaces any cortex entries already in its manifest.json.
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from mesh_masks import ras_to_gltf_axes, read_origin, save_outputs, write_origin

HEMI_LABEL_BASE = {"lh": 1000, "rh": 2000}  # FreeSurfer LUT: ctx-lh-<region> = 1000 + annot index
MEDIAL_WALL = {"name": "medialwall", "color": [150, 150, 150]}  # unlabelled vertices: keep the surface closed


def tkr_to_scanner(orig):
    """FreeSurfer surfaces use tkr RAS, a frame tied to the conformed volume's voxel grid (LIA axes,
    centre voxel at 0). FreeSurfer's general formula: scanner = vox2ras @ inv(vox2ras_tkr) @ tkr.
    The shortcut scanner = tkr + c_ras only holds when the scan has no tilt; an oblique scan
    (orig.affine rotated away from LIA) would be off by about a centimetre."""
    return orig.affine @ np.linalg.inv(orig.header.get_vox2ras_tkr())


def face_labels(faces, vertex_labels):
    """Majority label of each face's corners (the first corner's when all three differ)."""
    l = vertex_labels[faces]
    return np.where(l[:, 1] == l[:, 2], l[:, 1], l[:, 0])


def hemisphere_mesh(subject, hemi, surface, origin_mm, face_limit):
    coords, faces = nib.freesurfer.read_geometry(subject / "surf" / f"{hemi}.{surface}")
    xform = tkr_to_scanner(nib.load(subject / "mri" / "orig.mgz"))
    ras = nib.affines.apply_affine(xform, coords) - origin_mm
    # millimetres throughout (decimation is worse at metre scale); scale at export
    mesh = trimesh.Trimesh(ras_to_gltf_axes(ras), faces, process=False)
    if mesh.volume < 0:  # the axis swap mirrors the surface, which flips its winding
        mesh.invert()

    annot = subject / "label" / f"{hemi}.aparc.DKTatlas.annot"
    if not annot.exists():
        annot = subject / "label" / f"{hemi}.aparc.DKTatlas.mapped.annot"
        print(f"warning: no surface-registered DKT annot for {hemi}; using {annot.name}")
    vertex_labels, ctab, names = nib.freesurfer.read_annot(annot)

    if face_limit and len(mesh.faces) > face_limit:
        original = mesh.vertices.copy()
        mesh = mesh.simplify_quadric_decimation(face_count=face_limit)
        # decimate the whole hemisphere before splitting so region borders can't crack;
        # each surviving vertex takes the label of the nearest original vertex
        vertex_labels = vertex_labels[cKDTree(original).query(mesh.vertices)[1]]
    return mesh, vertex_labels, ctab, [n.decode() for n in names], annot.name


def split_regions(mesh, vertex_labels, ctab, names, hemi):
    """Yield (label, name, rgba, patch). Patches keep the whole-hemisphere vertex normals."""
    normals = mesh.vertex_normals
    by_face = face_labels(mesh.faces, vertex_labels)
    for index in np.unique(by_face):
        if index < 0 or names[index] == "unknown":
            label, region, rgb = HEMI_LABEL_BASE[hemi], MEDIAL_WALL["name"], MEDIAL_WALL["color"]
        else:
            label, region, rgb = HEMI_LABEL_BASE[hemi] + int(index), names[index], ctab[index, :3].tolist()
        faces = mesh.faces[by_face == index]
        used, local = np.unique(faces, return_inverse=True)
        patch = trimesh.Trimesh(mesh.vertices[used], local.reshape(-1, 3),
                                vertex_normals=normals[used], process=False)
        yield label, f"ctx-{hemi}-{region}", [int(c) for c in rgb] + [255], patch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("subject", type=Path, help="FastSurfer subject folder, e.g. masks/<scan>_fastsurfer")
    parser.add_argument("out", type=Path, help="mesh folder to add the cortex to")
    parser.add_argument("--surface", default="pial", choices=["pial", "white"])
    parser.add_argument("--hemi-faces", type=int, default=0,
                        help="decimate each hemisphere to this many triangles first (default: full resolution)")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    origin_file = args.out / "origin.json"
    manifest_file = args.out / "manifest.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else []
    manifest = [m for m in manifest if m.get("group") != "cortex"]  # surfaces replace volume-based cortex

    meshes, added = {}, []
    if origin_file.exists():
        origin_mm = read_origin(origin_file)
    else:  # no mesh_masks.py output here yet: centre on both hemispheres' surfaces
        xform = tkr_to_scanner(nib.load(args.subject / "mri" / "orig.mgz"))
        coords = np.vstack([nib.freesurfer.read_geometry(args.subject / "surf" / f"{h}.{args.surface}")[0]
                            for h in ("lh", "rh")])
        origin_mm = nib.affines.apply_affine(xform, coords).mean(axis=0)
        write_origin(args.out, origin_mm, args.subject)
    for hemi in ("lh", "rh"):
        mesh, vertex_labels, ctab, names, annot = hemisphere_mesh(args.subject, hemi, args.surface,
                                                                   origin_mm, args.hemi_faces)
        print(f"{hemi}: {len(mesh.faces)} triangles, labels from {annot}")
        for label, name, rgba, patch in split_regions(mesh, vertex_labels, ctab, names, hemi):
            patch.visual.face_colors = rgba
            patch.apply_scale(0.001)  # mm -> m
            patch.export(args.out / f"{name}.glb", include_normals=True)
            meshes[name] = patch
            added.append({"label": label, "name": name, "group": "cortex", "hemisphere": "left" if hemi == "lh" else "right",
                          "color": rgba, "source": f"{hemi}.{args.surface} + {annot}",
                          "area_cm2": round(patch.area * 1e4, 1),  # m^2 -> cm^2
                          "triangles": len(patch.faces), "centroid_m": np.round(patch.centroid, 4).tolist()})
            print(f"  {name:36s} {patch.area * 1e4:7.1f} cm2  {len(patch.faces):6d} tris")

    save_outputs(args.out, manifest + added, meshes)


if __name__ == "__main__":
    main()
