"""Cut FastSurfer's cortical surfaces into one GLB per DKT region and add them to a mesh folder.

Each hemisphere's pial surface is one smooth, closed mesh. Its faces are split by the DKT annotation
(majority vote of a face's three corners), so the regions tile the surface exactly: no gaps, no
overlapping walls. Normals come from the whole hemisphere, so shading is continuous across borders.

  python mesh_masks.py masks/<scan>_brain.nii.gz meshes/sub-01_brain --exclude-group cortex
  python mesh_surfaces.py masks/<scan>_fastsurfer meshes/sub-01_brain

Uses the folder's origin.json (from mesh_masks.py) so cortex and subcortical meshes line up, and
replaces any cortex entries already in its manifest.json.

--morph inflated adds a glTF morph target named "inflated" to every ctx-*.glb, so Unity can blend the
cortex from pial (or white) to FreeSurfer's inflated surface with one blend-shape weight. It needs
surf/?h.inflated. Only the per-structure GLBs carry the morph: scene.glb doesn't (trimesh drops it).
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from mesh_masks import ras_to_gltf_axes, read_origin, save_outputs, write_origin

HEMI_LABEL_BASE = {"lh": 1000, "rh": 2000}  # FreeSurfer LUT: ctx-lh-<region> = 1000 + annot index
MEDIAL_WALL = {"name": "medialwall", "color": [150, 150, 150]}  # unlabelled vertices: keep the surface closed
MORPH_TARGETS = ["inflated"]  # FreeSurfer surfaces with the same vertices and faces as pial/white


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


def scene_vertices(subject, hemi, surface, origin_mm):
    """A surface's vertices in the scene frame (glTF axes, origin subtracted), still in millimetres,
    and its faces."""
    coords, faces = nib.freesurfer.read_geometry(subject / "surf" / f"{hemi}.{surface}")
    xform = tkr_to_scanner(nib.load(subject / "mri" / "orig.mgz"))
    return ras_to_gltf_axes(nib.affines.apply_affine(xform, coords) - origin_mm), faces


def hemisphere_mesh(subject, hemi, surface, origin_mm, face_limit):
    """Returns (mesh, vertex_labels, ctab, names, annot name, source), where source[v] is the original
    surface vertex that mesh vertex v comes from (itself, or its nearest one after decimation)."""
    # millimetres throughout (decimation is worse at metre scale); scale at export
    vertices, faces = scene_vertices(subject, hemi, surface, origin_mm)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if mesh.volume < 0:  # the axis swap mirrors the surface, which flips its winding
        mesh.invert()

    annot = subject / "label" / f"{hemi}.aparc.DKTatlas.annot"
    if not annot.exists():
        annot = subject / "label" / f"{hemi}.aparc.DKTatlas.mapped.annot"
        print(f"warning: no surface-registered DKT annot for {hemi}; using {annot.name}")
    vertex_labels, ctab, names = nib.freesurfer.read_annot(annot)

    source = np.arange(len(mesh.vertices))
    if face_limit and len(mesh.faces) > face_limit:
        original = mesh.vertices.copy()
        mesh = mesh.simplify_quadric_decimation(face_count=face_limit)
        # decimate the whole hemisphere before splitting so region borders can't crack;
        # each surviving vertex takes the label of the nearest original vertex
        source = cKDTree(original).query(mesh.vertices)[1]
        vertex_labels = vertex_labels[source]
    return mesh, vertex_labels, ctab, [n.decode() for n in names], annot.name, source


def split_regions(mesh, vertex_labels, ctab, names, hemi):
    """Yield (label, name, rgba, patch, used), where used[v] is the hemisphere-mesh vertex behind patch
    vertex v. Patches keep the whole-hemisphere vertex normals."""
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
        yield label, f"ctx-{hemi}-{region}", [int(c) for c in rgb] + [255], patch, used


def check_morph_sources(subject, surface, targets):
    """Fail before writing anything if a target surface is missing or doesn't match the base vertex for vertex."""
    for hemi in ("lh", "rh"):
        base = nib.freesurfer.read_geometry(subject / "surf" / f"{hemi}.{surface}")[0]
        for target in targets:
            path = subject / "surf" / f"{hemi}.{target}"
            if not path.exists():
                sys.exit(f"error: --morph {target} needs {path}, which is missing")
            count = len(nib.freesurfer.read_geometry(path)[0])
            if count != len(base):
                sys.exit(f"error: {path.name} has {count} vertices but {hemi}.{surface} has {len(base)}")


def add_morph_targets(glb, targets):
    """Append one glTF morph target per (name, displacements) in `targets` to the single mesh primitive
    of a GLB. Existing JSON entries and binary data are left untouched; new data goes at the end."""
    magic, version, _ = struct.unpack_from("<4sII", glb)
    json_length, json_type = struct.unpack_from("<I4s", glb, 12)
    assert magic == b"glTF" and version == 2 and json_type == b"JSON"
    gltf = json.loads(glb[20:20 + json_length])
    bin_start = 20 + json_length
    bin_length, bin_type = struct.unpack_from("<I4s", glb, bin_start)
    assert bin_type == b"BIN\x00"
    binary = bytearray(glb[bin_start + 8:bin_start + 8 + bin_length])

    (mesh,) = gltf["meshes"]
    (primitive,) = mesh["primitives"]
    primitive["targets"] = []
    for name, displacement in targets.items():
        data = np.ascontiguousarray(displacement, dtype="<f4")
        binary += b"\x00" * (-len(binary) % 4)
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": data.nbytes,
                                    "target": 34962})  # ARRAY_BUFFER
        binary += data.tobytes()
        gltf["accessors"].append({"bufferView": len(gltf["bufferViews"]) - 1, "componentType": 5126,  # FLOAT
                                  "count": len(data), "type": "VEC3",
                                  "min": data.min(axis=0).tolist(), "max": data.max(axis=0).tolist()})
        primitive["targets"].append({"POSITION": len(gltf["accessors"]) - 1})
    mesh.setdefault("extras", {})["targetNames"] = list(targets)
    mesh["weights"] = [0] * len(targets)
    binary += b"\x00" * (-len(binary) % 4)
    gltf["buffers"][0]["byteLength"] = len(binary)

    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    return (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(binary), b"BIN\x00") + bytes(binary))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("subject", type=Path, help="FastSurfer subject folder, e.g. masks/<scan>_fastsurfer")
    parser.add_argument("out", type=Path, help="mesh folder to add the cortex to")
    parser.add_argument("--surface", default="pial", choices=["pial", "white"])
    parser.add_argument("--hemi-faces", type=int, default=0,
                        help="decimate each hemisphere to this many triangles first (default: full resolution)")
    parser.add_argument("--morph", action="append", default=[], choices=MORPH_TARGETS,
                        help="add a glTF morph target from surf/?h.<name> to every cortex GLB")
    args = parser.parse_args()
    if args.morph:
        check_morph_sources(args.subject, args.surface, args.morph)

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
        mesh, vertex_labels, ctab, names, annot, source = hemisphere_mesh(args.subject, hemi, args.surface,
                                                                           origin_mm, args.hemi_faces)
        morphs = {target: scene_vertices(args.subject, hemi, target, origin_mm)[0][source] for target in args.morph}
        print(f"{hemi}: {len(mesh.faces)} triangles, labels from {annot}")
        for label, name, rgba, patch, used in split_regions(mesh, vertex_labels, ctab, names, hemi):
            patch.visual.face_colors = rgba
            patch.apply_scale(0.001)  # mm -> m
            glb = patch.export(file_type="glb", include_normals=True)
            if morphs:  # glTF morph targets hold displacements from the base vertices
                glb = add_morph_targets(glb, {t: v[used] * 0.001 - patch.vertices for t, v in morphs.items()})
            (args.out / f"{name}.glb").write_bytes(glb)
            meshes[name] = patch
            entry = {"label": label, "name": name, "group": "cortex", "hemisphere": "left" if hemi == "lh" else "right",
                     "color": rgba, "source": f"{hemi}.{args.surface} + {annot}",
                     "area_cm2": round(patch.area * 1e4, 1),  # m^2 -> cm^2
                     "triangles": len(patch.faces), "centroid_m": np.round(patch.centroid, 4).tolist()}
            if args.morph:
                entry["morph_targets"] = list(args.morph)
            added.append(entry)
            print(f"  {name:36s} {patch.area * 1e4:7.1f} cm2  {len(patch.faces):6d} tris")

    save_outputs(args.out, manifest + added, meshes)


if __name__ == "__main__":
    main()
