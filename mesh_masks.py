"""Mesh each label of a segmentation mask into GLB files, a combined scene.glb and a manifest.json.

Label names (and colours, when the atlas has them) come from the mask's <mask>_labels.json sidecar,
written by seg_modal.py. Pass --labels to use another file.

  python mesh_masks.py masks/sub-01_ses-mri_T1w_mask.nii.gz meshes/sub-01
  python mesh_masks.py masks/sub-01_ses-mri_T1w_brain.nii.gz meshes/sub-01_brain

Meshes are centred on the mask's centroid, saved as origin.json in the output folder. Pass --origin to
reuse another folder's origin so scenes line up; mesh_surfaces.py reuses it to add cortical surfaces.
"""
import argparse
import colorsys
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure

from labels import group, hemisphere, read_labels, sidecar_path

MIN_VOXELS = 200
FACE_LIMIT = 20_000
BLUR_SIGMA = 1.0         # voxels; softens the binary staircase before marching cubes
SMOOTH_ITERATIONS = 20   # Taubin passes on the full-resolution surface, before decimation
POST_DECIMATE_ITERATIONS = 5
MARGIN = 4               # voxels around each structure's bounding box, so the blur and surface aren't clipped

def load_labels(mask_path, override=None):
    path = override or sidecar_path(mask_path)
    if not path.exists():
        print(f"warning: no label sidecar at {path}; structures will be named label_<id>.\n"
              f"         Re-run seg_modal.py to write it, or pass --labels.")
        return {}
    return read_labels(path)

def ras_to_gltf_axes(ras):
    """glTF: +Y up, +Z is the front of the model, +X is the model's left (right-handed).
    So (x, y, z) = (L, S, A) = (-R, S, A). Units are unchanged."""
    return ras[:, [0, 2, 1]] * [-1, 1, 1]

def surface_level(blurred, voxels):
    """Iso-level at which the blurred mask keeps the original voxel count. A fixed 0.5 shrinks
    thin structures (cortical ribbons, the inferior lateral ventricles) once they are blurred."""
    level = np.partition(blurred.ravel(), -voxels)[-voxels]
    return float(np.clip(level, 0.2, 0.5))

def structure_mesh(mask, affine, origin_mm):
    # crop to the structure (plus margin) so the blur is cheap
    lo = np.argwhere(mask).min(axis=0)
    hi = np.argwhere(mask).max(axis=0)
    padded = np.pad(mask, MARGIN)
    crop = padded[lo[0]:hi[0] + 2 * MARGIN + 1, lo[1]:hi[1] + 2 * MARGIN + 1, lo[2]:hi[2] + 2 * MARGIN + 1]
    blurred = ndimage.gaussian_filter(crop.astype(np.float32), BLUR_SIGMA)
    verts, faces, _, _ = measure.marching_cubes(blurred, level=surface_level(blurred, int(mask.sum())))
    ras_mm = nib.affines.apply_affine(affine, verts + lo - MARGIN) - origin_mm  # VOXEL INDEX -> SCANNER MM
    # stay in millimetres until the end: quadric decimation is much worse on metre-scale coordinates
    mesh = trimesh.Trimesh(ras_to_gltf_axes(ras_mm), faces, process=True)

    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        biggest = max(len(p.faces) for p in parts)
        mesh = trimesh.util.concatenate([p for p in parts if len(p.faces) >= 0.05 * biggest])
    
    # smooth before decimating: decimating the raw staircase leaves spikes and splits thin parts apart
    trimesh.smoothing.filter_taubin(mesh, iterations=SMOOTH_ITERATIONS)
    if len(mesh.faces) > FACE_LIMIT:
        mesh = mesh.simplify_quadric_decimation(face_count=FACE_LIMIT)
        trimesh.smoothing.filter_taubin(mesh, iterations=POST_DECIMATE_ITERATIONS)
    trimesh.repair.fix_normals(mesh, multibody=True)
    mesh.apply_scale(0.001)  # mm -> m
    return mesh

def colour(i, n):
    r, g, b = colorsys.hsv_to_rgb(i / max(n, 1), 0.55, 0.9)
    return [int(r * 255), int(g * 255), int (b * 255), 255]

def read_origin(path):
    return np.array(json.loads(Path(path).read_text())["origin_mm"])

def write_origin(out, origin_mm, source):
    (out / "origin.json").write_text(json.dumps({"origin_mm": np.round(origin_mm, 3).tolist(), "source": str(source),
                                                 "note": "scanner RAS mm subtracted before the glTF axis swap"}, indent=2))

def save_outputs(out, manifest, meshes):
    """Write manifest.json and a scene.glb holding every entry; meshes not in `meshes` are read from disk."""
    scene = trimesh.Scene()
    for entry in manifest:
        name = entry["name"]
        mesh = meshes[name] if name in meshes else trimesh.load(out / f"{name}.glb", force="mesh", process=False)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    scene.export(out / "scene.glb", include_normals=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    total = sum(m["triangles"] for m in manifest)
    print(f"\n{len(manifest)} structures, {total} triangles -> {out}/scene.glb")

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mask", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--labels", type=Path, help="label JSON (default: <mask>_labels.json beside the mask)")
    parser.add_argument("--origin", type=Path, help="origin.json from another output folder, so scenes line up")
    parser.add_argument("--exclude-group", action="append", default=[], metavar="GROUP",
                        help="skip a group, e.g. cortex when mesh_surfaces.py supplies it (repeatable)")
    args = parser.parse_args()

    img = nib.load(args.mask)
    data = np.asanyarray(img.dataobj).astype(np.int32)
    label_info = load_labels(args.mask, args.labels)
    ml_per_voxel = abs(np.linalg.det(img.affine[:3, :3])) / 1000

    if args.origin:
        origin_mm = read_origin(args.origin)
    else:
        origin_mm = nib.affines.apply_affine(img.affine, np.argwhere(data > 0).mean(axis=0))
    labels, counts = np.unique(data[data > 0], return_counts=True)
    keep = [(int(l), int(c)) for l, c in zip(labels, counts) if c >= MIN_VOXELS]
    def name_of(label):
        return label_info.get(label, {}).get("name", f"label_{label}")
    keep = [(l, c) for l, c in keep if group(l, name_of(l)) not in args.exclude_group]

    args.out.mkdir(parents=True, exist_ok=True)
    write_origin(args.out, origin_mm, args.origin or args.mask)
    meshes, manifest = {}, []
    for i, (label, voxels) in enumerate(keep):
        info = label_info.get(label, {})
        name = info.get("name", f"label_{label}")
        rgba = info.get("color") or colour(i, len(keep))
        mesh = structure_mesh(data == label, img.affine, origin_mm)
        mesh.visual.face_colors = rgba
        mesh.export(args.out / f"{name}.glb", include_normals=True)
        meshes[name] = mesh
        centre_x = float(mesh.centroid[0])
        manifest.append({"label": label, "name": name,
                         "group": group(label, name), "hemisphere": hemisphere(name), "color": rgba,
                         "voxels": voxels,
                         "volume_ml": round(voxels * ml_per_voxel, 1),
                         "triangles": len(mesh.faces), "centroid_m": np.round(mesh.centroid, 4).tolist()})
        # X: +left / -right   Y: +superior / -inferior   Z: +anterior / -posterior
        side = "left" if centre_x > 0 else "right"
        print(f"{name:32s} {voxels * ml_per_voxel:8.1f} ml  {len(mesh.faces):6d} tris   sits on patient {side}")

    save_outputs(args.out, manifest, meshes)


if __name__ == "__main__":
    main()