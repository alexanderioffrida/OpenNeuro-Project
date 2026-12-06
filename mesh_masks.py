"""Mesh each label of a segmentation mask into GLB files, a combined scene.glb and a manifest.json.

Label names (and colours, when the atlas has them) come from the mask's <mask>_labels.json sidecar,
written by seg_modal.py. Pass --labels to use another file.

  python mesh_masks.py masks/sub-01_ses-mri_T1w_mask.nii.gz meshes/sub-01
  python mesh_masks.py masks/sub-01_ses-mri_T1w_brain.nii.gz meshes/sub-01_brain
"""
import argparse
import colorsys
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh
from skimage import measure

from labels import group, hemisphere, read_labels, sidecar_path

MIN_VOXELS = 200
FACE_LIMIT = 20_000
SMOOTH_ITERATIONS = 10

def load_labels(mask_path, override=None):
    path = override or sidecar_path(mask_path)
    if not path.exists():
        print(f"warning: no label sidecar at {path}; structures will be named label_<id>.\n"
              f"         Re-run seg_modal.py to write it, or pass --labels.")
        return {}
    return read_labels(path)

def structure_mesh(mask, affine, origin_mm):
    padded = np.pad(mask, 2) # 3D BINARY VOLUME
    verts, faces, _, _ = measure.marching_cubes(padded.astype(np.uint8), level=0.5) # 3D SURFACE MESH
    ras_mm = nib.affines.apply_affine(affine, verts - 2) - origin_mm # VOXEL INDEX -> SCANNER MM
    gltf_m = ras_mm[:, [0, 2, 1]] * [0.001, 0.001, -0.001] # (R, S, -A) in meters, +Y up
    mesh = trimesh.Trimesh(gltf_m, faces, process=True)

    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        biggest = max(len(p.faces) for p in parts)
        mesh = trimesh.util.concatenate([p for p in parts if len(p.faces) >= 0.05 * biggest])
    
    if len(mesh.faces) > FACE_LIMIT:
        mesh = mesh.simplify_quadric_decimation(face_count=FACE_LIMIT)
    trimesh.smoothing.filter_taubin(mesh, iterations=SMOOTH_ITERATIONS)
    trimesh.repair.fix_normals(mesh, multibody=True)
    return mesh

def colour(i, n):
    r, g, b = colorsys.hsv_to_rgb(i / max(n, 1), 0.55, 0.9)
    return [int(r * 255), int(g * 255), int (b * 255), 255]

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mask", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--labels", type=Path, help="label JSON (default: <mask>_labels.json beside the mask)")
    args = parser.parse_args()

    img = nib.load(args.mask)
    data = np.asanyarray(img.dataobj).astype(np.int32)
    label_info = load_labels(args.mask, args.labels)
    ml_per_voxel = abs(np.linalg.det(img.affine[:3, :3])) / 1000

    origin_mm = nib.affines.apply_affine(img.affine, np.argwhere(data > 0).mean(axis=0))
    labels, counts = np.unique(data[data > 0], return_counts=True) 
    keep = [(int(l), int(c)) for l, c in zip(labels, counts) if c >= MIN_VOXELS]

    args.out.mkdir(parents=True, exist_ok=True)
    scene, manifest = trimesh.Scene(), []
    for i, (label, voxels) in enumerate(keep):
        info = label_info.get(label, {})
        name = info.get("name", f"label_{label}")
        rgba = info.get("color") or colour(i, len(keep))
        mesh = structure_mesh(data == label, img.affine, origin_mm)
        mesh.visual.face_colors = rgba
        mesh.export(args.out / f"{name}.glb")
        scene.add_geometry(mesh, node_name=name, geom_name=name)
        centre_x = float(mesh.centroid[0])
        manifest.append({"label": label, "name": name,
                         "group": group(label, name), "hemisphere": hemisphere(name), "color": rgba,
                         "voxels": voxels,
                         "volume_ml": round(voxels * ml_per_voxel, 1),
                         "triangles": len(mesh.faces), "centroid_m": np.round(mesh.centroid, 4).tolist()})
        # AXIS 1: X. MEDIAL-LATERAL
        # AXIS 2: Y. SUPERIOR-INFERIOR
        # AXIS 3: Z. ANTERIOR-POSTERIOR
        side = "right" if centre_x > 0 else "left"
        print(f"{name:32s} {voxels * ml_per_voxel:8.1f} ml  {len(mesh.faces):6d} tris   sits on patient {side}")

    scene.export(args.out / "scene.glb")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    total = sum(m["triangles"] for m in manifest)
    print(f"\n{len(manifest)} structures, {total} triangles -> {args.out}/scene.glb")


if __name__ == "__main__":
    main()