"""Export a brain label volume and a distance-to-nearest-ventricle map as small binary files.

  python export_volume.py masks/<scan>_brain.nii.gz meshes/<sub>_brain/volume --origin meshes/<sub>_brain/origin.json

Writes labels.bin (uint16 label per voxel), ventricle_dist.bin (uint16, distance from each voxel centre to
the nearest ventricle voxel centre in 0.1 mm, 0 inside a ventricle) and volume.json. Both .bin files are
x-fastest (Fortran order), little-endian: voxel (i, j, k) is element i + nx * (j + ny * k).
volume.json's voxel_to_gltf maps cropped voxel indices to the manifest.json scene frame (glTF axes, metres,
origin.json subtracted); voxel_to_unity is the same with X negated (glTFast's import). The trajectory
evaluators sample these files without any NIfTI or axis logic of their own.
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from labels import group, read_labels, sidecar_path
from mesh_masks import ras_to_gltf_axes, read_origin

DISTANCE_SCALE_MM = 0.1
UINT16_MAX = np.iinfo(np.uint16).max
LABELS_FILE = "labels.bin"
DISTANCE_FILE = "ventricle_dist.bin"
LAYOUT = "x-fastest (Fortran order), little-endian"
TO_UNITY = np.diag([-1.0, 1.0, 1.0, 1.0])  # glTFast negates X on import


def integer_labels(data):
    """The label image as int64. Refuses non-integer values and anything that doesn't fit in uint16."""
    if not np.issubdtype(data.dtype, np.integer):
        if not np.all(np.isfinite(data)) or not np.array_equal(data, np.round(data)):
            raise ValueError(f"not an integer label image (dtype {data.dtype} with fractional values)")
    data = data.astype(np.int64)
    if data.size and data.min() < 0:
        raise ValueError(f"negative label {int(data.min())}: labels must be 0-{UINT16_MAX}")
    if data.size and data.max() > UINT16_MAX:
        raise ValueError(f"label {int(data.max())} doesn't fit in uint16 (max {UINT16_MAX})")
    return data


def crop_box(labels, margin_vox):
    """(lo, hi) voxel bounds, hi exclusive: the bounding box of labels > 0, grown by margin_vox, clipped."""
    nonzero = np.argwhere(labels > 0)
    if len(nonzero) == 0:
        raise ValueError("the label image is empty (no voxels > 0)")
    lo = np.maximum(nonzero.min(axis=0) - margin_vox, 0)
    hi = np.minimum(nonzero.max(axis=0) + margin_vox + 1, labels.shape)
    return lo, hi


def ras_to_gltf_matrix():
    """ras_to_gltf_axes as a 3x3 matrix acting on column vectors."""
    return ras_to_gltf_axes(np.eye(3)).T


def voxel_to_gltf_matrix(affine, crop_offset_vox, origin_mm):
    """4x4: cropped voxel index (i, j, k, 1) -> scene frame (glTF axes, metres, origin subtracted)."""
    shift = np.eye(4)
    shift[:3, 3] = crop_offset_vox
    to_scene = np.eye(4)
    to_scene[:3, :3] = ras_to_gltf_matrix() * 0.001
    to_scene[:3, 3] = -(to_scene[:3, :3] @ np.asarray(origin_mm, float))
    return to_scene @ affine @ shift


def ventricle_distance(labels, ventricle_labels, voxel_size_mm):
    """Distance (mm) from each voxel centre to the nearest ventricle voxel centre; 0 inside."""
    mask = np.isin(labels, list(ventricle_labels))
    if not mask.any():
        raise ValueError("no ventricle voxels in the label image (no label has group 'ventricle')")
    return ndimage.distance_transform_edt(~mask, sampling=voxel_size_mm)


def write_volume(folder, labels, distance, *, voxel_to_gltf, voxel_size_mm, label_names, ventricle_labels,
                 crop_offset_vox=(0, 0, 0), source="", origin_mm=(0.0, 0.0, 0.0)):
    """Write labels.bin, ventricle_dist.bin and volume.json into folder.

    labels: 3-D integer array (already cropped). distance: same shape, in mm.
    label_names: {id: name}; only ids present in `labels` (and not 0) are listed in volume.json.
    Returns the volume.json dict."""
    folder = Path(folder)
    labels = np.asarray(labels)
    distance = np.asarray(distance, float)
    if labels.ndim != 3 or distance.shape != labels.shape:
        raise ValueError(f"labels {labels.shape} and distance {distance.shape} must be the same 3-D shape")
    labels = integer_labels(labels)
    voxel_to_gltf = np.asarray(voxel_to_gltf, float)

    folder.mkdir(parents=True, exist_ok=True)
    labels.astype("<u2").ravel(order="F").tofile(folder / LABELS_FILE)
    tenths = np.clip(np.rint(distance / DISTANCE_SCALE_MM), 0, UINT16_MAX)
    tenths.astype("<u2").ravel(order="F").tofile(folder / DISTANCE_FILE)

    present = [int(l) for l in np.unique(labels) if l != 0]
    meta = {
        "shape": [int(n) for n in labels.shape],
        "layout": LAYOUT,
        "labels_file": LABELS_FILE, "labels_dtype": "uint16",
        "distance_file": DISTANCE_FILE, "distance_dtype": "uint16", "distance_scale_mm": DISTANCE_SCALE_MM,
        "voxel_size_mm": [float(s) for s in voxel_size_mm],
        "voxel_to_gltf": voxel_to_gltf.tolist(),
        "voxel_to_unity": (TO_UNITY @ voxel_to_gltf).tolist(),
        "labels": {str(l): label_names.get(l, f"label_{l}") for l in present},
        "ventricle_labels": sorted(int(l) for l in ventricle_labels),
        "crop_offset_vox": [int(o) for o in crop_offset_vox],
        "source": str(source),
        "origin_mm": [float(o) for o in origin_mm],
    }
    (folder / "volume.json").write_text(json.dumps(meta, indent=2))
    return meta


def export_volume(mask, out, origin, margin_vox=10, labels_json=None):
    """Crop `mask` (an integer label NIfTI with a _labels.json sidecar), compute the ventricle distance and
    write the volume folder `out`. `origin` is an origin.json path. Returns the volume.json dict."""
    img = nib.load(mask)
    labels = integer_labels(np.asanyarray(img.dataobj))
    if labels.ndim != 3:
        raise ValueError(f"expected a 3-D label image, got shape {labels.shape}")
    sidecar = Path(labels_json) if labels_json else sidecar_path(mask)
    if not sidecar.exists():
        raise FileNotFoundError(f"no label sidecar at {sidecar}; re-run seg_modal.py or pass --labels")
    info = read_labels(sidecar)
    origin_mm = read_origin(origin)

    lo, hi = crop_box(labels, margin_vox)
    crop = labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    names = {l: info.get(l, {}).get("name", f"label_{l}") for l in (int(v) for v in np.unique(crop)) if l != 0}
    ventricles = sorted(l for l, name in names.items() if group(l, name) == "ventricle")
    voxel_size_mm = nib.affines.voxel_sizes(img.affine)
    distance = ventricle_distance(crop, ventricles, voxel_size_mm)

    return write_volume(out, crop, distance, voxel_to_gltf=voxel_to_gltf_matrix(img.affine, lo, origin_mm),
                        voxel_size_mm=voxel_size_mm, label_names=names, ventricle_labels=ventricles,
                        crop_offset_vox=lo, source=mask, origin_mm=origin_mm)


def corner_points(meta):
    """Scene-frame positions of the 8 corner voxel centres of the exported crop."""
    n = np.array(meta["shape"]) - 1
    corners = np.array([[i, j, k, 1] for i in (0, n[0]) for j in (0, n[1]) for k in (0, n[2])], float)
    return (np.array(meta["voxel_to_gltf"]) @ corners.T).T[:, :3]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mask", type=Path, help="integer label volume, e.g. masks/<scan>_brain.nii.gz")
    parser.add_argument("out", type=Path, help="output folder, e.g. meshes/<sub>_brain/volume")
    parser.add_argument("--origin", type=Path, required=True,
                        help="origin.json of the mesh folder, so the volume lines up with its meshes")
    parser.add_argument("--margin-vox", type=int, default=10, help="voxels kept around the brain (default 10)")
    parser.add_argument("--labels", type=Path, help="label JSON (default: <mask>_labels.json beside the mask)")
    args = parser.parse_args()

    try:
        meta = export_volume(args.mask, args.out, args.origin, args.margin_vox, args.labels)
    except (ValueError, FileNotFoundError) as e:
        parser.exit(1, f"error: {e}\n")

    print(f"shape {meta['shape']} voxels of {np.round(meta['voxel_size_mm'], 3).tolist()} mm, "
          f"crop offset {meta['crop_offset_vox']}")
    for name in (LABELS_FILE, DISTANCE_FILE, "volume.json"):
        print(f"  {args.out / name}: {(args.out / name).stat().st_size:,} bytes")
    print(f"{len(meta['labels'])} labels, ventricles {meta['ventricle_labels']}")
    points = corner_points(meta)
    for axis, lo, hi in zip("xyz", points.min(axis=0), points.max(axis=0)):
        print(f"  scene {axis}: {lo:+.4f} .. {hi:+.4f} m")


if __name__ == "__main__":
    main()
