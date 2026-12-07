"""Evaluate a straight electrode path (entry -> target) against an exported label volume (export_volume.py).

  python trajectory.py meshes/<sub>_brain/volume --entry x y z --target x y z [--margin-mm 3] [--step-mm 0.5] [--json]

entry and target are in the scene frame (glTF axes, metres, origin.json subtracted), the same frame as
manifest.json centroid_m. Reports the path length, the regions it passes through in order, its closest
approach to a ventricle and flags. This is the reference implementation: ticket 006's C# evaluator must
reproduce tests/fixtures/trajectories/expected.json exactly, so every step below is spelled out:

  length_mm = sqrt(dx*dx + dy*dy + dz*dz) * 1000, d = target - entry
  samples   = max(2, ceil(length_mm / step_mm) + 1)
  sample s  : t = s / (samples - 1), p = entry + d * t (p = target exactly for the last sample),
              depth = length_mm * s / (samples - 1)
  voxel v   = inv(voxel_to_gltf) @ [p, 1]  (double precision; the inverse by cofactors, see affine_inverse)
  label     = labels[floor(v + 0.5)], 0 if that voxel is outside the volume
  distance  = trilinear interpolation of ventricle_dist * 0.1 at v clamped to [0, n - 1] (x, then y, then z,
              each step a + (b - a) * f);
              samples whose nearest voxel is outside are skipped
  rounding  = y = x * 10^k, half away from zero on y, / 10^k at output only (k = 1 for depths and length,
              2 for min_ventricle_mm): .NET's Math.Round(x, k, MidpointRounding.AwayFromZero)
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

FLAG_ORDER = ("enters_ventricle", "ventricle_margin", "target_outside_volume")


class Volume:
    """A volume folder from export_volume.py: labels and distance (mm) as Fortran-indexed 3-D arrays."""

    def __init__(self, meta, labels, distance_mm):
        self.meta = meta
        self.shape = tuple(meta["shape"])
        self.labels = labels
        self.distance_mm = distance_mm
        self.voxel_to_gltf = np.array(meta["voxel_to_gltf"], dtype=np.float64)
        self.gltf_to_voxel = affine_inverse(self.voxel_to_gltf)
        self.names = {int(k): v for k, v in meta["labels"].items()}
        self.ventricle_labels = set(meta["ventricle_labels"])


def load_volume(folder):
    folder = Path(folder)
    meta = json.loads((folder / "volume.json").read_text())
    shape = tuple(meta["shape"])
    labels = np.fromfile(folder / meta["labels_file"], dtype="<u2").reshape(shape, order="F")
    tenths = np.fromfile(folder / meta["distance_file"], dtype="<u2").reshape(shape, order="F")
    return Volume(meta, labels, tenths.astype(np.float64) * meta["distance_scale_mm"])


def affine_inverse(matrix):
    """Inverse of a 4x4 affine (last row 0 0 0 1) by cofactors, in plain float arithmetic. Spelled out
    (rather than np.linalg.inv) so the C# port computes the same bits: a sample exactly on a voxel
    boundary then rounds the same way in both."""
    a = [[float(matrix[r][c]) for c in range(4)] for r in range(4)]
    if a[3] != [0.0, 0.0, 0.0, 1.0]:
        raise ValueError("voxel_to_gltf must be affine (last row 0 0 0 1)")
    cof = [[a[1][1] * a[2][2] - a[1][2] * a[2][1], a[0][2] * a[2][1] - a[0][1] * a[2][2], a[0][1] * a[1][2] - a[0][2] * a[1][1]],
           [a[1][2] * a[2][0] - a[1][0] * a[2][2], a[0][0] * a[2][2] - a[0][2] * a[2][0], a[0][2] * a[1][0] - a[0][0] * a[1][2]],
           [a[1][0] * a[2][1] - a[1][1] * a[2][0], a[0][1] * a[2][0] - a[0][0] * a[2][1], a[0][0] * a[1][1] - a[0][1] * a[1][0]]]
    det = a[0][0] * cof[0][0] + a[0][1] * cof[1][0] + a[0][2] * cof[2][0]
    if det == 0.0:
        raise ValueError("voxel_to_gltf is singular")
    inv = [[cof[r][c] / det for c in range(3)] for r in range(3)]
    # one Newton step, inv += inv @ (I - A @ inv), to undo the rounding of cof / det: a 1 mm axis-aligned
    # grid then gets exactly 1000 per metre rather than 999.9999999999999
    resid = [[(1.0 if r == c else 0.0) - (a[r][0] * inv[0][c] + a[r][1] * inv[1][c] + a[r][2] * inv[2][c])
              for c in range(3)] for r in range(3)]
    inv = [[inv[r][c] + (inv[r][0] * resid[0][c] + inv[r][1] * resid[1][c] + inv[r][2] * resid[2][c])
            for c in range(3)] for r in range(3)]
    for r in range(3):
        inv[r].append(-(inv[r][0] * a[0][3] + inv[r][1] * a[1][3] + inv[r][2] * a[2][3]))
    return np.array(inv + [[0.0, 0.0, 0.0, 1.0]])


def round_half_up(x, places):
    """.NET's Math.Round(x, places, MidpointRounding.AwayFromZero): scale, round half away from zero, unscale."""
    scale = 10.0 ** places
    y = x * scale
    whole = math.floor(y) if y >= 0 else math.ceil(y)
    if abs(y - whole) >= 0.5:
        whole += 1 if y >= 0 else -1
    return whole / scale


def nearest_voxel(volume, v):
    """floor(v + 0.5) per axis, or None outside the volume."""
    index = tuple(math.floor(c + 0.5) for c in v)
    return index if all(0 <= i < n for i, n in zip(index, volume.shape)) else None


def trilinear(grid, v):
    """Trilinear interpolation of grid at continuous voxel coordinate v, clamped to [0, n - 1] per axis."""
    lo, hi, f = [], [], []
    for c, n in zip(v, grid.shape):
        c = min(max(c, 0.0), n - 1.0)
        i = math.floor(c)
        lo.append(i)
        hi.append(min(i + 1, n - 1))
        f.append(c - i)
    (x0, y0, z0), (x1, y1, z1), (fx, fy, fz) = lo, hi, f
    c00 = lerp(grid[x0, y0, z0], grid[x1, y0, z0], fx)
    c10 = lerp(grid[x0, y1, z0], grid[x1, y1, z0], fx)
    c01 = lerp(grid[x0, y0, z1], grid[x1, y0, z1], fx)
    c11 = lerp(grid[x0, y1, z1], grid[x1, y1, z1], fx)
    return float(lerp(lerp(c00, c10, fy), lerp(c01, c11, fy), fz))


def lerp(a, b, f):
    """a + (b - a) * f: exactly a when a == b, so a flat distance field interpolates to itself."""
    return a + (b - a) * f


def label_name(volume, label):
    return volume.names.get(label, f"label-{label}")


def evaluate(volume, entry_m, target_m, margin_mm=3.0, step_mm=0.5):
    entry = [float(c) for c in entry_m]
    target = [float(c) for c in target_m]
    d = [t - e for e, t in zip(entry, target)]
    length_mm = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) * 1000
    samples = max(2, math.ceil(length_mm / step_mm) + 1)
    m = volume.gltf_to_voxel

    labels, depths = [], []
    min_mm, min_at = None, None
    entered = target_outside = False
    for s in range(samples):
        t = s / (samples - 1)
        p = target if s == samples - 1 else [entry[i] + d[i] * t for i in range(3)]
        depth = length_mm * s / (samples - 1)
        v = [m[r, 0] * p[0] + m[r, 1] * p[1] + m[r, 2] * p[2] + m[r, 3] for r in range(3)]
        index = nearest_voxel(volume, v)
        label = 0 if index is None else int(volume.labels[index])
        labels.append(label)
        depths.append(depth)
        if index is None:
            target_outside = s == samples - 1
            continue
        entered |= label in volume.ventricle_labels
        dist = trilinear(volume.distance_mm, v)
        if min_mm is None or dist < min_mm:
            min_mm, min_at = dist, depth

    regions = []
    for s, label in enumerate(labels):
        if label == 0:
            continue
        if s > 0 and labels[s - 1] == label:
            regions[-1]["to_mm"] = round_half_up(depths[s], 1)
        else:
            regions.append({"name": label_name(volume, label), "label": label,
                            "from_mm": round_half_up(depths[s], 1), "to_mm": round_half_up(depths[s], 1)})

    flags = []
    if entered:
        flags.append("enters_ventricle")
    if min_mm is not None and min_mm < margin_mm:
        flags.append("ventricle_margin")
    if target_outside:
        flags.append("target_outside_volume")

    return {
        "entry_m": entry, "target_m": target, "margin_mm": float(margin_mm), "step_mm": float(step_mm),
        "length_mm": round_half_up(length_mm, 1),
        "samples": samples,
        "target_label": label_name(volume, labels[-1]) if labels[-1] else None,
        "regions": regions,
        "min_ventricle_mm": None if min_mm is None else round_half_up(min_mm, 2),
        "min_ventricle_at_mm": None if min_at is None else round_half_up(min_at, 1),
        "flags": flags,
    }


def summary(result):
    lines = [f"{result['length_mm']:.1f} mm, {result['samples']} samples, target in "
             f"{result['target_label'] or 'nothing (label 0)'}"]
    for r in result["regions"]:
        lines.append(f"  {r['from_mm']:6.1f} - {r['to_mm']:6.1f} mm  {r['name']} ({r['label']})")
    if result["min_ventricle_mm"] is None:
        lines.append("no sample inside the volume")
    else:
        lines.append(f"closest ventricle {result['min_ventricle_mm']:.2f} mm at depth "
                     f"{result['min_ventricle_at_mm']:.1f} mm (margin {result['margin_mm']:g} mm)")
    lines.append("flags: " + (", ".join(result["flags"]) or "none"))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("volume", type=Path, help="volume folder from export_volume.py")
    parser.add_argument("--entry", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"),
                        help="scene frame, metres")
    parser.add_argument("--target", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"),
                        help="scene frame, metres")
    parser.add_argument("--margin-mm", type=float, default=3.0, help="flag paths closer than this to a ventricle")
    parser.add_argument("--step-mm", type=float, default=0.5, help="sample spacing along the path")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    # Before Python 3.13, argparse takes "-1e-05" for an option; scene coordinates often print that way.
    parser._negative_number_matcher = re.compile(r"^-(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
    args = parser.parse_args()
    if args.step_mm <= 0:
        parser.error("--step-mm must be positive")
    result = evaluate(load_volume(args.volume), args.entry, args.target, args.margin_mm, args.step_mm)
    print(json.dumps(result, indent=2) if args.json else summary(result))


if __name__ == "__main__":
    main()
