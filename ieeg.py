"""BIDS iEEG electrodes -> electrodes.json in the scene frame, grouped into sEEG shafts with a fitted line each.

  python ieeg.py <sub-X[_ses-Y]_space-Z_electrodes.tsv> <out/electrodes.json> --origin meshes/<sub>_brain/origin.json

The coordsystem file is found next to the TSV (`_electrodes.tsv` -> `_coordsystem.json`) unless --coordsystem
is given. origin.json must come from the mesh folder of the same subject's T1 (mesh_masks.py). Positions are
in the scene frame used by manifest.json: glTF axes, metres, origin.json subtracted.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from mesh_masks import ras_to_gltf_axes, read_origin

FRAME = "scene glTF metres, origin.json subtracted"
ASSUMES = "coordinates are in the T1 used for meshing (scanner RAS)"
UNITS_TO_MM = {"m": 1000.0, "cm": 10.0, "mm": 1.0}
SUBJECT_SPACES = {"ScanRAS", "ACPC"}
TEMPLATE_ERROR = "template space: needs registration to the subject (not supported yet)"
MISSING = "n/a"
NAME_INDEX = re.compile(r"^(.+?)(\d+)$")


def coordsystem_path(tsv):
    tsv = Path(tsv)
    if not tsv.name.endswith("_electrodes.tsv"):
        raise ValueError(f"{tsv.name}: expected a BIDS *_electrodes.tsv")
    return tsv.with_name(tsv.name[: -len("_electrodes.tsv")] + "_coordsystem.json")


def units_to_mm(units):
    if units not in UNITS_TO_MM:
        raise ValueError(f"iEEGCoordinateUnits {units!r} not supported (need m, cm or mm)")
    return UNITS_TO_MM[units]


def check_coord_system(system, assume_scanras=False):
    """Return a warning (or None) for a usable coordinate system; raise ValueError otherwise."""
    if system == "ScanRAS":
        return None
    if system == "ACPC":
        return ("warning: ACPC coordinates are used as scanner RAS; this is only right if the meshed T1 "
                "is the dataset's ACPC-aligned T1")
    if system == "Other":
        if assume_scanras:
            return "warning: coordinate system 'Other' treated as scanner RAS (--assume-scanras)"
        raise ValueError("coordinate system 'Other': pass --assume-scanras if these are scanner RAS of the meshed T1")
    if system == "Pixels":
        raise ValueError(f"coordinate system 'Pixels' (2-D photo coordinates): {TEMPLATE_ERROR}")
    raise ValueError(f"coordinate system {system!r}: {TEMPLATE_ERROR}")


def split_name(name):
    """'LA12' -> ('LA', 12); "LA'3" -> ("LA'", 3); a name without a trailing number -> (name, 0)."""
    match = NAME_INDEX.match(name)
    return (match.group(1), int(match.group(2))) if match else (name, 0)


def value(row, key):
    v = row.get(key)
    return None if v is None or v.strip() in ("", MISSING) else v.strip()


def number(row, key):
    v = value(row, key)
    return None if v is None else float(v)


def read_tsv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    columns = set(rows[0]) if rows else set()
    missing = [c for c in ("name", "x", "y", "z") if c not in columns]
    if missing:
        raise ValueError(f"{Path(path).name}: missing column(s) {', '.join(missing)}")
    names = [r["name"].strip() for r in rows]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"duplicate electrode names: {', '.join(duplicates)}")
    return rows


def fit_line(points):
    """Least-squares line through points (N x 3, mm): (centre, unit direction, perpendicular RMSE in mm)."""
    centre = points.mean(axis=0)
    centred = points - centre
    direction = np.linalg.svd(centred, full_matrices=False)[2][0]
    perpendicular = centred - np.outer(centred @ direction, direction)
    return centre, direction, float(np.sqrt((perpendicular ** 2).sum(axis=1).mean()))


def rounded(v, places):
    return None if v is None else np.round(np.asarray(v, float), places).tolist()


def shaft_entry(name, contacts, margin_straight_mm):
    """contacts: [(index, electrode name, scene mm or None)], sorted by index."""
    localised = [(i, n, p) for i, n, p in contacts if p is not None]
    entry = {"name": name, "contacts": [n for _, n, _ in contacts], "n_localised": len(localised),
             "straight": False, "fit_rmse_mm": None, "tip_m": None, "outer_m": None, "direction": None,
             "length_mm": None}
    if len(localised) < 2:
        return entry
    points = np.array([p for _, _, p in localised])
    centre, direction, rmse = fit_line(points)
    entry["fit_rmse_mm"] = round(rmse, 2)
    tip, outer = (centre + ((p - centre) @ direction) * direction for p in (points[0], points[-1]))
    length = float(np.linalg.norm(outer - tip))
    if rmse > margin_straight_mm or length == 0:
        return entry
    entry.update(straight=True, tip_m=rounded(tip / 1000, 4), outer_m=rounded(outer / 1000, 4),
                 direction=rounded((outer - tip) / length, 4), length_mm=round(length, 2))
    return entry


def load_electrodes(tsv, origin_mm, coordsystem=None, margin_straight_mm=1.5, assume_scanras=False):
    """Read a BIDS electrodes.tsv (+ coordsystem.json) and return the electrodes.json dict.
    Warnings go to stderr. Raises ValueError for anything unsupported."""
    tsv = Path(tsv)
    coordsystem = Path(coordsystem) if coordsystem else coordsystem_path(tsv)
    meta = json.loads(coordsystem.read_text())
    system = meta.get("iEEGCoordinateSystem", MISSING)
    units = meta.get("iEEGCoordinateUnits", MISSING)
    warning = check_coord_system(system, assume_scanras)
    scale = units_to_mm(units)
    if warning:
        print(warning, file=sys.stderr)

    rows = read_tsv(tsv)
    electrodes, shafts = [], {}
    for row in rows:
        name = row["name"].strip()
        xyz = [number(row, k) for k in ("x", "y", "z")]
        scene_mm = None
        if None not in xyz:
            scene_mm = ras_to_gltf_axes((np.array([xyz]) * scale) - np.asarray(origin_mm, float))[0]
        prefix, index = split_name(name)
        shaft = value(row, "group") or prefix
        size = number(row, "size")
        electrodes.append({"name": name, "shaft": shaft, "index": index,
                           "position_m": rounded(None if scene_mm is None else scene_mm / 1000, 4),
                           "size_mm2": size, "type": value(row, "type"), "hemisphere": value(row, "hemisphere")})
        shafts.setdefault(shaft, []).append((index, name, scene_mm))

    return {"source": tsv.name, "coord_system": system, "units_in": units, "frame": FRAME, "assumes": ASSUMES,
            "electrodes": electrodes,
            "shafts": [shaft_entry(name, sorted(contacts, key=lambda c: c[0]), margin_straight_mm)
                       for name, contacts in shafts.items()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tsv", type=Path, help="BIDS *_electrodes.tsv")
    parser.add_argument("out", type=Path, help="electrodes.json to write")
    parser.add_argument("--origin", type=Path, required=True, help="origin.json of the same subject's brain meshes")
    parser.add_argument("--coordsystem", type=Path, help="default: the *_coordsystem.json next to the TSV")
    parser.add_argument("--margin-straight-mm", type=float, default=1.5,
                        help="a shaft is straight if its line-fit RMSE is at most this (default 1.5)")
    parser.add_argument("--assume-scanras", action="store_true",
                        help="treat iEEGCoordinateSystem 'Other' as scanner RAS of the meshed T1")
    args = parser.parse_args()
    try:
        result = load_electrodes(args.tsv, read_origin(args.origin), args.coordsystem,
                                 args.margin_straight_mm, args.assume_scanras)
    except ValueError as e:
        sys.exit(f"error: {e}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    for s in result["shafts"]:
        line = (f"straight, rmse {s['fit_rmse_mm']:.2f} mm, {s['length_mm']:.1f} mm" if s["straight"]
                else f"not straight (rmse {s['fit_rmse_mm']} mm)")
        print(f"{s['name']:8s} {s['n_localised']:3d}/{len(s['contacts'])} localised  {line}")
    print(f"{len(result['electrodes'])} contacts, {len(result['shafts'])} shafts -> {args.out}")


if __name__ == "__main__":
    main()
