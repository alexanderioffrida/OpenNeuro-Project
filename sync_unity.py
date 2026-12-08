"""Copy a generated mesh folder into the Unity project's StreamingAssets, where BrainLoader reads it at runtime.

    python sync_unity.py meshes/sub-01_brain            # -> unity/Assets/StreamingAssets/meshes/sub-01_brain/
    python sync_unity.py meshes/room

Copies the per-structure GLBs and the JSON sidecars (manifest.json, origin.json, room.json, ...). Skips the
viewer's combined `scene.glb` and anything in subfolders (e.g. `volume/`). The destination is generated: it is
emptied first and is gitignored. Never edit it by hand; re-mesh and sync again.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DEST = ROOT / "unity" / "Assets" / "StreamingAssets" / "meshes"
SKIP = {"scene.glb"}
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


def files_to_copy(src):
    """The GLBs and JSON files directly in `src`, sorted, minus the viewer-only ones."""
    return sorted(p for p in Path(src).iterdir()
                  if p.is_file() and p.suffix in (".glb", ".json") and p.name not in SKIP)


def check(src, files):
    """Problems that would make the Unity scene silently incomplete: LFS pointers instead of meshes, and
    manifest entries with no GLB."""
    problems = []
    pointers = []
    for p in files:
        if p.suffix == ".glb":
            with open(p, "rb") as f:
                if f.read(len(LFS_POINTER)) == LFS_POINTER:
                    pointers.append(p.name)
    if pointers:
        problems.append(f"{len(pointers)} GLB(s) are Git LFS pointers, not meshes, e.g. {pointers[0]} "
                        f"(run `git lfs pull`)")
    manifest = Path(src) / "manifest.json"
    if manifest.exists():
        names = {p.stem for p in files if p.suffix == ".glb"}
        missing = [e["name"] for e in json.loads(manifest.read_text()) if e["name"] not in names]
        if missing:
            problems.append(f"manifest.json lists {len(missing)} structure(s) with no GLB: {', '.join(missing[:5])}")
    return problems


def sync(src, dest_root=DEFAULT_DEST):
    """Replace `dest_root/<src folder name>/` with the files from `src`. Returns the destination folder."""
    src = Path(src)
    if not src.is_dir():
        raise FileNotFoundError(f"{src} is not a folder")
    files = files_to_copy(src)
    if not files:
        raise ValueError(f"{src} has no .glb or .json files")
    problems = check(src, files)
    if problems:
        raise ValueError("; ".join(problems))
    dest = Path(dest_root) / src.name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for p in files:
        shutil.copy2(p, dest / p.name)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+", type=Path, help="mesh folders, e.g. meshes/sub-01_brain")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args(argv)
    for folder in args.folders:
        try:
            dest = sync(folder, args.dest)
        except (OSError, ValueError) as e:
            sys.exit(f"sync_unity: {folder}: {e}")
        print(f"{folder} -> {dest} ({len(list(dest.iterdir()))} files)")


if __name__ == "__main__":
    main()
