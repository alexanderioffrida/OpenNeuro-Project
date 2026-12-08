"""Run video_to_scan.py on a Modal GPU, or re-fuse a saved scan on a Modal CPU.

    modal run room_modal.py --video data/room/ROOM.mov --ceiling 2.62            # -> meshes/room/
    modal run room_modal.py --video data/room/ROOM.mov --desk 0.74 --frames 72 --gpu L40S
    modal run room_modal.py --video data/room/ROOM.mov --ceiling 2.62 --sweep 24,48,72,96
        # one container per frame count, in parallel; prints peak GPU memory, time and the check height
        # for each, and writes meshes/room/sweep/f<N>/ + meshes/room/sweep/sweep.json
    modal run room_modal.py --refuse meshes/room --trunc 8 --conf-percentile 60 --out meshes/room/t8
        # CPU only, seconds: fusion, room geometry and output again from meshes/room/vggt.npz.
        # Without --out it overwrites meshes/room; without --ceiling/--desk it scales as the scan did.

Fusion settings (--conf-percentile, --voxel-divisor, --trunc, --smooth) default to video_to_scan.py's.
The VGGT checkpoint (~5 GB) is cached in the `vggt-weights` Modal volume, so only the first run downloads it.
Every scan's vggt.npz is also kept in the `openneuro-room-vggt` volume under its hash, so --refuse uploads
nothing unless the npz came from elsewhere.
VGGT runs in bf16: about 11 GB at 50 frames, 21 GB at 100, so an L4 (24 GB) is the default.
"""
import hashlib
import io
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

import modal

app = modal.App("openneuro-room")

VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"  # facebookresearch/vggt main, 2026-12-07
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0", "libgomp1")
    # one resolve, so nothing drags numpy past VGGT's numpy<2 pin
    .pip_install("torch==2.3.1", "torchvision==0.18.1", "numpy==1.26.4", "open3d==0.18.0", "scipy", "pillow",
                 "trimesh", "fast-simplification", "huggingface_hub", "einops", "safetensors",
                 f"vggt @ git+https://github.com/facebookresearch/vggt.git@{VGGT_COMMIT}")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_python_source("video_to_scan", "room_geometry")
)
weights_volume = modal.Volume.from_name("vggt-weights", create_if_missing=True)
RUNS_VOLUME, RUNS = "openneuro-room-vggt", "/runs"
runs_volume = modal.Volume.from_name(RUNS_VOLUME, create_if_missing=True)


def digest(path):
    """First 16 hex digits of the file's SHA-256: the npz's name in the runs volume."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def tar_folder(folder):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for f in sorted(Path(folder).iterdir()):
            tar.add(f, arcname=f.name)
    return buffer.getvalue()


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=3600,
              volumes={"/cache": weights_volume, RUNS: runs_volume})
def scan(video: bytes, suffix: str, ceiling_m: float | None, desk_m: float | None, frames: int,
         fusion: str, faces: int, options: dict) -> tuple[dict, bytes]:
    """Returns the room.json report and a tar of the output folder (vggt.npz included)."""
    import video_to_scan

    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp, "video" + suffix), Path(tmp, "out")
        src.write_bytes(video)
        report = video_to_scan.scan(src, out, ceiling_m, desk_m, frames, fusion, faces, **options)
        weights_volume.commit()  # keep the downloaded checkpoint for next time
        npz = out / video_to_scan.VGGT_FILE
        shutil.copyfile(npz, f"{RUNS}/{digest(npz)}.npz")
        runs_volume.commit()
        return report, tar_folder(out)


@app.function(image=image, cpu=8, memory=16384, timeout=900, volumes={RUNS: runs_volume})
def fuse(key: str, label: str, ceiling_m: float | None, desk_m: float | None, fusion: str, faces: int,
         options: dict) -> tuple[dict, bytes]:
    """Re-fuse the runs volume's <key>.npz on CPU; returns the report and a tar of the new outputs."""
    import video_to_scan

    with tempfile.TemporaryDirectory() as tmp:
        report = video_to_scan.refuse(f"{RUNS}/{key}.npz", tmp, ceiling_m, desk_m, fusion, faces, label=label,
                                      **options)
        return report, tar_folder(tmp)


def unpack(blob, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        for member in tar.getmembers():
            if member.isfile() and "/" not in member.name and not member.name.startswith("."):
                (folder / member.name).write_bytes(tar.extractfile(member).read())


def refuse_remote(source, out, ceiling, desk, fusion, faces, options):
    """Re-fuse source (a scan folder or its vggt.npz) on Modal, uploading the npz only if the volume lacks it."""
    import video_to_scan

    src = Path(source)
    npz = src / video_to_scan.VGGT_FILE if src.is_dir() else src
    if not npz.exists():
        raise SystemExit(f"{npz} not found: scans before 2026-12-08 didn't save VGGT's output, so rescan once")
    key = digest(npz)
    if f"{key}.npz" not in {Path(entry.path).name for entry in runs_volume.listdir("/")}:
        print(f"uploading {npz} ({npz.stat().st_size / 1e6:.0f} MB) to the {RUNS_VOLUME} volume, once")
        with runs_volume.batch_upload() as batch:
            batch.put_file(str(npz), f"/{key}.npz")
    out = Path(out) if out else npz.parent
    report, blob = fuse.remote(key, str(npz), ceiling, desk, fusion, faces, options)
    unpack(blob, out)
    print(video_to_scan.summary(report))
    print(f"-> {out}/room.glb; view: http://127.0.0.1:8000/viewer.html?dir={out}")


@app.local_entrypoint()
def main(video: str = "", refuse: str = "", ceiling: float = None, desk: float = None, frames: int = 48,
         fusion: str = "tsdf", faces: int = 300_000, gpu: str = "L4", out: str = "", sweep: str = "",
         conf_percentile: float = None, voxel_divisor: float = None, trunc: float = None, smooth: int = None):
    import video_to_scan

    options = {k: v for k, v in dict(conf_percentile=conf_percentile, voxel_divisor=voxel_divisor,
                                     trunc_voxels=trunc, smooth_iterations=smooth).items() if v is not None}
    if refuse:
        if ceiling is not None and desk is not None:
            raise SystemExit("Give at most one of --ceiling or --desk.")
        return refuse_remote(refuse, out, ceiling, desk, fusion, faces, options)
    if not video:
        raise SystemExit("Pass --video (a new scan) or --refuse (a folder with vggt.npz from an earlier scan).")
    if (ceiling is None) == (desk is None):
        raise SystemExit("A video has no scale: pass exactly one of --ceiling or --desk (metres, tape-measured).")
    out = out or "meshes/room"
    src = Path(video)
    data, run = src.read_bytes(), scan.with_options(gpu=gpu)
    print(f"{src.name}: {len(data) / 1e6:.0f} MB, GPU {gpu}")
    if not sweep:
        report, blob = run.remote(data, src.suffix, ceiling, desk, frames, fusion, faces, options)
        unpack(blob, Path(out))
        print(video_to_scan.summary(report))
        print(f"-> {out}/room.glb; view: http://127.0.0.1:8000/viewer.html?dir={out}")
        print(f"   re-fuse with other settings (CPU, seconds): modal run room_modal.py --refuse {out} --trunc 8")
        return

    counts = [int(n) for n in sweep.split(",")]
    rows = []
    for n, result in zip(counts, run.starmap([(data, src.suffix, ceiling, desk, n, fusion, faces, options)
                                              for n in counts], return_exceptions=True)):
        if isinstance(result, Exception):
            rows.append({"frames": n, "error": f"{type(result).__name__}: {result}"})
            print(f"f{n}: failed: {result}")
            continue
        report, blob = result
        unpack(blob, Path(out) / "sweep" / f"f{n}")
        rows.append({"frames": n, "peak_gb": report["vggt"]["peak_gb"], "inference_s": report["vggt"]["inference_s"],
                     "total_s": report["timings"]["total_s"], "check": report["check"],
                     "desk_m": (report.get("desk") or {}).get("height_m"), "triangles": report["triangles"]})
    (Path(out) / "sweep").mkdir(parents=True, exist_ok=True)
    (Path(out) / "sweep" / "sweep.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{'frames':>6} {'peak GB':>8} {'VGGT s':>7} {'total s':>8}  check")
    for r in rows:
        if "error" in r:
            print(f"{r['frames']:>6}  {r['error']}")
        else:
            print(f"{r['frames']:>6} {r['peak_gb']!s:>8} {r['inference_s']:>7} {r['total_s']:>8}  {r['check']}")
