"""Run video_to_scan.py on a Modal GPU.

    modal run room_modal.py --video data/room/ROOM.mov --ceiling 2.62            # -> meshes/room/
    modal run room_modal.py --video data/room/ROOM.mov --desk 0.74 --frames 72 --gpu L40S
    modal run room_modal.py --video data/room/ROOM.mov --ceiling 2.62 --sweep 24,48,72,96
        # one container per frame count, in parallel; prints peak GPU memory, time and the check height
        # for each, and writes meshes/room/sweep/f<N>/ + meshes/room/sweep/sweep.json

The VGGT checkpoint (~5 GB) is cached in the `vggt-weights` Modal volume, so only the first run downloads it.
VGGT runs in bf16: about 11 GB at 50 frames, 21 GB at 100, so an L4 (24 GB) is the default.
"""
import io
import json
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


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=3600, volumes={"/cache": weights_volume})
def scan(video: bytes, suffix: str, ceiling_m: float | None, desk_m: float | None, frames: int,
         fusion: str, faces: int) -> tuple[dict, bytes]:
    """Returns the room.json report and a tar of the output folder."""
    import video_to_scan

    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp, "video" + suffix), Path(tmp, "out")
        src.write_bytes(video)
        report = video_to_scan.scan(src, out, ceiling_m, desk_m, frames, fusion, faces)
        weights_volume.commit()  # keep the downloaded checkpoint for next time
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            for f in sorted(out.iterdir()):
                tar.add(f, arcname=f.name)
        return report, buffer.getvalue()


def unpack(blob, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        for member in tar.getmembers():
            if member.isfile() and "/" not in member.name and not member.name.startswith("."):
                (folder / member.name).write_bytes(tar.extractfile(member).read())


@app.local_entrypoint()
def main(video: str, ceiling: float = None, desk: float = None, frames: int = 48, fusion: str = "tsdf",
         faces: int = 300_000, gpu: str = "L4", out: str = "meshes/room", sweep: str = ""):
    import video_to_scan

    if (ceiling is None) == (desk is None):
        raise SystemExit("A video has no scale: pass exactly one of --ceiling or --desk (metres, tape-measured).")
    src = Path(video)
    data, run = src.read_bytes(), scan.with_options(gpu=gpu)
    print(f"{src.name}: {len(data) / 1e6:.0f} MB, GPU {gpu}")
    if not sweep:
        report, blob = run.remote(data, src.suffix, ceiling, desk, frames, fusion, faces)
        unpack(blob, Path(out))
        print(video_to_scan.summary(report))
        print(f"-> {out}/room.glb; view: http://127.0.0.1:8000/viewer.html?dir={out}")
        return

    counts = [int(n) for n in sweep.split(",")]
    rows = []
    for n, result in zip(counts, run.starmap([(data, src.suffix, ceiling, desk, n, fusion, faces) for n in counts],
                                             return_exceptions=True)):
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
