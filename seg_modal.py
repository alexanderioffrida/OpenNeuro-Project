"""Segment T1w scans on Modal.

  total: TotalSegmentator total_mr (whole body; brain is one intracranial label)  -> masks/<scan>_mask.nii.gz
  brain: FastSurfer --seg_only (~95 cortical + subcortical regions, GPU)          -> masks/<scan>_brain.nii.gz

Each mask gets a sidecar <mask>_labels.json mapping label IDs to names (and colours for FastSurfer).

  modal run seg_modal.py                 # both steps
  modal run seg_modal.py --step brain    # just FastSurfer
  FASTSURFER_GPU=none modal run seg_modal.py   # FastSurfer on CPU (slow; no GPU or Modal payment method needed)

Modal creates every function in the app on each run, so a GPU it can't provide blocks both steps.
"""
import os
from pathlib import Path
import modal

app = modal.App("openneuro-seg")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("TotalSegmentator")
    .run_commands("totalseg_download_weights -t total_mr") # bake weights into the image once
)

FASTSURFER_TAG = "cu126-v2.6.1"  # pin: the docs recommend a versioned tag for reproducible results
FASTSURFER_GPU = None if os.environ.get("FASTSURFER_GPU", "L4").lower() == "none" else os.environ.get("FASTSURFER_GPU", "L4")
FASTSURFER_LUT = "/fastsurfer/FastSurferCNN/config/FreeSurferColorLUT.txt"
fastsurfer_image = (
    modal.Image.from_registry(f"deepmi/fastsurfer:{FASTSURFER_TAG}")
    .entrypoint([])  # the image's entrypoint is run_fastsurfer.sh; Modal needs a plain shell
    .run_commands("python3 /fastsurfer/FastSurferCNN/download_checkpoints.py --vinn") # bake weights, as above
)


@app.function(image=image, cpu=8, memory=16384, timeout=1800)
def segment(name: str, scan: bytes) -> tuple[str, bytes, dict[int, str]]:
    import tempfile
    from totalsegmentator.python_api import totalsegmentator
    from totalsegmentator.map_to_binary import class_map
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d, "in.nii.gz"), Path(d, "mask.nii.gz")
        src.write_bytes(scan)
        totalsegmentator(src, out, task="total_mr", ml=True, device="cpu", quiet=True)
        return name, out.read_bytes(), dict(class_map["total_mr"])


@app.function(image=fastsurfer_image, gpu=FASTSURFER_GPU, cpu=8, memory=16384, timeout=3600)
def parcellate(name: str, scan: bytes) -> tuple[str, bytes, str]:
    """FastSurferVINN segmentation only (no surfaces, so no FreeSurfer licence needed).
    --keepgeom keeps the scan's own voxel grid, so the output lines up with the TotalSegmentator mask."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        src = Path(d, "in.nii.gz")
        src.write_bytes(scan)
        subprocess.run(["/fastsurfer/run_fastsurfer.sh", "--t1", str(src), "--sd", d, "--sid", "subj",
                        "--seg_only", "--keepgeom", "--no_cereb", "--no_hypothal",
                        "--device", "cuda" if FASTSURFER_GPU else "cpu", "--threads", "max", "--allow_root"], check=True)
        seg = Path(d, "subj", "mri", "aparc.DKTatlas+aseg.deep.mgz")
        return name, seg.read_bytes(), Path(FASTSURFER_LUT).read_text()


@app.local_entrypoint()
def main(folder: str = "data", out: str = "masks", step: str = "all"):
    import tempfile
    import nibabel as nib
    import numpy as np
    from labels import parse_lut, sidecar_path, write_labels

    if step not in ("all", "total", "brain"):
        raise SystemExit(f"--step must be all, total or brain, not {step!r}")
    scans = sorted(Path(folder).rglob("*_T1w.nii.gz"))
    Path(out).mkdir(exist_ok=True)
    # starmap runs one container per scan, all at once

    if step in ("all", "total"):
        for name, mask, names in segment.starmap((p.name, p.read_bytes()) for p in scans):
            dest = Path(out, name.replace(".nii.gz", "_mask.nii.gz"))
            dest.write_bytes(mask)
            write_labels(sidecar_path(dest), {k: {"name": v} for k, v in names.items()},
                         source="TotalSegmentator total_mr")
            print("wrote", dest)

    if step in ("all", "brain"):
        for name, mgz, lut in parcellate.starmap((p.name, p.read_bytes()) for p in scans):
            dest = Path(out, name.replace(".nii.gz", "_brain.nii.gz"))
            with tempfile.NamedTemporaryFile(suffix=".mgz") as f:  # nibabel picks the format from the suffix
                f.write(mgz)
                f.flush()
                img = nib.load(f.name)
                data = np.asanyarray(img.dataobj).astype(np.int16)
            nib.save(nib.Nifti1Image(data, img.affine), dest)  # same .nii.gz format as the TotalSegmentator masks
            present = {int(v) for v in np.unique(data) if v > 0}
            write_labels(sidecar_path(dest), parse_lut(lut, keep=present),
                         source=f"FastSurfer {FASTSURFER_TAG} aparc.DKTatlas+aseg.deep")
            print("wrote", dest, f"({len(present)} labels)")
