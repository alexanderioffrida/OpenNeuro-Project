from pathlib import Path
import modal

app = modal.App("openneuro-seg")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("TotalSegmentator")
    .run_commands("totalseg_download_weights -t total_mr") # bake weights into the image once
)

@app.function(image=image, cpu=8, memory=16384, timeout=1800)
def segment(name: str, scan: bytes) -> tuple[str, bytes]:
    import tempfile
    from totalsegmentator.python_api import totalsegmentator
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d, "in.nii.gz"), Path(d, "mask.nii.gz")
        src.write_bytes(scan)
        totalsegmentator(src, out, task="total_mr", ml=True, device="cpu", quiet=True)
        return name, out.read_bytes()

@app.local_entrypoint()
def main(folder: str = "data", out: str = "masks"):
    scans = sorted(Path(folder).rglob("*_T1w.nii.gz"))
    Path(out).mkdir(exist_ok=True)
    # starmap runs one container per scan, all at once
    for name, mask in segment.starmap((p.name, p.read_bytes()) for p in scans):
        Path(out, name.replace(".nii.gz", "_mask.nii.gz")).write_bytes(mask)
        print("wrote", name)