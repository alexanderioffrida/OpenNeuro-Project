"""Phone video of a room -> coloured, metric room mesh with VGGT.

    python video_to_scan.py data/room/ROOM.mov meshes/room --ceiling 2.62      # or --desk 0.74
    modal run room_modal.py --video data/room/ROOM.mov --ceiling 2.62          # the same, on a Modal GPU
    python video_to_scan.py meshes/room/vggt.npz meshes/room/t8 --trunc 8      # re-fuse only: no video, no GPU
    modal run room_modal.py --refuse meshes/room --trunc 8 --out meshes/room/t8  # the same, on a Modal CPU

Writes into the output folder:
  room.glb       the room, glTF axes (+Y up), metres, floor at y = 0, vertex colours  (Unity loads this)
  scene.glb      the same mesh as one node called "room", plus manifest.json  (for viewer.html?dir=...)
  room.json      scale, floor/ceiling/desk, the height you didn't scale from (check it with a tape measure),
                 frames used, fusion settings, VGGT device / peak memory / timings
  vggt.npz       VGGT's output (colour, depth, confidence, cameras) and the scale used, so steps 3-5 can be
                 rerun with other fusion settings in seconds (scans only; ~100 MB, not for git)

Steps:
  1. frames: decode a few candidates per time window and keep the sharpest in each window (blur kills VGGT)
  2. VGGT (Wang et al., CVPR 2025): a camera and a depth map per frame, in one forward pass, bf16 on a GPU
  3. fusion: confidence-filtered depth maps integrated into a TSDF (default) or a Poisson surface (--fusion poisson)
     then light Taubin smoothing (--smooth), so level surfaces read as level despite depth noise
  4. room_geometry.py: up from the cameras and the floor, metric scale from ONE measured height, floor at y = 0
  5. decimate in millimetres (quadric decimation is rough at metre scale), write GLB + room.json

A video has no scale: measure the floor-to-ceiling height (--ceiling) or the desk top (--desk).
Film landscape if you can: portrait frames are padded to a square for VGGT, which wastes resolution.
VGGT-1B weights are licensed for non-commercial use.

Needs (local runs only; Modal's image has them): ffmpeg, torch, open3d, and
`pip install git+https://github.com/facebookresearch/vggt.git`. Everything above step 2 is plain numpy/scipy.
"""
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

VGGT_SIZE = 518  # VGGT's input width (crop mode) or longest side (pad mode)
VGGT_FILE = "vggt.npz"

# Fusion defaults. VGGT's depth maps disagree by a few voxels from frame to frame, which a narrow band
# fuses into stacked, flaky layers; a wider band and only the confident half of the pixels merge them.
CONF_PERCENTILE = 50.0  # drop pixels below this confidence percentile
VOXEL_DIVISOR = 160.0   # voxel = median depth / this
TRUNC_VOXELS = 6.0      # TSDF truncation band, in voxels


# ---------- 1. frames ----------

def video_duration(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
                         check=True, capture_output=True, text=True).stdout.strip()
    return float(out)


def extract_candidates(video, folder, frames, per_window=4, max_width=1280):
    """Decode about frames * per_window evenly spaced frames in one ffmpeg pass (rotation metadata applied)."""
    rate = min(30.0, frames * per_window / max(video_duration(video), 1e-3))
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps={rate:.4f},scale='min({max_width},iw)':-2",
                    "-q:v", "2", str(Path(folder) / "c_%05d.jpg")], check=True)
    return sorted(Path(folder).glob("c_*.jpg"))


def sharpness(path):
    """Variance of the Laplacian of the grey image at half size: higher is sharper."""
    from PIL import Image
    with Image.open(path) as img:
        grey = np.asarray(img.convert("L").reduce(2), dtype=np.float32)
    return float(ndimage.laplace(grey).var())


def pick_sharpest(scores, n):
    """Split the candidates into n consecutive windows and keep the sharpest of each (indices, in order)."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) <= n:
        return list(range(len(scores)))
    return [int(w[np.argmax(scores[w])]) for w in np.array_split(np.arange(len(scores)), n)]


# ---------- 2. VGGT ----------

def preprocess_mode(width, height):
    """VGGT's 'crop' mode keeps full width and would cut the top and bottom off portrait frames; pad those instead."""
    return "crop" if width >= height else "pad"


def valid_mask(width, height, mode, size=VGGT_SIZE):
    """Which pixels of VGGT's input are image rather than padding, for a source frame of width x height.
    Mirrors vggt.utils.load_fn.load_and_preprocess_images."""
    if mode == "crop":
        h = round(height * (size / width) / 14) * 14
        return np.ones((min(h, size), size), dtype=bool)
    if width >= height:
        w, h = size, round(height * (size / width) / 14) * 14
    else:
        w, h = round(width * (size / height) / 14) * 14, size
    mask = np.zeros((size, size), dtype=bool)
    top, left = (size - h) // 2, (size - w) // 2
    mask[top:top + h, left:left + w] = True
    return mask


def run_vggt(frames, weights="facebook/VGGT-1B"):
    """Per frame: colour (S,H,W,3) in 0..1, depth (S,H,W), confidence (S,H,W), valid (H,W),
    world-to-camera extrinsic (S,3,4) and intrinsic (S,3,3), OpenCV convention, in VGGT's unscaled world."""
    import torch
    from PIL import Image
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    with Image.open(frames[0]) as img:
        width, height = img.size
    mode = preprocess_mode(width, height)
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    started = time.time()
    model = VGGT.from_pretrained(weights).to(device).eval()
    loaded = time.time()
    images = load_and_preprocess_images([str(f) for f in frames], mode=mode).to(device)
    dtype = torch.float32
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad(), torch.autocast(device_type=device, dtype=dtype, enabled=cuda):
        pred = model(images)
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"].float(), images.shape[-2:])
    stats = {"weights": weights, "device": torch.cuda.get_device_name(0) if cuda else "cpu", "dtype": str(dtype),
             "frames": len(frames), "input_hw": list(images.shape[-2:]), "mode": mode,
             "load_s": round(loaded - started, 1), "inference_s": round(time.time() - loaded, 1),
             "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None}
    numpy = lambda t: t.float().cpu().numpy()
    return {"colour": numpy(images.permute(0, 2, 3, 1)), "depth": numpy(pred["depth"][0, ..., 0]),
            "conf": numpy(pred["depth_conf"][0]), "extrinsic": numpy(extrinsic[0]), "intrinsic": numpy(intrinsic[0]),
            "valid": valid_mask(width, height, mode)[:images.shape[-2], :images.shape[-1]], "stats": stats}


def camera_centres_and_up(extrinsic):
    """Camera centres and image-up directions in world space, from world-to-camera [R|t] (OpenCV: +Y is image-down)."""
    rotation, translation = extrinsic[:, :, :3], extrinsic[:, :, 3]
    centres = -np.einsum("sji,sj->si", rotation, translation)  # -R^T t
    return centres, -rotation[:, 1, :]                          # R^T (0, -1, 0)


def save_vggt(path, result, meta):
    """VGGT's output plus `meta` (source, frames, scale, timings) in one npz. Colour is stored as uint8,
    which is all fusion uses."""
    np.savez_compressed(path, colour=(np.clip(result["colour"], 0, 1) * 255).round().astype(np.uint8),
                        depth=result["depth"], conf=result["conf"], valid=result["valid"],
                        extrinsic=result["extrinsic"], intrinsic=result["intrinsic"],
                        meta=np.array(json.dumps({**meta, "vggt": result["stats"]})))


def load_vggt(path):
    """(result, meta) as run_vggt and scan made them."""
    with np.load(path) as f:
        result = {k: f[k] for k in ("depth", "conf", "valid", "extrinsic", "intrinsic")}
        result["colour"] = f["colour"].astype(np.float32) / 255
        meta = json.loads(str(f["meta"]))
    result["stats"] = meta.pop("vggt")
    return result, meta


def keep_mask(depth, conf, valid, conf_percentile=CONF_PERCENTILE):
    """Pixels worth fusing: real image, positive finite depth, confidence above the given percentile."""
    keep = valid[None] & np.isfinite(depth) & (depth > 0)
    if keep.any():
        keep &= conf >= np.percentile(conf[keep], conf_percentile)
    return keep


def unproject(depth, keep, extrinsic, intrinsic):
    """World points (N,3) and their frame index (N,) for the kept pixels."""
    height, width = depth.shape[1:]
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    points, index = [], []
    for s, (d, k, e, K) in enumerate(zip(depth, keep, extrinsic, intrinsic)):
        z = d[k]
        camera = np.stack([(u[k] - K[0, 2]) / K[0, 0] * z, (v[k] - K[1, 2]) / K[1, 1] * z, z], axis=1)
        points.append((camera - e[:, 3]) @ e[:, :3])  # R^T (x - t)
        index.append(np.full(len(z), s))
    return np.concatenate(points), np.concatenate(index)


# ---------- 3. fusion ----------

def fuse_tsdf(colour, depth, keep, extrinsic, intrinsic, voxel=None, voxel_divisor=VOXEL_DIVISOR,
              trunc_voxels=TRUNC_VOXELS):
    """Integrate every kept depth map into one TSDF and extract a coloured triangle mesh.
    Units are VGGT's (unscaled), so the voxel size is relative to the scene: median depth / voxel_divisor."""
    import open3d as o3d
    voxel = voxel or float(np.median(depth[keep])) / voxel_divisor
    far = float(np.percentile(depth[keep], 98)) * 1.05
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=trunc_voxels * voxel,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    height, width = depth.shape[1:]
    for c, d, k, e, K in zip(colour, depth, keep, extrinsic, intrinsic):
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray((np.clip(c, 0, 1) * 255).astype(np.uint8))),
            o3d.geometry.Image(np.ascontiguousarray(np.where(k, d, 0).astype(np.float32))),
            depth_scale=1.0, depth_trunc=far, convert_rgb_to_intensity=False)
        pose = np.eye(4)
        pose[:3] = e
        volume.integrate(rgbd, o3d.camera.PinholeCameraIntrinsic(width, height, K[0, 0], K[1, 1], K[0, 2], K[1, 2]), pose)
    mesh = volume.extract_triangle_mesh()
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.asarray(mesh.vertex_colors), voxel


def fuse_poisson(colour, depth, keep, extrinsic, intrinsic, voxel_divisor=VOXEL_DIVISOR, octree_depth=9):
    """Fallback: one point cloud with normals facing the cameras, then screened Poisson, trimmed where points are sparse."""
    import open3d as o3d
    points, frame = unproject(depth, keep, extrinsic, intrinsic)
    centres, _ = camera_centres_and_up(extrinsic)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.colors = o3d.utility.Vector3dVector(colour[keep].astype(np.float64))
    voxel = float(np.median(depth[keep])) / voxel_divisor
    cloud, _, picked = cloud.voxel_down_sample_and_trace(voxel, cloud.get_min_bound(), cloud.get_max_bound())
    frame = frame[[int(np.asarray(ix)[0]) for ix in picked]]  # one source point per voxel decides its camera
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30))
    normals = np.asarray(cloud.normals)
    towards = centres[frame] - np.asarray(cloud.points)
    normals *= np.where((normals * towards).sum(axis=1) < 0, -1.0, 1.0)[:, None]
    cloud.normals = o3d.utility.Vector3dVector(normals)
    mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=octree_depth)
    mesh.remove_vertices_by_mask(np.asarray(density) < np.percentile(density, 10))
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.asarray(mesh.vertex_colors), voxel


def smooth(vertices, faces, iterations=10):
    """Taubin smoothing (no shrinkage). TSDF surfaces from noisy depth are bumpy, and room_geometry.py finds the
    floor, ceiling and desk from face normals within a few degrees of level: on a synthetic room with 1 % depth
    noise, 10 iterations take it from "could not find a floor" to the desk height within 2 mm."""
    if not iterations or len(faces) == 0:
        return vertices
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
    return np.asarray(mesh.filter_smooth_taubin(number_of_iterations=iterations).vertices)


def plausibility_warnings(frame):
    """The height you didn't scale from is the only check on the scale; say so loudly when it's missing or odd."""
    warnings = []
    if frame["scaled_from"] == "ceiling":
        desk = frame.get("desk")
        if desk is None:
            warnings.append("no desk found, so nothing cross-checks the scale: measure the desk and compare, "
                            "or rerun with --desk")
        elif not 0.6 <= desk["height_m"] <= 0.9:
            warnings.append(f"desk height {desk['height_m']} m is unusual: check the ceiling measurement "
                            "(or the desk found may be another surface)")
    else:
        ceiling = frame.get("ceiling_m")
        if ceiling is None:
            warnings.append("no ceiling found, so nothing cross-checks the scale: film the ceiling too")
        elif not 2.1 <= ceiling <= 4.0:
            warnings.append(f"ceiling height {ceiling} m is unusual: check the desk measurement")
    return warnings


def keep_large_components(vertices, faces, colours, min_share=0.01):
    """Drop floating pieces: connected parts with fewer than min_share of the largest part's faces."""
    if len(faces) == 0:
        return vertices, faces, colours
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    graph = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(vertices),) * 2)
    _, part = connected_components(graph, directed=False)
    sizes = np.bincount(part[faces[:, 0]], minlength=part.max() + 1)
    faces = faces[sizes[part[faces[:, 0]]] >= min_share * sizes.max()]
    used, faces = np.unique(faces, return_inverse=True)
    return vertices[used], faces.reshape(-1, 3), colours[used]


def face_normals(vertices, faces):
    n = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def orient_towards_cameras(vertices, faces, centres, sample=20000, seed=0):
    """room_geometry.py expects face normals (from the winding) to point at the cameras, i.e. into the room.
    Flip the whole mesh's winding if most faces point away from their nearest camera."""
    if len(faces) == 0:
        return faces
    pick = np.random.default_rng(seed).choice(len(faces), size=min(sample, len(faces)), replace=False)
    middle = vertices[faces[pick]].mean(axis=1)
    nearest = centres[cKDTree(centres).query(middle)[1]]
    facing = (face_normals(vertices, faces[pick]) * (nearest - middle)).sum(axis=1)
    return faces[:, ::-1].copy() if np.mean(np.sign(facing)) < 0 else faces


# ---------- 5. output ----------

def decimate_mm(vertices_m, faces, colours, target_faces):
    """Quadric decimation in millimetres, back to metres; each new vertex takes the nearest original vertex's colour."""
    if not target_faces or len(faces) <= target_faces:
        return vertices_m, faces, colours
    import fast_simplification
    points_mm, new_faces = fast_simplification.simplify(vertices_m * 1000.0, faces.astype(np.int64),
                                                        target_reduction=1 - target_faces / len(faces))
    colours = colours[cKDTree(vertices_m * 1000.0).query(points_mm)[1]]
    return points_mm / 1000.0, new_faces, colours


def write_outputs(out, vertices, faces, colours, report):
    """room.glb (Unity), scene.glb + manifest.json (viewer.html), room.json."""
    import trimesh
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rgba = np.concatenate([(np.clip(colours, 0, 1) * 255).round(), np.full((len(colours), 1), 255)], axis=1)
    mesh = trimesh.Trimesh(vertices, faces, vertex_colors=rgba.astype(np.uint8), process=False)
    mesh.export(out / "room.glb")
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="room", geom_name="room")
    scene.export(out / "scene.glb")
    manifest = [{"label": 0, "name": "room", "group": None, "hemisphere": None, "color": None, "vertex_colors": True,
                 "triangles": int(len(faces)), "centroid_m": np.round(vertices.mean(axis=0), 4).tolist()}]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "room.json").write_text(json.dumps(report, indent=2))


def check_scale(ceiling_m, desk_m):
    if (ceiling_m is None) == (desk_m is None):
        raise ValueError("A video has no scale: give exactly one of --ceiling or --desk (metres, tape-measured).")


def scan(video, out, ceiling_m=None, desk_m=None, frames=48, fusion="tsdf", faces=300_000,
         weights="facebook/VGGT-1B", **fusion_options):
    """The whole pipeline; returns the room.json report. Runs locally or inside room_modal.py.
    fusion_options: conf_percentile, voxel_divisor, trunc_voxels, smooth_iterations (see fuse_and_write)."""
    check_scale(ceiling_m, desk_m)
    timings, start = {}, time.time()
    with tempfile.TemporaryDirectory() as tmp:
        candidates = extract_candidates(video, tmp, frames)
        if len(candidates) < 2:
            raise ValueError(f"only {len(candidates)} frame(s) decoded from {video}")
        chosen = [candidates[i] for i in pick_sharpest([sharpness(c) for c in candidates], frames)]
        timings["frames_s"] = round(time.time() - start, 1)
        result = run_vggt(chosen, weights)
    timings["vggt_s"] = round(time.time() - start - timings["frames_s"], 1)

    meta = {"source": Path(video).name, "candidates": len(candidates), "frames": len(chosen),
            "ceiling_m": ceiling_m, "desk_m": desk_m, "timings": timings}
    Path(out).mkdir(parents=True, exist_ok=True)
    save_vggt(Path(out) / VGGT_FILE, result, meta)
    return fuse_and_write(result, meta, out, ceiling_m, desk_m, fusion, faces, started=start, **fusion_options)


def refuse(npz, out=None, ceiling_m=None, desk_m=None, fusion="tsdf", faces=300_000, label=None, **fusion_options):
    """Steps 3-5 again from a saved vggt.npz, to try fusion settings without the GPU. Writes next to the npz
    unless `out` is given, and scales from the npz's height unless a ceiling or desk height is given."""
    start = time.time()
    result, meta = load_vggt(npz)
    if ceiling_m is None and desk_m is None:
        ceiling_m, desk_m = meta["ceiling_m"], meta["desk_m"]
    return fuse_and_write(result, meta, out or Path(npz).parent, ceiling_m, desk_m, fusion, faces, started=start,
                          refused_from=label or Path(npz).name, **fusion_options)


def fuse_and_write(result, meta, out, ceiling_m=None, desk_m=None, fusion="tsdf", faces=300_000,
                   conf_percentile=CONF_PERCENTILE, voxel_divisor=VOXEL_DIVISOR, trunc_voxels=TRUNC_VOXELS,
                   smooth_iterations=10, started=None, refused_from=None):
    """Steps 3-5 on VGGT's output (run_vggt or load_vggt); writes the output folder, returns the room.json report."""
    check_scale(ceiling_m, desk_m)
    import room_geometry  # tickets/007-room-geometry.md
    t = time.time()
    keep = keep_mask(result["depth"], result["conf"], result["valid"], conf_percentile)
    views = (result["colour"], result["depth"], keep, result["extrinsic"], result["intrinsic"])
    if fusion == "tsdf":
        vertices, tris, colours, voxel = fuse_tsdf(*views, voxel_divisor=voxel_divisor, trunc_voxels=trunc_voxels)
    else:
        vertices, tris, colours, voxel = fuse_poisson(*views, voxel_divisor=voxel_divisor)
    centres, ups = camera_centres_and_up(result["extrinsic"])
    vertices = smooth(vertices, tris, smooth_iterations)
    vertices, tris, colours = keep_large_components(vertices, tris, colours)
    tris = orient_towards_cameras(vertices, tris, centres)
    timings = {**meta["timings"], "fusion_s": round(time.time() - t, 1)}
    if len(tris) == 0:
        raise ValueError("fusion produced an empty mesh; refilm slower, with more texture and light")

    frame = room_geometry.room_frame(vertices, tris, centres, ups, ceiling_m=ceiling_m, desk_m=desk_m)
    vertices = room_geometry.apply(np.asarray(frame["transform"]), vertices)
    fused_faces = len(tris)
    vertices, tris, colours = decimate_mm(vertices, tris, colours, faces)
    timings["total_s"] = round(time.time() - (started or t), 1)

    report = {"source": meta["source"], "candidates": meta["candidates"], "frames": meta["frames"],
              **({"refused_from": refused_from} if refused_from else {}),
              "fusion": fusion, "voxel_unscaled": voxel, "voxel_divisor": voxel_divisor,
              "trunc_voxels": trunc_voxels, "conf_percentile": conf_percentile,
              "smooth_iterations": smooth_iterations, "warnings": plausibility_warnings(frame),
              "triangles": int(len(tris)), "triangles_fused": int(fused_faces),
              "size_m": np.round(vertices.max(axis=0) - vertices.min(axis=0), 3).tolist(),
              "frame": "glTF axes (+Y up), metres, floor at y = 0", **frame,
              "vggt": result["stats"], "timings": timings}
    write_outputs(out, vertices, tris, colours, report)
    return report


def summary(report):
    desk, vggt, total = report.get("desk"), report["vggt"], report["timings"]["total_s"]
    run = (f"re-fused from {report['refused_from']} in {total} s" if report.get("refused_from")
           else f"{vggt['device']}, peak {vggt['peak_gb']} GB, {total} s")
    lines = [f"{report['triangles']} triangles, {report['size_m']} m, from {report['frames']} frames ({run})",
             f"fusion: {report['fusion']}, top {100 - report['conf_percentile']:g} % confidence, "
             f"voxel = median depth / {report['voxel_divisor']:g}, band {report['trunc_voxels']:g} voxels",
             f"scaled from {report['scaled_from']}; check against your tape measure: {report['check']}",
             f"desk: {desk['height_m']} m high, {desk['size_m']} m" if desk else "desk: not found"]
    lines += [f"WARNING: {w}" for w in report.get("warnings", [])]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help=f"a video, or a {VGGT_FILE} from an earlier scan to re-fuse")
    parser.add_argument("out", type=Path, nargs="?",
                        help=f"output folder, e.g. meshes/room (re-fuse: defaults to the {VGGT_FILE}'s folder)")
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--ceiling", type=float, help="floor-to-ceiling height in metres (re-fuse: default as scanned)")
    scale.add_argument("--desk", type=float, help="floor-to-desk-top height in metres")
    parser.add_argument("--frames", type=int, default=48, help="frames given to VGGT (default 48; ~11 GB in bf16)")
    parser.add_argument("--fusion", choices=["tsdf", "poisson"], default="tsdf")
    parser.add_argument("--faces", type=int, default=300_000, help="decimate to this many triangles (0: keep all)")
    parser.add_argument("--weights", default="facebook/VGGT-1B")
    parser.add_argument("--conf-percentile", type=float, default=CONF_PERCENTILE,
                        help=f"drop depth pixels below this confidence percentile (default {CONF_PERCENTILE:g})")
    parser.add_argument("--voxel-divisor", type=float, default=VOXEL_DIVISOR,
                        help=f"voxel = median depth / this; smaller is coarser (default {VOXEL_DIVISOR:g})")
    parser.add_argument("--trunc", type=float, default=TRUNC_VOXELS,
                        help=f"TSDF truncation band in voxels; wider merges more (default {TRUNC_VOXELS:g})")
    parser.add_argument("--smooth", type=int, default=10, help="Taubin smoothing iterations after fusion (0: none)")
    args = parser.parse_args()
    options = dict(conf_percentile=args.conf_percentile, voxel_divisor=args.voxel_divisor,
                   trunc_voxels=args.trunc, smooth_iterations=args.smooth)
    if args.input.suffix == ".npz":
        out = args.out or args.input.parent
        report = refuse(args.input, out, args.ceiling, args.desk, args.fusion, args.faces, **options)
    elif args.out is None:
        parser.error("give an output folder, e.g. meshes/room")
    else:
        out = args.out
        report = scan(args.input, out, args.ceiling, args.desk, args.frames, args.fusion, args.faces,
                      args.weights, **options)
    print(summary(report))
    print(f"-> {out}/room.glb; view: http://127.0.0.1:8000/viewer.html?dir={out}")


if __name__ == "__main__":
    main()
