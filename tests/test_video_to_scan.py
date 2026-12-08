"""video_to_scan.py pieces that run without a GPU, VGGT or a video. TSDF fusion runs only if open3d is installed."""
import json

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy import ndimage

import video_to_scan as v2s


def rotation(axis, degrees):
    return trimesh.transformations.rotation_matrix(np.radians(degrees), axis)[:3, :3]


def camera(centre, rot):
    """World-to-camera [R|t] for a camera at `centre` whose world-to-camera rotation is `rot`."""
    return np.hstack([rot, (-rot @ np.asarray(centre, float))[:, None]])


def test_pick_sharpest_takes_best_per_window():
    scores = [1, 5, 2, 9, 3, 3, 0, 7, 1]
    assert v2s.pick_sharpest(scores, 3) == [1, 3, 7]
    assert v2s.pick_sharpest([4, 2], 5) == [0, 1]


def test_sharpness_prefers_sharp_images(tmp_path):
    board = (np.indices((200, 200)).sum(axis=0) // 10 % 2 * 255).astype(np.uint8)
    Image.fromarray(board).save(tmp_path / "sharp.jpg", quality=95)
    Image.fromarray(ndimage.gaussian_filter(board.astype(float), 4).astype(np.uint8)).save(tmp_path / "blur.jpg", quality=95)
    assert v2s.sharpness(tmp_path / "sharp.jpg") > 5 * v2s.sharpness(tmp_path / "blur.jpg")


def test_valid_mask_matches_vggt_preprocessing():
    assert v2s.preprocess_mode(1920, 1080) == "crop" and v2s.preprocess_mode(1080, 1920) == "pad"
    landscape = v2s.valid_mask(1920, 1080, "crop")
    assert landscape.shape == (294, 518) and landscape.all()  # 1080 * 518 / 1920 rounded to a multiple of 14
    portrait = v2s.valid_mask(1080, 1920, "pad")
    assert portrait.shape == (518, 518)
    columns = np.flatnonzero(portrait.any(axis=0))
    assert (columns[0], columns[-1] + 1) == (112, 406) and portrait[:, 112].all()  # 294 wide, centred


def test_camera_centres_and_up():
    rot = rotation([1, 0, 0], 20) @ rotation([0, 1, 0], 35)
    centres, up = v2s.camera_centres_and_up(np.stack([camera([1.0, -2.0, 0.5], rot)]))
    assert np.allclose(centres[0], [1.0, -2.0, 0.5])
    assert np.allclose(up[0], rot.T @ [0, -1, 0])


def test_unproject_inverts_projection():
    rot = rotation([0, 1, 0], 30)
    ext = camera([0.2, 0.1, -1.0], rot)
    K = np.array([[300.0, 0, 64], [0, 300.0, 48], [0, 0, 1]])
    depth = np.full((1, 96, 128), 2.5)
    keep = np.zeros_like(depth, dtype=bool)
    keep[0, 10, 20] = keep[0, 50, 100] = True
    points, frame = v2s.unproject(depth, keep, ext[None], K[None])
    in_camera = points @ rot.T + ext[:, 3]
    pixels = in_camera @ K.T
    assert np.allclose(pixels[:, :2] / pixels[:, 2:], [[20, 10], [100, 50]])
    assert np.allclose(in_camera[:, 2], 2.5) and frame.tolist() == [0, 0]


def test_keep_mask_drops_padding_bad_depth_and_low_confidence():
    depth = np.ones((1, 4, 4))
    depth[0, 0, 0] = 0
    depth[0, 0, 1] = np.nan
    conf = np.arange(16, dtype=float).reshape(1, 4, 4)
    valid = np.ones((4, 4), bool)
    valid[:, 3] = False
    keep = v2s.keep_mask(depth, conf, valid, conf_percentile=50)
    assert not keep[0, 0, 0] and not keep[0, 0, 1] and not keep[0, :, 3].any()
    assert keep.sum() == 5  # top half of the 10 usable pixels' confidences


def test_keep_large_components_drops_floaters():
    big = trimesh.creation.icosphere(subdivisions=3)
    small = trimesh.creation.icosphere(subdivisions=0, radius=0.01)
    both = trimesh.util.concatenate([big, small.apply_translation([5, 0, 0])])
    colours = np.random.default_rng(0).random((len(both.vertices), 3))
    verts, faces, cols = v2s.keep_large_components(both.vertices, both.faces, colours, min_share=0.1)
    assert len(faces) == len(big.faces) and len(verts) == len(big.vertices)
    assert np.allclose(cols, colours[:len(big.vertices)])


def test_orient_towards_cameras_flips_outward_rooms():
    room = trimesh.creation.box([4, 2.5, 3])  # trimesh boxes face outward; seen from inside that's wrong
    centres = np.array([[0.0, 0.2, 0.0], [1.0, 0.0, -0.5]])
    faces = v2s.orient_towards_cameras(room.vertices, room.faces, centres)
    middle = room.vertices[faces].mean(axis=1)
    assert np.all((v2s.face_normals(room.vertices, faces) * (centres[0] - middle)).sum(axis=1) > 0)
    assert np.array_equal(v2s.orient_towards_cameras(room.vertices, faces, centres), faces)  # already inward: unchanged


def test_decimate_mm_keeps_shape_and_colours():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.1)
    colours = np.where(sphere.vertices[:, :1] > 0, [1.0, 0, 0], [0, 0, 1.0])
    verts, faces, cols = v2s.decimate_mm(sphere.vertices, sphere.faces, colours, 1000)
    assert len(faces) <= 1100 and len(cols) == len(verts)
    assert np.allclose(np.linalg.norm(verts, axis=1), 0.1, atol=0.003)
    right = verts[:, 0] > 0.02
    assert np.allclose(cols[right], [1, 0, 0])
    same = v2s.decimate_mm(sphere.vertices, sphere.faces, colours, 0)
    assert same[1] is sphere.faces


def test_write_outputs_round_trip(tmp_path):
    box = trimesh.creation.box([4, 2.5, 3])
    colours = np.tile([0.5, 0.25, 1.0], (len(box.vertices), 1))
    v2s.write_outputs(tmp_path, box.vertices, box.faces, colours, {"scaled_from": "ceiling"})
    room = trimesh.load(tmp_path / "room.glb", force="mesh", process=False)
    assert len(room.faces) == 12
    assert np.allclose(room.visual.vertex_colors[:, :3], [128, 64, 255], atol=1)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest[0]["name"] == "room" and manifest[0]["vertex_colors"] is True
    assert json.loads((tmp_path / "room.json").read_text())["scaled_from"] == "ceiling"
    assert (tmp_path / "scene.glb").exists()


def test_scan_needs_exactly_one_height():
    with pytest.raises(ValueError, match="no scale"):
        v2s.scan("room.mov", "out")
    with pytest.raises(ValueError, match="no scale"):
        v2s.scan("room.mov", "out", ceiling_m=2.6, desk_m=0.74)


def test_fuse_tsdf_rebuilds_a_wall():
    pytest.importorskip("open3d")
    K = np.array([[200.0, 0, 64], [0, 200.0, 48], [0, 0, 1]])
    extrinsic, depth = [], []
    u, v = np.meshgrid(np.arange(128), np.arange(96))
    for x in (-0.3, 0.0, 0.3):  # three cameras side by side, all looking at the wall z = 3
        extrinsic.append(camera([x, 0, 0], np.eye(3)))
        depth.append(np.full((96, 128), 3.0))
    extrinsic, depth = np.stack(extrinsic), np.stack(depth)
    colour = np.full(depth.shape + (3,), 0.5)
    keep = np.ones(depth.shape, bool)
    verts, faces, cols, voxel = v2s.fuse_tsdf(colour, depth, keep, extrinsic, np.stack([K] * 3))
    assert len(faces) > 100 and np.allclose(verts[:, 2], 3.0, atol=3 * voxel)
    faces = v2s.orient_towards_cameras(verts, faces, np.array([[0.0, 0, 0]]))
    assert np.mean(v2s.face_normals(verts, faces)[:, 2] < 0) > 0.9  # the wall faces the cameras


# ---------- end to end: synthetic room -> depth maps -> TSDF -> room_geometry (needs open3d) ----------

ROOM_MIN, ROOM_MAX = np.array([-2.0, 0.0, -1.5]), np.array([2.0, 2.6, 1.5])  # metres, +Y up
DESK_Y, DESK_X, DESK_Z = 0.74, (0.3, 1.7), (-1.2, -0.5)


def render_room(centre, yaw, pitch, width=320, height=240, f=160.0):
    """Depth map (along the optical axis) of the room box plus a desk top, for an OpenCV camera."""
    forward = np.array([np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)])
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rot = np.stack([right, down, forward])  # world -> camera rows
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.stack([(u - width / 2) / f, (v - height / 2) / f, np.ones_like(u, float)], axis=-1) @ rot  # depth 1
    with np.errstate(divide="ignore", invalid="ignore"):
        walls = np.where(rays > 0, (ROOM_MAX - centre) / rays, (ROOM_MIN - centre) / rays)
        depth = np.nanmin(np.where(walls > 0, walls, np.inf), axis=-1)
        t_desk = (DESK_Y - centre[1]) / rays[..., 1]
    hit = centre + t_desk[..., None] * rays
    on_desk = (t_desk > 0) & (t_desk < depth) & (hit[..., 0] > DESK_X[0]) & (hit[..., 0] < DESK_X[1]) \
        & (hit[..., 2] > DESK_Z[0]) & (hit[..., 2] < DESK_Z[1])
    depth = np.where(on_desk, t_desk, depth)
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    return depth, rot, K


def vggt_like_scene():
    """16 cameras around the room centre, then everything moved into a VGGT-like frame: y-down (OpenCV),
    turned 30 degrees about the vertical, half scale, shifted. room_geometry has to undo all of it."""
    flip = np.diag([1.0, -1.0, -1.0])                      # +Y up -> +Y down, still a rotation
    q = flip @ rotation([0, 1, 0], 30)
    s, o = 0.5, np.array([0.3, -0.2, 1.0])
    depth, extrinsic, intrinsic = [], [], []
    for n in range(16):
        centre = np.array([0.8 * np.cos(n * np.pi / 8), 1.5, 0.6 * np.sin(n * np.pi / 8)])
        d, rot, K = render_room(centre, yaw=n * np.pi / 8, pitch=np.radians(-25 if n % 2 else 20))
        r2 = rot @ q.T                                     # x_cam = R Q^T (x' - o') with x' = s Q x + o
        c2 = s * q @ centre + o
        depth.append(s * d)
        extrinsic.append(np.hstack([r2, (-r2 @ c2)[:, None]]))
        intrinsic.append(K)
    depth = np.stack(depth)
    return depth, np.stack(extrinsic), np.stack(intrinsic)


@pytest.mark.parametrize("scale_from, noise", [("ceiling", 0.0), ("desk", 0.0), ("ceiling", 0.01)])
def test_end_to_end_synthetic_room(scale_from, noise):
    """Fusion + smoothing + room_geometry recover metric scale, floor, ceiling and desk, with 1 % depth noise too.
    (Per-pixel noise of 2 % still breaks it: then the scale comes out wrong, which is what room.json's
    warnings and the cross-check height are for.)"""
    pytest.importorskip("open3d")
    import room_geometry

    depth, extrinsic, intrinsic = vggt_like_scene()
    depth = depth * (1 + noise * np.random.default_rng(1).standard_normal(depth.shape))
    colour = np.full(depth.shape + (3,), 0.6)
    keep = np.isfinite(depth) & (depth > 0)
    verts, faces, cols, _ = v2s.fuse_tsdf(colour, depth, keep, extrinsic, intrinsic, voxel=0.01)  # 2 cm real
    centres, ups = v2s.camera_centres_and_up(extrinsic)
    verts = v2s.smooth(verts, faces, 10)
    verts, faces, cols = v2s.keep_large_components(verts, faces, cols)
    faces = v2s.orient_towards_cameras(verts, faces, centres)
    heights = {"ceiling_m": 2.6} if scale_from == "ceiling" else {"desk_m": DESK_Y}
    report = room_geometry.room_frame(verts, faces, centres, ups, **heights)
    room = room_geometry.apply(report["transform"], verts)

    assert np.linalg.det(np.asarray(report["transform"])[:3, :3]) > 0      # no mirror
    assert abs(report["scale"] - 2.0) < 0.06                                # undoes the half scale
    assert abs(np.percentile(room[:, 1], 0.5)) < 0.04                       # floor at y = 0
    assert abs(np.percentile(room[:, 1], 99.5) - 2.6) < 0.06                # ceiling at 2.6 m
    assert report["desk"] is not None and abs(report["desk"]["height_m"] - DESK_Y) < 0.03
    assert abs(report["desk"]["size_m"][0] - 1.4) < 0.08 and abs(report["desk"]["size_m"][1] - 0.7) < 0.08
    if scale_from == "desk":
        assert abs(report["check"]["ceiling_height_m"] - 2.6) < 0.08
    assert v2s.plausibility_warnings(report) == []


def synthetic_vggt_result():
    """Uniform confidence, so every pixel survives the filter: random per-pixel confidence would punch
    salt-and-pepper holes that lose the desk at any setting (real VGGT confidence is smooth across an image)."""
    depth, extrinsic, intrinsic = vggt_like_scene()
    colour = np.full(depth.shape + (3,), 0.6, dtype=np.float32)
    conf = np.full(depth.shape, 2.0, dtype=np.float32)
    return {"colour": colour, "depth": depth.astype(np.float32), "conf": conf,
            "valid": np.ones(depth.shape[1:], bool), "extrinsic": extrinsic, "intrinsic": intrinsic,
            "stats": {"device": "NVIDIA L4", "peak_gb": 11.9}}


def test_save_and_load_vggt_round_trip(tmp_path):
    result = synthetic_vggt_result()
    meta = {"source": "room.mov", "candidates": 64, "frames": 16, "ceiling_m": 2.6, "desk_m": None,
            "timings": {"frames_s": 1.0, "vggt_s": 2.0}}
    v2s.save_vggt(tmp_path / v2s.VGGT_FILE, result, meta)
    loaded, loaded_meta = v2s.load_vggt(tmp_path / v2s.VGGT_FILE)
    assert loaded_meta == meta and loaded["stats"] == result["stats"]
    for key in ("depth", "conf", "valid", "extrinsic", "intrinsic"):
        assert np.array_equal(loaded[key], result[key])
    assert np.allclose(loaded["colour"], result["colour"], atol=0.5 / 255)


def test_refuse_reruns_fusion_from_the_npz(tmp_path):
    """A saved scan re-fuses with new settings and the scan's own scale, without video or GPU."""
    pytest.importorskip("open3d")
    meta = {"source": "room.mov", "candidates": 64, "frames": 16, "ceiling_m": 2.6, "desk_m": None,
            "timings": {"frames_s": 1.0, "vggt_s": 2.0}}
    v2s.save_vggt(tmp_path / v2s.VGGT_FILE, synthetic_vggt_result(), meta)
    report = v2s.refuse(tmp_path / v2s.VGGT_FILE, tmp_path / "t8", trunc_voxels=8, conf_percentile=40)
    assert report["refused_from"] == v2s.VGGT_FILE and report["scaled_from"] == "ceiling"
    assert report["trunc_voxels"] == 8 and report["conf_percentile"] == 40
    assert report["desk"] is not None and abs(report["desk"]["height_m"] - DESK_Y) < 0.03
    assert json.loads((tmp_path / "t8" / "room.json").read_text())["trunc_voxels"] == 8
    assert "re-fused from vggt.npz" in v2s.summary(report)
    desk = v2s.refuse(tmp_path / v2s.VGGT_FILE, tmp_path / "desk", desk_m=DESK_Y)  # override the stored scale
    assert desk["scaled_from"] == "desk"


def test_plausibility_warnings():
    assert v2s.plausibility_warnings({"scaled_from": "ceiling", "desk": None})[0].startswith("no desk")
    assert "unusual" in v2s.plausibility_warnings({"scaled_from": "ceiling", "desk": {"height_m": 1.1}})[0]
    assert v2s.plausibility_warnings({"scaled_from": "ceiling", "desk": {"height_m": 0.74}}) == []
    assert "unusual" in v2s.plausibility_warnings({"scaled_from": "desk", "ceiling_m": 5.2})[0]
    assert v2s.plausibility_warnings({"scaled_from": "desk", "ceiling_m": 2.6}) == []
