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
