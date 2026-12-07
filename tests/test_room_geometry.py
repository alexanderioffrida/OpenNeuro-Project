import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from room_geometry import apply, room_frame

ROOT = Path(__file__).resolve().parents[1]
WIDTH, DEPTH, CEILING = 4.0, 3.0, 2.6
DESK_SIZE, DESK_HEIGHT, DESK_YAW = (1.4, 0.7), 0.74, 12.0
DESK_CENTRE = np.array([0.8, DESK_HEIGHT, -0.6])
SEAT_SIZE, SEAT_HEIGHT = 0.45, 0.45


def rot_y(deg):
    return Rotation.from_euler("y", deg, degrees=True).as_matrix()


def grid_quad(centre, u, v, normal, n=8):
    """A rectangle centre +- u/2 +- v/2 as an n x n grid of triangles whose winding makes them face `normal`."""
    s = np.linspace(-0.5, 0.5, n + 1)
    a, b = np.meshgrid(s, s, indexing="ij")
    vertices = centre + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    p, q, r, t = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = np.vstack([np.column_stack([p, q, r]), np.column_stack([p, r, t])])
    if np.cross(u, v) @ normal < 0:
        faces = faces[:, ::-1]
    return vertices, faces


def combine(parts):
    vertices, faces, offset = [], [], 0
    for v, f in parts:
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.vstack(vertices), np.vstack(faces)


def room_mesh(ceiling=True, floor=True, desk=True, seat=True, floor_scale=1.0):
    """Box room in true room coordinates (+Y up, floor at 0); normals face into the room / up."""
    X, Y, Z = np.eye(3)
    w, d, h = WIDTH, DEPTH, CEILING
    parts = []
    if floor:
        parts.append(grid_quad(np.zeros(3), X * w * floor_scale, Z * d * floor_scale, Y))
    if ceiling:
        parts.append(grid_quad(Y * h, X * w, Z * d, -Y))
    parts += [grid_quad(np.array([-w / 2, h / 2, 0]), Y * h, Z * d, X),
              grid_quad(np.array([w / 2, h / 2, 0]), Y * h, Z * d, -X),
              grid_quad(np.array([0, h / 2, -d / 2]), X * w, Y * h, Z),
              grid_quad(np.array([0, h / 2, d / 2]), X * w, Y * h, -Z)]
    if desk:
        r = rot_y(DESK_YAW)
        parts.append(grid_quad(DESK_CENTRE, r @ X * DESK_SIZE[0], r @ Z * DESK_SIZE[1], Y))
    if seat:
        parts.append(grid_quad(np.array([0.5, SEAT_HEIGHT, 0.3]), X * SEAT_SIZE, Z * SEAT_SIZE, Y))
    return combine(parts)


def scan(seed=0, **room):
    """The room seen through a random similarity (the 'VGGT frame'), with 20 cameras at 1.5 m whose
    image-up is the true up plus ~5 degrees of noise."""
    rng = np.random.default_rng(seed)
    vertices, faces = room_mesh(**room)
    rotation = Rotation.random(random_state=seed).as_matrix()
    scale = rng.uniform(0.3, 3.0)
    offset = rng.uniform(-5, 5, 3)
    to_vggt = lambda p: scale * (np.asarray(p) @ rotation.T) + offset
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    cams = np.column_stack([1.2 * np.cos(angles), np.full(20, 1.5), 0.9 * np.sin(angles)])
    ups = []
    for _ in angles:
        axis = rng.normal(size=3)
        axis -= axis[1] * np.array([0, 1, 0])
        tilt = Rotation.from_rotvec(np.radians(5) * axis / np.linalg.norm(axis)).as_matrix()
        ups.append(rotation @ tilt @ np.array([0.0, 1.0, 0.0]))
    return to_vggt(vertices), faces, to_vggt(cams), np.array(ups), to_vggt


def yaw_of(direction):
    return np.degrees(np.arctan2(-direction[2], direction[0])) % 180.0


def yaw_close(a, b, tol):
    diff = (a - b) % 180.0
    return min(diff, 180.0 - diff) <= tol


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_scaled_from_ceiling(seed):
    vertices, faces, cams, ups, to_vggt = scan(seed)
    r = room_frame(vertices, faces, cams, ups, ceiling_m=CEILING)
    t = np.array(r["transform"])

    # a proper similarity: rotation with det > 0, uniform scale
    rotation = t[:3, :3] / r["scale"]
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9) and np.linalg.det(rotation) > 0

    # the true floor lands on y = 0 and the true ceiling on 2.6
    corners = np.array([[x, 0, z] for x in (-2, 2) for z in (-1.5, 1.5)], float)
    assert np.abs(apply(t, to_vggt(corners))[:, 1]).max() < 1e-3
    assert np.abs(apply(t, to_vggt(corners + [0, CEILING, 0]))[:, 1] - CEILING).max() < 1e-3
    assert r["floor_m"] == 0.0 and r["ceiling_found"] and abs(r["ceiling_m"] - CEILING) < 1e-3
    assert r["scaled_from"] == "ceiling"
    assert abs(r["bbox_m"][0][1]) < 1e-3
    assert np.allclose(np.array(r["bbox_m"][0])[[0, 2]], -np.array(r["bbox_m"][1])[[0, 2]], atol=1e-3)

    desk = r["desk"]
    assert abs(desk["height_m"] - DESK_HEIGHT) <= 0.01
    assert abs(desk["size_m"][0] - 1.4) <= 0.02 and abs(desk["size_m"][1] - 0.7) <= 0.02
    assert abs(desk["area_m2"] - 1.4 * 0.7) < 0.02
    # yaw is relative to the output +X, which keeps the scan's arbitrary yaw: map the desk's long side through
    long_side = apply(t, to_vggt([rot_y(DESK_YAW) @ [1, 0, 0]])) - apply(t, to_vggt([[0, 0, 0]]))
    assert yaw_close(desk["yaw_deg"], yaw_of(long_side[0]), 1.0)
    assert np.allclose(desk["center_m"], apply(t, to_vggt([DESK_CENTRE]))[0], atol=0.02)
    assert r["check"] == {"desk_height_m": desk["height_m"]}
    # up_in is the true up in the scan frame
    true_up = to_vggt([[0, 1, 0]])[0] - to_vggt([[0, 0, 0]])[0]
    assert np.allclose(r["up_in"], true_up / np.linalg.norm(true_up), atol=1e-3)


@pytest.mark.parametrize("seed", [0, 5])
def test_scaled_from_desk(seed):
    vertices, faces, cams, ups, _ = scan(seed)
    r = room_frame(vertices, faces, cams, ups, desk_m=DESK_HEIGHT)
    assert r["scaled_from"] == "desk"
    assert abs(r["ceiling_m"] - CEILING) <= 0.03
    assert r["check"] == {"ceiling_height_m": r["ceiling_m"]}
    assert abs(r["desk"]["height_m"] - DESK_HEIGHT) <= 0.01


def test_chair_seat_is_not_the_desk_and_desk_is_not_the_floor():
    vertices, faces, cams, ups, to_vggt = scan(7)
    for kwargs in ({"ceiling_m": CEILING}, {"desk_m": DESK_HEIGHT}):
        r = room_frame(vertices, faces, cams, ups, **kwargs)
        assert abs(r["desk"]["height_m"] - DESK_HEIGHT) <= 0.01
        assert r["desk"]["size_m"][0] > 1.0
        floor_point = apply(r["transform"], to_vggt([[1.0, 0.0, 1.0]]))[0]
        assert abs(floor_point[1]) < 1e-3
    # even with the desk inside desk_range_m search widened down to the seat, the desk wins on area
    r = room_frame(vertices, faces, cams, ups, ceiling_m=CEILING, desk_range_m=(0.3, 1.0))
    assert abs(r["desk"]["height_m"] - DESK_HEIGHT) <= 0.01


def test_no_desk_gives_null():
    vertices, faces, cams, ups, _ = scan(2, desk=False, seat=False)
    r = room_frame(vertices, faces, cams, ups, ceiling_m=CEILING)
    assert r["desk"] is None and r["check"] == {"desk_height_m": None}


def test_open_top_room():
    vertices, faces, cams, ups, _ = scan(4, ceiling=False)
    with pytest.raises(ValueError, match="no ceiling found"):
        room_frame(vertices, faces, cams, ups, ceiling_m=CEILING)
    r = room_frame(vertices, faces, cams, ups, desk_m=DESK_HEIGHT)
    assert r["ceiling_found"] is False and r["ceiling_m"] is None
    assert abs(r["desk"]["height_m"] - DESK_HEIGHT) <= 0.01


@pytest.mark.parametrize("kwargs", [{}, {"ceiling_m": 2.6, "desk_m": 0.74}])
def test_needs_exactly_one_scale(kwargs):
    vertices, faces, cams, ups, _ = scan(0)
    with pytest.raises(ValueError, match="a video has no scale; measure the ceiling or desk height"):
        room_frame(vertices, faces, cams, ups, **kwargs)


def test_too_little_horizontal_area():
    # walls only, plus a 0.4 x 0.3 m scrap of floor: well under 2 % of the area
    vertices, faces, cams, ups, _ = scan(1, ceiling=False, desk=False, seat=False, floor_scale=0.1)
    with pytest.raises(ValueError, match="could not find a floor"):
        room_frame(vertices, faces, cams, ups, ceiling_m=CEILING)


def test_apply_matches_hand_computation():
    rng = np.random.default_rng(9)
    t = np.eye(4)
    t[:3, :3] = 1.7 * Rotation.random(random_state=9).as_matrix()
    t[:3, 3] = [0.3, -2.0, 5.0]
    points = rng.normal(size=(10, 3))
    by_hand = np.array([(t @ np.append(p, 1.0))[:3] for p in points])
    assert np.allclose(apply(t, points), by_hand)
    assert np.allclose(apply(t.tolist(), points), by_hand)


def test_imports_only_numpy_and_scipy():
    tree = ast.parse((ROOT / "room_geometry.py").read_text())
    modules = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    modules |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert modules <= {"numpy", "scipy"}
