"""Turn a VGGT room reconstruction (arbitrary frame and scale) into a metric room: +Y up, floor at y = 0,
footprint centred on the origin, and the desk found.

    report = room_frame(vertices, faces, cam_positions, cam_up, ceiling_m=2.6)
    room_vertices = apply(report["transform"], vertices)

The input frame is VGGT's (OpenCV convention, first camera at the origin). Face normals come from the
winding; the fusion step orients faces toward the cameras, so a floor faces up and a ceiling down.
A video has no scale, so one tape-measured height (ceiling or desk) is required. The transform is a
similarity with a proper rotation (no mirror), so its output is right-handed and directly glTF.
numpy/scipy only.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

REFINE_DEG = (25.0, 15.0, 8.0)  # cones around up for horizontal faces, narrowing each pass
MIN_HORIZONTAL_FRACTION = 0.02
BIN_FRACTION = 0.01             # height histogram bin, as a fraction of the vertical extent
CLUSTER_FRACTION = 0.15         # floor/ceiling cluster must hold this share of the largest cluster's area
MIN_DESK_AREA_M2 = 0.15


def face_geometry(vertices, faces):
    """(unit normals, areas, centroids) of each triangle; normals follow the winding."""
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    normals = np.divide(cross, norm[:, None], out=np.zeros_like(cross), where=norm[:, None] > 0)
    return normals, norm / 2, tri.mean(axis=1)


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero-length direction")
    return v / n


def refine_up(normals, areas, up):
    """Area-weighted mean normal of near-horizontal faces (ceiling-like ones flipped), over narrowing cones.
    Returns (up, mask of horizontal faces in the last cone)."""
    for deg in REFINE_DEG:
        cos = normals @ up
        horizontal = np.abs(cos) >= np.cos(np.radians(deg))
        if not horizontal.any():
            break
        up = unit(((normals * np.sign(cos)[:, None])[horizontal] * areas[horizontal, None]).sum(axis=0))
    cos = normals @ up
    horizontal = np.abs(cos) >= np.cos(np.radians(REFINE_DEG[-1]))
    if areas[horizontal].sum() < MIN_HORIZONTAL_FRACTION * areas.sum():
        raise ValueError("could not find a floor (less than 2 % of the surface is horizontal)")
    return up, horizontal


def rotation_to_y(up):
    """Minimal rotation (Rodrigues) taking unit vector `up` to +Y."""
    y = np.array([0.0, 1.0, 0.0])
    axis = np.cross(up, y)
    s, c = np.linalg.norm(axis), float(up @ y)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])  # 180 degrees about X
    k = axis / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def height_clusters(heights, areas, y_min, bin_size):
    """Group faces into runs of consecutive non-empty histogram bins. Returns [(area, mean height, top edge)]
    from low to high."""
    if len(heights) == 0:
        return []
    bins = np.floor((heights - y_min) / bin_size).astype(int)
    order = np.unique(bins)
    runs, start = [], order[0]
    for prev, b in zip(order, np.append(order[1:], order[-1] + 2)):
        if b != prev + 1:
            runs.append((start, prev))
            start = b
    clusters = []
    for lo, hi in runs:
        sel = (bins >= lo) & (bins <= hi)
        a = areas[sel].sum()
        clusters.append((a, float((heights[sel] * areas[sel]).sum() / a), y_min + (hi + 1) * bin_size))
    return clusters


def pick_cluster(clusters, lowest):
    if not clusters:
        return None
    biggest = max(a for a, _, _ in clusters)
    keep = [c for c in clusters if c[0] >= CLUSTER_FRACTION * biggest]
    return keep[0] if lowest else keep[-1]


def patches(faces, candidates):
    """Connected patches (faces sharing vertices) among faces[candidates]. Returns a list of face-index arrays."""
    index = np.flatnonzero(candidates)
    if len(index) == 0:
        return []
    f = faces[index]
    n = int(faces.max()) + 1
    rows = np.concatenate([f[:, 0], f[:, 1]])
    cols = np.concatenate([f[:, 1], f[:, 2]])
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    labels = connected_components(graph, directed=False)[1][f[:, 0]]
    return [index[labels == l] for l in np.unique(labels)]


def largest_patch(faces, candidates, areas):
    found = patches(faces, candidates)
    if not found:
        return None
    return max(found, key=lambda p: areas[p].sum())


def min_area_rectangle(points):
    """Minimum-area rectangle of 2-D points: (centre, (long, short), angle of the long side in radians)."""
    try:
        hull = points[ConvexHull(points).vertices]
    except Exception:  # degenerate (collinear) patch
        hull = points
    best = None
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        edge = b - a
        if not edge.any():
            continue
        theta = np.arctan2(edge[1], edge[0])
        c, s = np.cos(theta), np.sin(theta)
        local = hull @ np.array([[c, -s], [s, c]])  # coordinates along (edge, its normal)
        lo, hi = local.min(axis=0), local.max(axis=0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            centre = np.array([[c, -s], [s, c]]) @ ((lo + hi) / 2)
            best = (area, centre, hi - lo, theta)
    _, centre, (w, h), theta = best
    if h > w:
        w, h, theta = h, w, theta + np.pi / 2
    return centre, (float(w), float(h)), theta


def find_desk(vertices, faces, up_facing, areas, centroids, desk_range_m):
    lo, hi = desk_range_m
    heights = centroids[:, 1]
    desk = largest_patch(faces, up_facing & (heights >= lo) & (heights <= hi), areas)
    if desk is None or areas[desk].sum() < MIN_DESK_AREA_M2:
        return None
    height = float((heights[desk] * areas[desk]).sum() / areas[desk].sum())
    xz = vertices[np.unique(faces[desk])][:, [0, 2]]
    centre, (long_side, short_side), theta = min_area_rectangle(xz)
    # yaw about +Y of the long side from +X: rotating +X by yaw about +Y gives (cos, 0, -sin)
    yaw = np.degrees(np.arctan2(-np.sin(theta), np.cos(theta))) % 180.0
    return {"height_m": round(height, 4), "center_m": [round(float(centre[0]), 4), round(height, 4),
                                                      round(float(centre[1]), 4)],
            "size_m": [round(long_side, 4), round(short_side, 4)], "yaw_deg": round(float(yaw), 2),
            "area_m2": round(float(areas[desk].sum()), 4)}


def similarity(rotation, scale, translation):
    m = np.eye(4)
    m[:3, :3] = scale * rotation
    m[:3, 3] = translation
    return m


def apply(transform, vertices):
    """Apply a 4x4 transform to N x 3 points."""
    t = np.asarray(transform, float)
    return np.asarray(vertices, float) @ t[:3, :3].T + t[:3, 3]


def room_frame(vertices, faces, cam_positions, cam_up, *, ceiling_m=None, desk_m=None, desk_range_m=(0.55, 1.0)):
    """See the module docstring and tickets/007-room-geometry.md for the report's fields."""
    if (ceiling_m is None) == (desk_m is None):
        raise ValueError("a video has no scale; measure the ceiling or desk height "
                         "(pass exactly one of ceiling_m or desk_m)")
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, int)
    cam_positions = np.asarray(cam_positions, float)
    normals, areas, centroids = face_geometry(vertices, faces)

    up, horizontal = refine_up(normals, areas, unit(np.mean(np.asarray(cam_up, float), axis=0)))
    rotation = rotation_to_y(up)
    rotated = vertices @ rotation.T
    heights = centroids @ rotation.T[:, 1]
    facing_up = horizontal & (normals @ up > 0)
    facing_down = horizontal & (normals @ up < 0)

    y_min, y_max = rotated[:, 1].min(), rotated[:, 1].max()
    bin_size = BIN_FRACTION * (y_max - y_min)
    floor = pick_cluster(height_clusters(heights[facing_up], areas[facing_up], y_min, bin_size), lowest=True)
    if floor is None:
        raise ValueError("could not find a floor (no upward-facing horizontal surface)")
    ceiling = pick_cluster(height_clusters(heights[facing_down], areas[facing_down], y_min, bin_size), lowest=False)
    if ceiling is not None and ceiling[1] <= floor[1]:
        ceiling = None
    floor_h = floor[1]

    if ceiling_m is not None:
        if ceiling is None:
            raise ValueError("no ceiling found in the scan; measure the desk height and pass desk_m instead")
        scale = ceiling_m / (ceiling[1] - floor_h)
        scaled_from = "ceiling"
    else:
        # before the scale is known: the largest up-facing horizontal patch above the floor cluster
        desk = largest_patch(faces, facing_up & (heights > floor[2]), areas)
        if desk is None:
            raise ValueError("no desk-like surface above the floor to scale from; pass ceiling_m instead")
        desk_h = (heights[desk] * areas[desk]).sum() / areas[desk].sum()
        scale = desk_m / (desk_h - floor_h)
        scaled_from = "desk"

    to_room = similarity(rotation, scale, [0.0, -floor_h * scale, 0.0])
    room = apply(to_room, vertices)
    centre = (room.min(axis=0) + room.max(axis=0)) / 2
    to_room[0, 3] -= centre[0]
    to_room[2, 3] -= centre[2]
    room = apply(to_room, vertices)

    _, room_areas, room_centroids = face_geometry(room, faces)
    desk = find_desk(room, faces, facing_up, room_areas, room_centroids, desk_range_m)
    ceiling_height = None if ceiling is None else round(float((ceiling[1] - floor_h) * scale), 4)
    check = ({"desk_height_m": None if desk is None else desk["height_m"]} if scaled_from == "ceiling"
             else {"ceiling_height_m": ceiling_height})
    return {
        "transform": to_room.tolist(),
        "scale": float(scale),
        "up_in": np.round(up, 4).tolist(),
        "floor_m": 0.0,
        "ceiling_m": ceiling_height,
        "ceiling_found": ceiling is not None,
        "desk": desk,
        "scaled_from": scaled_from,
        "check": check,
        "bbox_m": [np.round(room.min(axis=0), 4).tolist(), np.round(room.max(axis=0), 4).tolist()],
    }
