"""Draw a posed NeuroMechFly cartoon from the flygym v2 biomechanical model.

`add_neuromechfly` renders a fly in an arbitrary posture: given a set of
joint angles and a view, it computes each body segment's 3D placement via forward
kinematics, projects it orthographically to 2D, and fills the silhouette of each
segment's projected mesh as a matplotlib patch.

The bundled meshes and model metadata (under `data/neuromechfly/`) are vendored
from [flygym](https://github.com/NeLy-EPFL/flygym) (Apache-2.0); see the
accompanying `NOTICE` file. Forward kinematics and STL parsing are implemented
here in numpy; segment silhouettes are dissolved with `shapely`. No
`flygym`/`mujoco` dependency is required at runtime.

Conventions (fly-local frame): `+x` anterior (forward), `+y` left, `+z`
top (up). Joint DOF names follow flygym's `"{parent}-{child}-{axis}"` pattern
with `axis` one of `pitch`/`roll`/`yaw` (local axes `y`/`z`/`x`). As in
flygym, the roll and yaw axes are flipped on the right side, so mirror-image
postures have *equal* angles on both sides.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Iterable, Mapping
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "add_neuromechfly",
    "neuromechfly_segments",
    "neutral_pose",
    "NEUROMECHFLY_SEGMENTS",
]

# flygym scales mesh vertices by 1000 (m -> mm); rigging offsets are in the scaled
# units, so the meshes must be scaled to match. The absolute scale is irrelevant
# (the output is renormalized to `length`); only this ratio matters.
_MESH_SCALE = 1000.0

# DOF rotation axes in the body-local (post-quat) frame of left and center segments,
# as indices into (x, y, z). Right-side roll and yaw turn about the negated axis.
_AXIS_INDEX = {"pitch": 1, "roll": 2, "yaw": 0}
# Orders in which the DOFs at a joint can be composed, named as flygym's
# AxisOrder.to_str(). Roll-first orders are left out on purpose: the neutral
# coxa-trochanter rotation has no yaw in these two, but would need some in those, and
# flygym's legs have no such DOF.
_AXIS_ORDERS = {
    "pitch_roll_yaw": ("pitch", "roll", "yaw"),  # flygym's default
    "yaw_pitch_roll": ("yaw", "pitch", "roll"),  # flygym's recorded behavior
}
_NEUTRAL_AXIS_ORDER = _AXIS_ORDERS["pitch_roll_yaw"]  # of the bundled neutral pose


# --------------------------------------------------------------------------- #
# Anatomy (kept in sync with flygym.anatomy; see scripts/vendor_*.py)
# --------------------------------------------------------------------------- #
_SIDES = ["l", "r"]
_LEGS = [f"{s}{p}" for s in _SIDES for p in "fmh"]
_LEG_LINKS = ["coxa", "trochanterfemur", "tibia", *(f"tarsus{i}" for i in "12345")]
_ANTENNA_LINKS = ["pedicel", "funiculus", "arista"]
_PROBOSCIS_LINKS = ["rostrum", "haustellum"]
_ABDOMEN_LINKS = ["abdomen12", *(f"abdomen{i}" for i in "3456")]
_ROOT = "c_thorax"


def _chain(*names: str) -> list[tuple[str, str]]:
    return [(names[i], names[i + 1]) for i in range(len(names) - 1)]


def _connected_pairs() -> list[tuple[str, str]]:
    """Parent-child segment pairs, ordered so every parent precedes its children."""
    pairs: list[tuple[str, str]] = [("c_thorax", "c_head")]
    pairs += _chain("c_head", *(f"c_{lk}" for lk in _PROBOSCIS_LINKS))
    pairs += _chain("c_thorax", *(f"c_{lk}" for lk in _ABDOMEN_LINKS))
    pairs += [("c_head", f"{s}_eye") for s in _SIDES]
    for s in _SIDES:
        pairs += _chain("c_head", *(f"{s}_{lk}" for lk in _ANTENNA_LINKS))
    pairs += [("c_thorax", f"{s}_wing") for s in _SIDES]
    pairs += [("c_thorax", f"{s}_haltere") for s in _SIDES]
    for leg in _LEGS:
        pairs += _chain("c_thorax", *(f"{leg}_{lk}" for lk in _LEG_LINKS))
    return pairs


_JOINTS = _connected_pairs()
# Root first, then every child in topological order.
NEUROMECHFLY_SEGMENTS: tuple[str, ...] = (_ROOT, *(child for _, child in _JOINTS))
_DOF_NAMES = tuple(f"{p}-{c}-{axis}" for p, c in _JOINTS for axis in _AXIS_INDEX)

# Default segments that align by body (excluded when normalizing placement) and
# default segments hidden for a cleaner cartoon.
_BODY_BBOX_EXCLUDE = (
    r"_(coxa|trochanterfemur|tibia|tarsus\d)$",
    r"_wing$",
    r"_haltere$",
)


def neuromechfly_segments() -> tuple[str, ...]:
    """Return the names of all NeuroMechFly body segments, in kinematic-tree order."""
    return NEUROMECHFLY_SEGMENTS


# --------------------------------------------------------------------------- #
# Bundled data
# --------------------------------------------------------------------------- #
def _data_dir() -> Path:
    return Path(__file__).parent / "data" / "neuromechfly"


@cache
def _rigging() -> dict[str, dict[str, list[float]]]:
    return json.loads((_data_dir() / "rigging.json").read_text())


@cache
def _colors() -> dict[str, list[float]]:
    return json.loads((_data_dir() / "colors.json").read_text())


@cache
def _neutral_pose_deg() -> dict[str, float]:
    """Neutral standing pose in degrees (left/center DOFs only, as in flygym)."""
    return json.loads((_data_dir() / "neutral_pose.json").read_text())


def neutral_pose(
    degrees: bool = True, axis_order: str = "pitch_roll_yaw"
) -> dict[str, float]:
    """Return the default standing pose as `{dof_name: angle}` for all DOFs.

    Useful for discovering valid DOF names or as a base to modify. The angles come
    from flygym's neutral pose. The right side has the same values as the left (see
    the sign convention in `add_neuromechfly`), and DOFs that flygym leaves
    out are `0`.

    Parameters
    ----------
    degrees : bool, optional
        Return angles in degrees (default) or radians.
    axis_order : str, optional
        Order in which the DOFs of each joint are composed, as in
        `add_neuromechfly`. The posture is the same for every order, but the
        angles that describe it differ.
    """
    angles = _neutral_pose_rad(_parse_axis_order(axis_order))
    return {k: float(np.rad2deg(v)) if degrees else v for k, v in angles.items()}


# --------------------------------------------------------------------------- #
# Joint-angle resolution
# --------------------------------------------------------------------------- #
def _mirror_segment(name: str) -> str:
    """Swap a segment to the other side (`lf_coxa` <-> `rf_coxa`; `c_*` stays)."""
    pos, _, link = name.partition("_")
    if pos[0] in "lr":
        pos = ("r" if pos[0] == "l" else "l") + pos[1:]
    return f"{pos}_{link}"


def _parse_axis_order(axis_order: str) -> tuple[str, ...]:
    """Return the axis names of a supported `axis_order`, first applied first."""
    try:
        return _AXIS_ORDERS[axis_order]
    except KeyError:
        raise ValueError(
            f"Unknown axis_order {axis_order!r}; choose from {sorted(_AXIS_ORDERS)}."
        ) from None


@cache
def _neutral_pose_rad(axis_order: tuple[str, ...]) -> dict[str, float]:
    """Neutral pose in radians for *all* DOFs, expressed in `axis_order`."""
    given = _neutral_pose_deg()
    angles: dict[str, float] = {}
    for parent, child in _JOINTS:
        # flygym lists left/center DOFs only; the right side has the same angles.
        source = f"{parent}-{child}"
        if child[0] == "r":
            source = f"{_mirror_segment(parent)}-{_mirror_segment(child)}"
        joint = {
            f"{parent}-{child}-{axis}": float(
                np.deg2rad(given.get(f"{source}-{axis}", 0.0))
            )
            for axis in _AXIS_INDEX
        }
        if axis_order != _NEUTRAL_AXIS_ORDER and sum(map(bool, joint.values())) > 1:
            rot = _joint_rotation(parent, child, joint, _NEUTRAL_AXIS_ORDER)
            joint.update(_joint_angles_from_rotation(parent, child, rot, axis_order))
        angles.update(joint)
    return angles


def _resolve_angles(
    joint_angles: Mapping[str, float] | None,
    degrees: bool,
    axis_order: tuple[str, ...] = _NEUTRAL_AXIS_ORDER,
) -> dict[str, float]:
    """Merge user joint angles (radians out) over the neutral pose."""
    resolved = dict(_neutral_pose_rad(axis_order))
    for dof, value in (joint_angles or {}).items():
        if dof not in resolved:
            close = difflib.get_close_matches(str(dof), _DOF_NAMES, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise ValueError(
                f"Unknown DOF {dof!r}.{hint} DOFs are named "
                "'{parent}-{child}-{axis}'; neutral_pose() lists them all."
            )
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(
                f"The angle of {dof!r} is {value}. Leave the DOF out to use its "
                "neutral angle, or hide the segments with `exclude`."
            )
        resolved[dof] = float(np.deg2rad(value)) if degrees else value
    return resolved


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _quat_to_matrix(quat: Iterable[float]) -> np.ndarray:
    """Convert a MuJoCo `(w, x, y, z)` quaternion to a 3x3 rotation matrix."""
    w, x, y, z = np.asarray(quat, dtype=float)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n == 0:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _axis_rotation(axis: str, angle: float) -> np.ndarray:
    """Rotation matrix for a rotation of `angle` (rad) about a DOF `axis`."""
    i = _AXIS_INDEX[axis]
    j, k = (i + 1) % 3, (i + 2) % 3
    c, s = np.cos(angle), np.sin(angle)
    rot = np.eye(3)
    rot[j, j] = rot[k, k] = c
    rot[k, j], rot[j, k] = s, -s
    return rot


def _dof_sign(child: str, axis: str) -> float:
    """Sign of a DOF's axis: roll and yaw are flipped on the right side."""
    return -1.0 if child[0] == "r" and axis != "pitch" else 1.0


def _homogeneous(rot: np.ndarray, pos: Iterable[float]) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = pos
    return t


def _joint_rotation(
    parent: str, child: str, angles: Mapping[str, float], axis_order: tuple[str, ...]
) -> np.ndarray:
    """Composed 3x3 rotation of the DOFs at the (parent, child) joint."""
    rot = np.eye(3)
    for axis in axis_order:
        angle = angles[f"{parent}-{child}-{axis}"]
        if angle:
            rot = rot @ _axis_rotation(axis, _dof_sign(child, axis) * angle)
    return rot


def _joint_angles_from_rotation(
    parent: str, child: str, rot: np.ndarray, axis_order: tuple[str, ...]
) -> dict[str, float]:
    """Inverse of `_joint_rotation` (radians).

    Two sets of angles give the same rotation; return the one with the smaller
    angles, as in flygym's neutral pose. The choice matters when a user overrides
    only some DOFs of the joint: the others must not carry half-turns.
    """
    i, j, k = (_AXIS_INDEX[axis] for axis in axis_order)
    parity = 1.0 if (j - i) % 3 == 1 else -1.0  # is (i, j, k) an even permutation?
    first = np.arctan2(-parity * rot[j, k], rot[k, k])
    middle = np.arcsin(np.clip(parity * rot[i, k], -1.0, 1.0))
    last = np.arctan2(-parity * rot[i, j], rot[i, i])
    other = np.array([first + np.pi, np.pi - middle, last + np.pi])
    other = (other + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi)
    values = min((first, middle, last), tuple(other), key=lambda v: np.abs(v).sum())
    return {
        f"{parent}-{child}-{axis}": float(_dof_sign(child, axis) * value)
        for axis, value in zip(axis_order, values, strict=True)
    }


def _segment_transforms(
    angles: Mapping[str, float], axis_order: tuple[str, ...] = _NEUTRAL_AXIS_ORDER
) -> dict[str, np.ndarray]:
    """Forward kinematics: world (body-frame) 4x4 transform for every segment."""
    rigging = _rigging()
    transforms: dict[str, np.ndarray] = {}
    root = rigging[_ROOT]
    transforms[_ROOT] = _homogeneous(_quat_to_matrix(root["quat"]), root["pos"])
    for parent, child in _JOINTS:
        cfg = rigging[child]
        rest = _homogeneous(_quat_to_matrix(cfg["quat"]), cfg["pos"])
        rot = _joint_rotation(parent, child, angles, axis_order)
        transforms[child] = transforms[parent] @ rest @ _homogeneous(rot, (0, 0, 0))
    return transforms


# --------------------------------------------------------------------------- #
# Mesh loading (STL)
# --------------------------------------------------------------------------- #
@cache
def _load_left_triangles(mesh_name: str) -> np.ndarray:
    """Load a vendored STL's triangles `(M, 3, 3)` (scaled), cached per file.

    Triangle connectivity is kept (vertices are *not* deduplicated) so the
    segment's full projected silhouette can be filled, not just its hull.
    """
    path = _data_dir() / "meshes" / f"{mesh_name}.stl"
    return (_read_stl_vertices(path) * _MESH_SCALE).reshape(-1, 3, 3)


def _segment_triangles(segment: str) -> np.ndarray:
    """Triangles for `segment` in its local frame (right side mirrors the left)."""
    if segment[0] == "r":
        tris = _load_left_triangles(_mirror_segment(segment)).copy()
        tris[..., 1] *= -1.0  # mirror across the sagittal plane (flygym: scale y = -1)
        return tris
    return _load_left_triangles(segment)


def _read_stl_vertices(path: Path) -> np.ndarray:
    """Return an `(N, 3)` array of triangle vertices from a binary or ASCII STL."""
    data = path.read_bytes()
    if len(data) >= 84:
        n_tri = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
        if len(data) == 84 + n_tri * 50:  # well-formed binary STL
            dtype = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            tris = np.frombuffer(data, dtype=dtype, count=n_tri, offset=84)
            return tris["v"].reshape(-1, 3).astype(float)
    return _read_ascii_stl_vertices(data)


def _read_ascii_stl_vertices(data: bytes) -> np.ndarray:
    coords = [
        [float(c) for c in line.split()[1:4]]
        for line in data.decode("ascii", "replace").splitlines()
        if line.strip().startswith("vertex")
    ]
    if not coords:
        raise ValueError("Could not parse STL (no vertices found).")
    return np.asarray(coords, dtype=float)


# --------------------------------------------------------------------------- #
# Projection and 2D silhouette
# --------------------------------------------------------------------------- #
# Camera bases per view, as rows [screen-right, screen-up, toward-viewer] in the
# fly-local frame. Each must be a proper rotation (det +1): with a reflection, the
# outlines still look right but the depth order is reversed.
_VIEW_MATRICES = {
    "left": np.array([[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]]),
    "right": np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),
    "top": np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    "bottom": np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]]),
    "front": np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]),
    "back": np.array([[0.0, -1, 0], [0, 0, 1], [-1, 0, 0]]),
}


def _camera_matrix(view: str, rotation: float) -> np.ndarray:
    """3x3 camera matrix for a named view plus an in-plane rotation (degrees)."""
    try:
        view_matrix = _VIEW_MATRICES[view]
    except KeyError:
        raise ValueError(
            f"Unknown view {view!r}; choose from {sorted(_VIEW_MATRICES)}."
        ) from None
    theta = np.deg2rad(rotation)
    c, s = np.cos(theta), np.sin(theta)
    inplane = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])  # about the depth axis
    return inplane @ view_matrix


def _catmull_rom_path(points: np.ndarray):
    """A closed, smooth matplotlib path through `points` (`(N, 2)`, unclosed).

    Builds a cyclic Catmull-Rom spline and emits it as the equivalent chain of
    cubic Beziers (matplotlib `CURVE4` codes), so the outline is a genuinely
    smooth curve passing through every input vertex -- not a polygon. This uses
    only matplotlib's native path primitives, the same cubic-Bezier representation
    svg2mpl produces from SVG `C` commands, so SVG and mesh artwork round their
    corners identically.
    """
    from matplotlib.path import Path as MplPath

    p = np.asarray(points, dtype=float)
    prev, nxt, nxt2 = (np.roll(p, k, axis=0) for k in (1, -1, -2))
    # Uniform Catmull-Rom -> Bezier control points (tangent = (next - prev) / 6).
    c1 = p + (nxt - prev) / 6.0
    c2 = nxt - (nxt2 - p) / 6.0
    # Each segment p[i] -> p[i+1] contributes its two controls and its endpoint.
    segments = np.stack([c1, c2, nxt], axis=1).reshape(-1, 2)
    verts = np.vstack([p[:1], segments])
    codes = np.full(len(verts), MplPath.CURVE4, dtype=np.uint8)
    codes[0] = MplPath.MOVETO
    return MplPath(verts, codes)


# Largest outline tolerance, as a fraction of the segment's own projected width.
_MAX_SMOOTHING_PER_WIDTH = 0.2


def _silhouette_path(triangles_2d: np.ndarray, simplify: float = 0.0):
    """Build the outline path of projected `(M, 3, 2)` triangles.

    The triangles are dissolved into their union with shapely, giving the mesh's
    true flat 2D silhouette (its real, possibly concave outline -- not a convex
    hull). Assuming one mesh maps to one body part, only the largest connected
    blob is kept and its interior holes are filled, so the patch is a single solid
    contour with no stray slivers or gaps showing through.

    `simplify` is a Douglas-Peucker tolerance (in data units): a positive value
    first collapses the triangle-edge "staircase" along the boundary, then rounds
    the result into a smooth closed Bezier curve via `_catmull_rom_path`. It
    is capped at a fraction of the silhouette's own width, so that thin segments
    such as the tarsi keep their shape. `0` keeps the raw polygonal outline.
    Returns `None` if the silhouette is empty.
    """
    import shapely

    tris = np.asarray(triangles_2d, dtype=float)
    # Keep only one facing half: for a closed mesh either the front- or the
    # back-facing triangles already tile the whole silhouette, so unioning the
    # positive-area (single-facing) subset gives the same outline at ~half the
    # cost. Degenerate (edge-on, ~zero-area) triangles are dropped too.
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    area = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v2[:, 0] - v0[:, 0]) * (
        v1[:, 1] - v0[:, 1]
    )
    tris = tris[area > 1e-12]
    if len(tris) == 0:
        return None

    rings = np.concatenate([tris, tris[:, :1]], axis=1)  # (M, 4, 2), closed
    merged = shapely.union_all(shapely.polygons(rings))
    polygons = [g for g in shapely.get_parts(merged) if g.geom_type == "Polygon"]
    if not polygons:
        return None

    # One mesh -> one patch: keep the largest projected blob and drop its holes,
    # so internal triangle gaps don't show through as stray polygons.
    outline = shapely.Polygon(max(polygons, key=lambda g: g.area).exterior)
    if simplify > 0:
        width = 2 * outline.area / outline.length  # ~ the short side if elongated
        outline = outline.simplify(min(simplify, _MAX_SMOOTHING_PER_WIDTH * width))
    points = np.asarray(outline.exterior.coords)[
        :-1
    ]  # drop the duplicated closing vertex
    if len(points) < 3:
        return None
    if simplify > 0:
        return _catmull_rom_path(points)

    from matplotlib.path import Path as MplPath

    codes = np.full(len(points) + 1, MplPath.LINETO, dtype=np.uint8)
    codes[0], codes[-1] = MplPath.MOVETO, MplPath.CLOSEPOLY
    return MplPath(np.vstack([points, points[:1]]), codes)


# --------------------------------------------------------------------------- #
# Styling helpers
# --------------------------------------------------------------------------- #
def _matches_any(name: str, patterns: Iterable[str]) -> bool:
    return any(re.search(p, name) for p in patterns)


def _as_patterns(value: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def _segment_color(
    segment: str, base: Any, overrides: Mapping[str, Any] | None, grayscale: bool
) -> Any:
    color: Any = _colors().get(segment, [0.7, 0.7, 0.7]) if base is None else base
    if overrides:
        for pattern, override in overrides.items():
            if re.search(pattern, segment):
                color = override
    if grayscale:
        from matplotlib.colors import to_rgba

        r, g, b, a = to_rgba(color)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        return (lum, lum, lum, a)
    return color


@lru_cache(maxsize=16)
def _base_silhouettes(
    angles_items: tuple, axis_order: tuple[str, ...], view: str, smoothing: float
):
    """Per-segment silhouette outlines in the base (un-rotated, un-scaled) view.

    This is the expensive step (forward kinematics + per-segment shapely union),
    so it is cached. The in-plane rotation, scaling and translation requested by
    `add_neuromechfly` are pure 2D affines applied afterwards to the returned
    paths, and so are deliberately excluded from the cache key. Returns
    `(paths, depths, lo, span)` where `paths` maps each segment to a
    `Path` (or `None` if empty), `depths` to its mean
    camera depth, and `lo`/`span` describe the body bounding box.
    """
    transforms = _segment_transforms(dict(angles_items), axis_order)
    camera = _camera_matrix(view, 0)  # base orientation; rotation applied later

    projected: dict[str, np.ndarray] = {}
    depths: dict[str, float] = {}
    for segment in NEUROMECHFLY_SEGMENTS:
        tris = _segment_triangles(segment).reshape(-1, 3)
        cam = (np.c_[tris, np.ones(len(tris))] @ transforms[segment].T)[
            :, :3
        ] @ camera.T
        projected[segment] = cam[:, :2].reshape(-1, 3, 2)
        depths[segment] = float(cam[:, 2].mean())

    body_pts = np.vstack(
        [
            projected[s].reshape(-1, 2)
            for s in NEUROMECHFLY_SEGMENTS
            if not _matches_any(s, _BODY_BBOX_EXCLUDE)
        ]
    )
    lo = body_pts.min(axis=0)
    span = body_pts.max(axis=0) - lo
    tol = smoothing * span.max()
    paths = {s: _silhouette_path(projected[s], tol) for s in NEUROMECHFLY_SEGMENTS}
    return paths, depths, lo, span


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def add_neuromechfly(
    joint_angles: Mapping[str, float] | None = None,
    *,
    view: str = "right",
    xy: tuple[float, float] = (0, 0),
    rotation: float = 0,
    length: float | None = 3,
    origin: tuple[float, float] = (0.5, 0.5),
    degrees: bool = True,
    axis_order: str = "pitch_roll_yaw",
    exclude: str | Iterable[str] = (),
    facecolor: Any = None,
    colors: Mapping[str, Any] | None = None,
    smoothing: float = 0.01,
    grayscale: bool = False,
    edgecolor: Any = "black",
    linewidth: float = 0.5,
    zorder: float = 2.5,
    label: str | None = None,
    ax=None,
    **patch_kwargs: Any,
) -> dict[str, Any]:
    """Add a posed NeuroMechFly cartoon to a matplotlib axes.

    Each body segment is placed by forward kinematics from `joint_angles`,
    projected orthographically for the chosen `view`, and drawn as a filled
    `PathPatch` outlining the silhouette of its projected
    mesh. Segments are drawn back to front, so that nearer parts overlay farther
    ones.

    Angles follow flygym's convention: pitch, roll and yaw turn about the segment's
    local `y`, `z` and `x` axes, and roll and yaw are flipped on the right
    side, so a left-right symmetric posture has equal angles on both sides. To draw
    a recorded or simulated flygym pose, pass its joint angles with
    `degrees=False` *and* the `axis_order` of its skeleton. Joint angles from
    recorded behavior usually use `"yaw_pitch_roll"`. The model is
    the one of flygym 2.1: leave out wing, haltere and antenna (pedicel and
    arista) angles that come from flygym 2.0, where these parts had a different
    rest orientation or neutral angle.

    Parameters
    ----------
    joint_angles : Mapping[str, float], optional
        Mapping of DOF name (`"{parent}-{child}-{axis}"`, e.g.
        `"c_thorax-lf_coxa-pitch"`) to angle. Unspecified DOFs fall back to the
        neutral standing pose, so `None` (the default) draws a neutral fly. See
        `neutral_pose` for the full list of DOF names. Unknown names and
        non-finite angles raise a `ValueError`.
    view : str, optional
        Anatomical view: `"left"`, `"right"` (default), `"front"`, `"back"`,
        `"top"`, or `"bottom"`.
    xy : tuple, optional
        Position of the fly in data coordinates. The default is `(0, 0)`.
    rotation : float, optional
        In-plane rotation in degrees, applied after projection. The default is
        `0`.
    length : float or None, optional
        Approximate on-screen body size in data units (largest dimension of the
        projected body bounding box). The default is `3`. If `None`, no
        rescaling is applied (raw model units, ~millimetres).
    origin : tuple, optional
        Anchor point within the projected body bounding box, in normalized
        coordinates. The default is `(0.5, 0.5)` (the body center).
    degrees : bool, optional
        Whether `joint_angles` are in degrees (default) or radians (as in flygym
        simulation output).
    axis_order : str, optional
        Order in which the DOFs of each joint are composed: `"pitch_roll_yaw"`
        (the default, as in flygym) or `"yaw_pitch_roll"`. The same angles mean a
        different posture in a different order, so it must match the skeleton or
        inverse kinematics that `joint_angles` come from (in flygym,
        `AxisOrder.to_str()`).
    exclude : str or Iterable[str], optional
        Regular expressions matched against segment names; matching segments are
        hidden (e.g. `"wing"`, `"r._"` to drop the right legs).
    facecolor : color, optional
        One fill color for every segment, instead of the model's own colors.
    colors : Mapping[str, Any], optional
        Per-segment color overrides, applied on top of `facecolor`. Keys are
        regular expressions matched against segment names; the last matching entry
        wins. Values are any matplotlib color.
    smoothing : float, optional
        Outline smoothing as a fraction of the body size. Each silhouette's
        triangle-edge "staircase" is collapsed at this tolerance and the boundary
        is then redrawn as a smooth closed Bezier curve, so segments read as
        rounded shapes rather than faceted polygons. The tolerance is limited to
        a fifth of each segment's own width, so that thin segments keep their
        shape; values above about `0.04` therefore change nothing. The default is
        `0.01`; set `0` to disable and keep the raw mesh outline.
    grayscale : bool, optional
        Convert all colors to grayscale if `True`. The default is `False`.
    edgecolor, linewidth : optional
        Outline color and width for every segment, drawn by default
        (`"black"`/`0.5`). Pass `edgecolor="none"` (or `linewidth=0`) to
        disable the outlines.
    zorder : float, optional
        Drawing order of the whole fly, which is a single layer: flies with the same
        `zorder` are stacked in the order they were added. The default, `2.5`,
        is above lines (`2`) and below text (`3`).
    label : str, optional
        Legend label. The fly gets a single legend entry, in the color of the
        thorax (or of the largest segment if the thorax is excluded).
    ax : Axes, optional
        The axes to draw on. Defaults to the current axes.
    **patch_kwargs
        Additional keyword arguments forwarded to every
        `PathPatch` (e.g. `alpha`, or `transform` to
        place the fly in other than data coordinates).

    Returns
    -------
    dict
        Mapping of segment name to the added
        `PathPatch`, in drawing order (farthest first).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D

    if ax is None:
        ax = plt.gca()

    exclude = _as_patterns(exclude)
    axes = _parse_axis_order(axis_order)
    angles = _resolve_angles(joint_angles, degrees, axes)
    # Heavy step (FK + per-segment silhouette union), cached and computed in the
    # base orientation; placement below is a cheap 2D affine applied to the result.
    base_paths, depths, lo, span = _base_silhouettes(
        tuple(sorted(angles.items())), axes, view, float(smoothing)
    )

    segments = [
        s
        for s in NEUROMECHFLY_SEGMENTS
        if base_paths[s] is not None and not _matches_any(s, exclude)
    ]
    if not segments:
        return {}

    # Place/scale/rotate the fly: align by the body bounding box.
    scale = 1.0 if length is None else length / max(span.max(), 1e-9)
    anchor = lo + np.asarray(origin) * span
    affine = (
        Affine2D()
        .translate(-anchor[0], -anchor[1])
        .rotate_deg(rotation)
        .scale(scale)
        .translate(*xy)
    )

    def outline_area(segment):
        size = np.ptp(base_paths[segment].vertices, axis=0)
        return size[0] * size[1]

    labeled = "c_thorax" if "c_thorax" in segments else max(segments, key=outline_area)

    # Build a patch per segment, back to front by mean depth. All share one zorder:
    # matplotlib keeps the order of insertion within a zorder, so the fly is one layer
    # and does not interleave with other flies or lines.
    patches: dict[str, Any] = {}
    for segment in sorted(segments, key=lambda s: depths[s]):
        patch = PathPatch(
            base_paths[segment].transformed(affine),
            facecolor=_segment_color(segment, facecolor, colors, grayscale),
            edgecolor=edgecolor,
            linewidth=linewidth,
            zorder=zorder,
            label=label if segment == labeled else None,
            **patch_kwargs,
        )
        # add_artist (not add_patch) skips matplotlib's per-segment Bezier limit
        # scan; we update the data limits once from the overall bounding box below.
        ax.add_artist(patch)
        patches[segment] = patch

    # A fly placed in other coordinates (e.g. transform=ax.transAxes) must not affect
    # the data limits; a blended transform affects those of one axis. The misspelling
    # is matplotlib's.
    transform = patch.get_transform()
    in_x, in_y = transform.contains_branch_seperately(ax.transData)
    if in_x or in_y:
        drawn = np.vstack([p.get_path().vertices for p in patches.values()])
        drawn = (transform - ax.transData).transform(drawn)
        ax.update_datalim(
            [drawn.min(axis=0), drawn.max(axis=0)], updatex=in_x, updatey=in_y
        )
        ax.autoscale_view()
    return patches
