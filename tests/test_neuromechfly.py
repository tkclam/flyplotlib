"""Tests for `flyplotlib.neuromechfly`."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D

from flyplotlib import (
    NEUROMECHFLY_SEGMENTS,
    add_neuromechfly,
    neuromechfly_segments,
    neutral_pose,
)
from flyplotlib.neuromechfly import (
    _VIEW_MATRICES,
    _data_dir,
    _load_left_triangles,
    _parse_axis_order,
    _resolve_angles,
    _segment_transforms,
    _segment_triangles,
    _silhouette_path,
)


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def test_assets_present():
    data = _data_dir()
    assert (data / "rigging.json").exists()
    assert (data / "neutral_pose.json").exists()
    assert (data / "colors.json").exists()
    assert (data / "meshes" / "c_thorax.stl").exists()


def test_segments_count_and_membership():
    segs = neuromechfly_segments()
    assert segs is NEUROMECHFLY_SEGMENTS
    assert len(segs) == 69  # 6 legs x 8 + head/thorax/proboscis/abdomen/eyes/...
    assert segs[0] == "c_thorax"
    assert {"c_head", "lf_tibia", "rf_tibia", "l_wing", "c_abdomen6"} <= set(segs)


def test_returns_patches_added_to_axes(ax):
    patches = add_neuromechfly(ax=ax)
    assert isinstance(patches, dict)
    assert len(patches) == len(NEUROMECHFLY_SEGMENTS)
    assert all(isinstance(p, PathPatch) for p in patches.values())
    assert all(p in ax.patches for p in patches.values())


def test_neutral_pose_default(ax):
    # joint_angles=None draws the neutral standing pose (all segments present).
    default = add_neuromechfly(ax=ax)
    explicit = add_neuromechfly(ax=ax, joint_angles=neutral_pose())
    for seg in default:
        np.testing.assert_allclose(
            default[seg].get_path().vertices, explicit[seg].get_path().vertices
        )


def test_neutral_pose_lists_every_dof_with_equal_sides():
    pose = neutral_pose()
    assert len(pose) == 3 * (len(NEUROMECHFLY_SEGMENTS) - 1)
    for axis in ("pitch", "roll", "yaw"):  # flygym's convention
        left = pose[f"c_thorax-lf_coxa-{axis}"]
        assert left != 0
        assert pose[f"c_thorax-rf_coxa-{axis}"] == left


@pytest.mark.parametrize("axis_order", ["pitch_roll_yaw", "yaw_pitch_roll"])
def test_kinematics_match_flygym(axis_order):
    # Computed by MuJoCo; see scripts/make_flygym_reference.py.
    path = Path(__file__).parent / "data" / "flygym_reference.json"
    reference = json.loads(path.read_text())[axis_order]
    axes = _parse_axis_order(axis_order)
    angles = _resolve_angles(reference["angles_rad"], degrees=False, axis_order=axes)
    transforms = _segment_transforms(angles, axes)
    to_root = np.linalg.inv(transforms["c_thorax"])
    assert set(reference["positions_mm"]) == set(NEUROMECHFLY_SEGMENTS)
    for segment, position in reference["positions_mm"].items():
        actual = to_root @ transforms[segment]
        np.testing.assert_allclose(actual[:3, 3], position, atol=2e-6, err_msg=segment)
        # The position does not depend on the segment's own joint, its x and y axes do.
        x_and_y = reference["x_and_y_axes"][segment]
        np.testing.assert_allclose(
            actual[:3, :2].T.ravel(), x_and_y, atol=2e-6, err_msg=segment
        )


def test_neutral_pose_in_yaw_pitch_roll():
    # The angles of flygym's own neutral/yaw_pitch_roll.yaml, which are rounded.
    pose = neutral_pose(axis_order="yaw_pitch_roll")
    expected = {
        "c_thorax-lf_coxa": (-17, 19, 33),
        "c_thorax-lm_coxa": (-10, 8, 87),
        "c_thorax-lh_coxa": (3, 24, 134),
        "lf_coxa-lf_trochanterfemur": (0, -139, -15),
    }
    for joint, angles in expected.items():
        actual = [pose[f"{joint}-{axis}"] for axis in ("yaw", "pitch", "roll")]
        np.testing.assert_allclose(actual, angles, atol=1)


def test_axis_order_changes_the_drawing_but_not_the_neutral_fly(ax):
    def outline(joint_angles, axis_order):
        patches = add_neuromechfly(joint_angles, axis_order=axis_order, ax=ax)
        return np.vstack([p.get_path().vertices for p in patches.values()])

    # The angles left out are the neutral ones, converted to the axis order.
    neutral = outline(None, "pitch_roll_yaw")
    np.testing.assert_allclose(outline(None, "yaw_pitch_roll"), neutral, atol=1e-6)
    partial = {"c_thorax-lf_coxa-pitch": 60, "lh_trochanterfemur-lh_tibia-pitch": 40}
    full = neutral_pose(axis_order="yaw_pitch_roll") | partial
    drawn = outline(partial, "yaw_pitch_roll")
    np.testing.assert_allclose(drawn, outline(full, "yaw_pitch_roll"))
    other = outline(full, "pitch_roll_yaw")
    assert other.shape != drawn.shape or not np.allclose(other, drawn, atol=1e-2)


def test_bad_joint_angles_raise(ax):
    with pytest.raises(ValueError, match="mean 'lf_trochanterfemur-lf_tibia-pitch'"):
        add_neuromechfly({"lf_femur-lf_tibia-pitch": 90}, ax=ax)
    with pytest.raises(ValueError, match="nan"):
        add_neuromechfly({"c_thorax-c_head-pitch": np.nan}, ax=ax)
    with pytest.raises(ValueError, match="axis_order"):
        add_neuromechfly(axis_order="roll_pitch_yaw", ax=ax)
    assert not ax.patches


def test_exclude_patterns(ax):
    full = add_neuromechfly(ax=ax)
    pruned = add_neuromechfly(ax=ax, exclude=["wing", "haltere", "r._"])
    assert len(pruned) < len(full)
    assert not any("wing" in s or "haltere" in s for s in pruned)
    assert not any(s[:2] in ("rf", "rm", "rh") for s in pruned)  # right legs gone
    assert "lf_tibia" in pruned  # left legs kept


def test_color_override_and_default(ax):
    patches = add_neuromechfly(ax=ax, colors={"c_head": "red"})
    assert tuple(patches["c_head"].get_facecolor()) == to_rgba("red")
    # Default color comes from the model (head/thorax base brown ~ (.59,.39,.12)).
    fc = patches["c_thorax"].get_facecolor()
    np.testing.assert_allclose(fc[:3], (0.59, 0.39, 0.12), atol=1e-6)


def test_black_edges_on_by_default_and_disable(ax):
    default = add_neuromechfly(ax=ax)
    assert all(tuple(p.get_edgecolor()) == to_rgba("black") for p in default.values())
    assert all(p.get_linewidth() > 0 for p in default.values())
    # Disable via edgecolor="none" -> fully transparent edge.
    none_edges = add_neuromechfly(ax=ax, edgecolor="none")
    assert all(p.get_edgecolor()[3] == 0 for p in none_edges.values())


def test_default_smoothing_keeps_tarsi(ax):
    # The tolerance must scale with the segment, or thin ones collapse to slivers.
    def area(patch):
        polygons = patch.get_path().to_polygons()
        return max(
            abs(np.sum(x * np.roll(y, 1) - y * np.roll(x, 1))) / 2
            for x, y in (polygon.T for polygon in polygons)
        )

    raw = add_neuromechfly(ax=ax, smoothing=0)
    smoothed = add_neuromechfly(ax=ax)
    for segment in raw:
        if "tarsus" in segment:
            assert 0.9 < area(smoothed[segment]) / area(raw[segment]) < 1.2, segment


def test_smoothing_reduces_vertices(ax):
    raw = add_neuromechfly(ax=ax, smoothing=0)
    smoothed = add_neuromechfly(ax=ax, smoothing=0.03)

    def total_vertices(patches):
        return sum(len(p.get_path().vertices) for p in patches.values())

    assert total_vertices(smoothed) < total_vertices(raw)


def test_grayscale(ax):
    patches = add_neuromechfly(ax=ax, grayscale=True)
    for patch in patches.values():
        r, g, b, _ = patch.get_facecolor()
        assert np.isclose(r, g) and np.isclose(g, b)


def test_degrees_flag_equivalence(ax):
    deg = add_neuromechfly(ax=ax, joint_angles=neutral_pose(degrees=True))
    rad = add_neuromechfly(
        ax=ax, joint_angles=neutral_pose(degrees=False), degrees=False
    )
    np.testing.assert_allclose(
        deg["lf_tibia"].get_path().vertices, rad["lf_tibia"].get_path().vertices
    )


@pytest.mark.parametrize("view", ["left", "right", "front", "back", "top", "bottom"])
def test_views_produce_finite_silhouettes(ax, view):
    patches = add_neuromechfly(ax=ax, view=view)
    assert len(patches) > 50
    for patch in patches.values():
        verts = patch.get_path().vertices
        assert len(verts) >= 4  # at least one triangle (4 path vertices)
        assert np.isfinite(verts).all()


@pytest.mark.parametrize("view, near, far", [("left", "l", "r"), ("right", "r", "l")])
def test_side_views_draw_the_near_side_on_top(ax, view, near, far):
    order = list(add_neuromechfly(ax=ax, view=view))
    for part in ("_wing", "_eye", "f_tibia", "m_tibia", "h_tibia"):
        assert order.index(near + part) > order.index("c_thorax")
        assert order.index(far + part) < order.index("c_thorax")


def test_views_are_rotations():
    # A reflection would swap near and far.
    for name, matrix in _VIEW_MATRICES.items():
        np.testing.assert_allclose(np.linalg.det(matrix), 1, err_msg=name)


def test_fly_is_a_single_layer(ax):
    first = add_neuromechfly(ax=ax, zorder=5, facecolor="red", label="fly")
    add_neuromechfly(ax=ax, zorder=5, xy=(1, 0))
    assert {p.get_zorder() for p in ax.patches} == {5}
    assert list(ax.patches[: len(first)]) == list(first.values())
    assert {tuple(p.get_facecolor()) for p in first.values()} == {to_rgba("red")}
    assert ax.get_legend_handles_labels()[1] == ["fly"]


def test_axes_limits(ax):
    add_neuromechfly(ax=ax, xy=(10, 20))
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    assert x0 < 9 < 11 < x1 and y0 < 19.5 < 20.5 < y1  # the fly is in view
    # A fly in axes coordinates leaves the data limits alone.
    add_neuromechfly(ax=ax, xy=(0.1, 0.9), length=0.1, transform=ax.transAxes)
    assert ax.get_xlim() == (x0, x1) and ax.get_ylim() == (y0, y1)
    # Data coordinates along x only.
    add_neuromechfly(ax=ax, xy=(50, 0.5), transform=ax.get_xaxis_transform())
    assert ax.get_xlim()[1] > 51 and ax.get_ylim() == (y0, y1)
    # A transform on top of the data coordinates.
    add_neuromechfly(ax=ax, transform=Affine2D().translate(100, 0) + ax.transData)
    assert 101 < ax.get_xlim()[1] < 110


def test_legend_entry_has_the_color_of_the_thorax(ax):
    colors = {"tarsus": "k"}
    add_neuromechfly(ax=ax, facecolor="tab:blue", colors=colors, label="fly")
    (handle,), labels = ax.get_legend_handles_labels()
    assert labels == ["fly"]
    assert handle.get_facecolor() == to_rgba("tab:blue")


def test_unknown_view_raises(ax):
    with pytest.raises(ValueError, match="Unknown view"):
        add_neuromechfly(ax=ax, view="sideways")


def test_fk_right_orientation(ax):
    # right view, neutral pose: head is anterior (+screen x) of the thorax and the
    # front tibia hangs ventrally (-screen y) below it. Guards the FK conventions
    # (DOF axis order and right-side sign flip).
    patches = add_neuromechfly(ax=ax, view="right")

    def centroid(seg):
        return patches[seg].get_path().vertices.mean(axis=0)

    thorax, head, tibia = centroid("c_thorax"), centroid("c_head"), centroid("lf_tibia")
    assert head[0] > thorax[0]
    assert tibia[1] < thorax[1]


def test_placement_length_and_xy(ax):
    patches = add_neuromechfly(ax=ax, xy=(10, 20), length=4)
    verts = np.vstack([p.get_path().vertices for p in patches.values()])
    # The fly is centered near xy and roughly `length` units across.
    assert 8 < verts[:, 0].mean() < 12
    assert 18 < verts[:, 1].mean() < 22
    span = verts.max(axis=0) - verts.min(axis=0)
    assert 3 < span.max() < 6  # body ~length, legs extend a bit beyond


def test_segment_triangles_shape_and_mirror():
    left = _load_left_triangles("lf_coxa")
    assert left.ndim == 3 and left.shape[1:] == (3, 3)  # (M, 3 verts, xyz)
    right = _segment_triangles("rf_coxa")
    # The right side reuses the left mesh, mirrored across the sagittal (y) plane.
    np.testing.assert_allclose(right[..., 0], left[..., 0])
    np.testing.assert_allclose(right[..., 1], -left[..., 1])
    np.testing.assert_allclose(right[..., 2], left[..., 2])


def test_silhouette_follows_mesh_not_hull():
    # An L made of two bars, plus a separate sliver. The notch of the L is outside the
    # silhouette (a convex hull would include it), and only the largest blob is kept.
    triangles = np.array(
        [
            [[0, 0], [4, 0], [4, 1]],
            [[0, 0], [4, 1], [0, 1]],
            [[0, 0], [1, 0], [1, 4]],
            [[0, 0], [1, 4], [0, 4]],
            [[8, 0], [9, 0], [8, 1]],
        ],
        dtype=float,
    )
    path = _silhouette_path(triangles)
    assert path.contains_point((3.5, 0.5))  # in one bar
    assert path.contains_point((0.5, 3.5))  # in the other
    assert not path.contains_point((2.0, 2.0))  # in the notch
    assert not path.contains_point((8.3, 0.2))  # in the sliver
