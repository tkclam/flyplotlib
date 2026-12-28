"""Tests for `flyplotlib.leg`."""

from itertools import product

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.cm import ScalarMappable
from matplotlib.colors import CenteredNorm, LogNorm, TwoSlopeNorm, to_rgba

from flyplotlib import Segment, add_muscles, mushow
from flyplotlib.leg import _to_svg_id, svg_ids


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def test_every_segment_has_svg_id():
    assert set(svg_ids) == set(Segment)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Tibia extensor MN", Segment.TIBIA_EXTENSOR),
        ("tibia_extensor", Segment.TIBIA_EXTENSOR),
        ("Pleural remotor/abductor MN", Segment.PLEURAL_REMOTOR_AND_ABDUCTOR),
        ("LTM1", Segment.LONG_TENDON_MUSCLE_1),
        ("Tergotr.", Segment.TERGOTROCHANTER_EXTENSOR),
        (Segment.FEMUR_REDUCTOR, Segment.FEMUR_REDUCTOR),
        ("Tarsus retro-depressor MN", Segment.TARSUS_RETRO_DEPRESSOR),
        ("Retro depressor", Segment.TARSUS_RETRO_DEPRESSOR),
        ("Pleural tr. flexor", Segment.PLEURAL_TROCHANTER_FLEXOR),
    ],
)
def test_from_str(text, expected):
    assert Segment.from_str(text) == expected


def test_from_str_unknown_warns():
    with pytest.warns(UserWarning):
        assert Segment.from_str("not a real muscle") is None


def test_to_svg_id_accepts_segment_name_and_id():
    assert _to_svg_id(Segment.TIBIA_EXTENSOR) == "Ti-extensor"
    assert _to_svg_id("tibia_extensor") == "Ti-extensor"
    assert _to_svg_id("Ti-extensor") == "Ti-extensor"  # already an SVG id


def test_to_svg_id_unknown_raises():
    with pytest.raises(KeyError):
        _to_svg_id("totally unknown")


def test_add_muscles_force_patches(ax):
    patches = add_muscles(ax=ax)
    assert isinstance(patches, dict)
    assert "Ti-extensor" in patches


def test_add_muscles_exclude_by_segment(ax):
    full = add_muscles(ax=ax)
    pruned = add_muscles(ax=ax, exclude=[Segment.TIBIA_EXTENSOR])
    assert "Ti-extensor" in full
    assert "Ti-extensor" not in pruned


def test_add_muscles_per_path_kwargs_segment_key(ax):
    patches = add_muscles(
        ax=ax, per_path_kwargs={"facecolor": {Segment.TIBIA_EXTENSOR: "red"}}
    )
    assert patches["Ti-extensor"].get_facecolor()[:3] == (1.0, 0.0, 0.0)


def test_mushow_dict(ax):
    result, mappable = mushow(
        {Segment.TIBIA_EXTENSOR: 0.7, Segment.TARSUS_LEVATOR: -1.0}, ax=ax
    )
    assert isinstance(mappable, ScalarMappable)
    assert isinstance(result, dict)


def test_mushow_sequence(ax):
    colored, mappable = mushow(np.arange(18), ax=ax)  # one value per muscle
    assert (mappable.norm.vmin, mappable.norm.vmax) == (0, 17)
    assert colored["Ta-1"].get_facecolor()[3] == 0  # not a muscle: not filled
    colored, _ = mushow([0.1] * 24, ax=ax)  # one value per segment of the drawing
    assert colored["Ta-1"].get_facecolor()[3] == 1
    for n in (3, 30):
        with pytest.raises(ValueError, match=f"got {n}"):
            mushow([0.1] * n, ax=ax)


def test_every_leg_draws_its_own_muscles(ax):
    promotor = Segment.TERGOPLEURAL_OR_PLEURAL_PROMOTOR
    remotor = Segment.PLEURAL_REMOTOR_AND_ABDUCTOR
    pleural_flexor = Segment.PLEURAL_TROCHANTER_FLEXOR
    joint = Segment.TIBIA_TARSUS  # a part of the default drawing only
    lacks = {
        "front": {joint, pleural_flexor},
        "middle": {joint, promotor, remotor},
        "hind": {joint, remotor},
    }
    for (leg, missing), pose in product(lacks.items(), ("flat", "natural")):
        patches = add_muscles(leg=leg, leg_pose=pose, ax=ax)
        outlines = ["Coxa", "Trochanter", "Femur", "Tibia"]
        muscles = {svg_ids[s] for s in Segment if s not in missing}
        assert set(patches) == {*outlines, *muscles}
        assert list(patches)[:4] == outlines  # behind the muscles
        assert patches["Femur"].get_facecolor()[3] == 0


def test_leg_pose_selects_the_drawing(ax):
    def shape(**kwargs):
        paths, _ = mushow({"Ti extensor": 1.0}, leg="middle", ax=ax, **kwargs)
        return paths["Ti-extensor"].get_path().vertices

    assert np.array_equal(shape(), shape(leg_pose="flat"))
    assert not np.array_equal(shape(), shape(leg_pose="natural"))


def test_values_in_enum_order_for_every_segment(ax):
    values = np.arange(len(Segment))
    with pytest.warns(UserWarning, match="leg_middle.svg has no"):
        paths, mappable = mushow(values, leg="middle", ax=ax)
    retro = Segment.TARSUS_RETRO_DEPRESSOR
    expected = mappable.to_rgba(list(Segment).index(retro))
    assert paths[svg_ids[retro]].get_facecolor() == expected


def test_exclude_accepts_abbreviations_as_patterns(ax):
    # "Ti-" must not be taken for the name of the tibia's outline.
    for leg in (None, "middle"):
        with pytest.warns(UserWarning, match="Unknown"):
            patches = add_muscles(leg=leg, exclude=["Ti-"], ax=ax)
        assert not [id_ for id_ in patches if id_.startswith("Ti-")]
    assert "Tibia" in patches
    assert "Coxa" not in add_muscles(leg="hind", exclude=["Coxa"], ax=ax)


def test_mushow_follows_changes_of_a_custom_svg(ax, tmp_path):
    svg = tmp_path / "mine.svg"
    head = """<?xml version="1.0" encoding="ISO-8859-1"?>
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2 1"><!-- \u00e9 -->"""
    flexor = '<path id = "Ti-flexor" d="M0 0L1 0L1 1Z"/>'
    extensor = '<path id="Ti-extensor" d="M1 0L2 0L2 1Z"/>'
    values = {"Ti flexor": 1.0, "Ti extensor": 3.0}
    svg.write_text(f"{head}{flexor}</svg>", "latin-1")
    with pytest.warns(UserWarning, match="mine.svg has no tibia_extensor"):
        _, mappable = mushow(values, svg_path=svg, ax=ax)
    assert (mappable.norm.vmin, mappable.norm.vmax) == (1, 1)
    svg.write_text(f"{head}{flexor}{extensor}</svg>", "latin-1")
    _, mappable = mushow(values, svg_path=svg, ax=ax)
    assert (mappable.norm.vmin, mappable.norm.vmax) == (1, 3)


def test_leg_argument_is_checked(ax):
    with pytest.raises(ValueError, match="'mid'"):
        add_muscles(leg="mid", ax=ax)
    with pytest.raises(ValueError, match="not both"):
        mushow({}, leg="front", svg_path="leg.svg", ax=ax)
    with pytest.raises(ValueError, match="'bent'"):
        add_muscles(leg="front", leg_pose="bent", ax=ax)
    with pytest.raises(ValueError, match="needs a `leg`"):
        mushow({}, leg_pose="natural", ax=ax)


def test_mushow_warns_about_muscles_that_a_leg_lacks(ax):
    values = {"Ti extensor": 1.0, "Pleural trochanter flexor": 2.0}
    remotor = {Segment.PLEURAL_REMOTOR_AND_ABDUCTOR: 50.0}
    with pytest.warns(UserWarning, match="The middle leg has no such muscle"):
        paths, mappable = mushow(values | remotor, leg="middle", ax=ax)
    assert (mappable.norm.vmin, mappable.norm.vmax) == (1, 2)
    assert paths["Pleural-tr-flexor"].get_facecolor() == mappable.to_rgba(2.0)
    assert paths["Femur"].get_facecolor()[3] == 0
    with pytest.warns(UserWarning, match="leg.svg has no pleural_trochanter_flexor"):
        mushow(values, ax=ax)


@pytest.mark.filterwarnings("error")
def test_mushow_does_not_warn_without_a_value(ax):
    remotor = Segment.PLEURAL_REMOTOR_AND_ABDUCTOR
    mushow({"Ti extensor": 1.0, remotor: float("nan")}, leg="middle", ax=ax)
    mushow({"Ti extensor": 1.0, remotor: None}, leg="hind", ax=ax)


def test_mushow_series_like(ax):
    # A pandas Series is not a `Mapping`, and iterating over it yields its values.
    class Series:
        def items(self):
            return iter([("Ti extensor", 1.0), ("Ti flexor", -1.0)])

        def __iter__(self):
            return iter([1.0, -1.0])

    values = {"Ti extensor": 1.0, "Ti flexor": -1.0}
    from_series, _ = mushow(Series(), ax=ax)
    from_dict, _ = mushow(values, ax=ax)
    for key in from_dict:
        assert from_series[key].get_facecolor() == from_dict[key].get_facecolor()


def test_mushow_norm_uses_all_values(ax):
    values = {Segment.PLEURAL_REMOTOR_AND_ABDUCTOR: 1, Segment.TIBIA_FLEXOR: -50}
    values[Segment.TIBIA_EXTENSOR] = 100
    _, mappable = mushow(values, norm=CenteredNorm(), ax=ax)
    assert (mappable.norm.vmin, mappable.norm.vmax) == (-100, 100)
    paths, mappable = mushow(values, norm=LogNorm(), ax=ax)
    assert (mappable.norm.vmin, mappable.norm.vmax) == (1, 100)
    # -50 has no logarithm, so it has no color.
    tibia_flexor = paths[svg_ids[Segment.TIBIA_FLEXOR]]
    assert tibia_flexor.get_facecolor() == to_rgba("white")
    _, mappable = mushow(values, norm=LogNorm(0.1, 1000), ax=ax)  # limits are kept
    assert (mappable.norm.vmin, mappable.norm.vmax) == (0.1, 1000)


def test_mushow_missing_muscles_are_opaque(ax):
    values = {Segment.TROCHANTER_FLEXOR: 1, Segment.TROCHANTER_EXTENSOR: None}
    paths, _ = mushow(values, ax=ax)
    assert paths["Tr-reductor"].get_facecolor() == to_rgba("white")
    paths, _ = mushow(values, missing="0.85", ax=ax)
    assert paths["Tr-reductor"].get_facecolor() == to_rgba("0.85")
    assert paths["Tr-extensor"].get_facecolor() == to_rgba("0.85")


def test_mushow_all_nan_does_not_crash(ax):
    # No finite values -> default vmin/vmax, every muscle uncolored.
    _result, mappable = mushow({}, ax=ax)
    assert mappable.norm.vmin == 0.0
    assert mappable.norm.vmax == 1.0
    mushow({}, norm=TwoSlopeNorm(0), ax=ax)
