"""Fly leg muscle segments and their visualization."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import svg2mpl

from flyplotlib.core import _resolve_svg_path, add_paths, get_data_dir


class Segment(Enum):
    """Fly leg muscle segments and anatomical parts.

    Order and names of the first 18, the muscles of the default drawing, follow
    those from the supplementary material of Lesser et al. (2024), *Nature*:
    https://doi.org/10.1038/s41586-024-07600-z

    The next two are only in the drawings of the front, middle and hind leg (see the
    `leg` argument of `add_muscles`). `PLEURAL_TROCHANTER_FLEXOR` is the muscle that
    Miller (1950) called the pleural remotor of the middle and hind coxa. It ends on
    the trochanter (Zalokar 1947, Liu et al. 2023).
    """

    TERGOPLEURAL_OR_PLEURAL_PROMOTOR = "tergopleural_or_pleural_promotor"
    PLEURAL_REMOTOR_AND_ABDUCTOR = "pleural_remotor_and_abductor"
    STERNAL_ANTERIOR_ROTATOR = "sternal_anterior_rotator"
    STERNAL_POSTERIOR_ROTATOR = "sternal_posterior_rotator"
    STERNAL_ADDUCTOR = "sternal_adductor"
    TERGOTROCHANTER_EXTENSOR = "tergotrochanter_extensor"
    STERNOTROCHANTER_EXTENSOR = "sternotrochanter_extensor"
    TROCHANTER_EXTENSOR = "trochanter_extensor"
    TROCHANTER_FLEXOR = "trochanter_flexor"
    ACCESSORY_TROCHANTER_FLEXOR = "accessory_trochanter_flexor"
    FEMUR_REDUCTOR = "femur_reductor"
    TIBIA_EXTENSOR = "tibia_extensor"
    TIBIA_FLEXOR = "tibia_flexor"
    ACCESSORY_TIBIA_FLEXOR = "accessory_tibia_flexor"
    TARSUS_DEPRESSOR = "tarsus_depressor"
    TARSUS_LEVATOR = "tarsus_levator"
    LONG_TENDON_MUSCLE_2 = "long_tendon_muscle_2"  # in femur
    LONG_TENDON_MUSCLE_1 = "long_tendon_muscle_1"  # in tibia
    # only in the drawings of the front, middle and hind leg
    PLEURAL_TROCHANTER_FLEXOR = "pleural_trochanter_flexor"  # not in the front leg
    TARSUS_RETRO_DEPRESSOR = "tarsus_retro_depressor"
    # non-muscle segments
    TIBIA_TARSUS = "tibia_tarsus"
    TARSUS_1 = "tarsus_1"
    TARSUS_2 = "tarsus_2"
    TARSUS_3 = "tarsus_3"
    TARSUS_4 = "tarsus_4"
    TARSUS_5 = "tarsus_5"

    @classmethod
    def from_str(cls, s: str | Segment) -> Segment | None:
        """Resolve a (possibly messy) string to a `Segment`.

        Accepts enum members, exact enum values and human-written motor neuron
        names with arbitrary separators, abbreviations and word order.

        Parameters
        ----------
        s : str or Segment
            The value to resolve.

        Returns
        -------
        Segment or None
            The matching segment, or `None` (with a warning) if unknown.
        """
        if isinstance(s, cls):
            return s
        tuple_ = _mn_tuple_from_string(s)
        segment = _mn_tuple_to_segment.get(tuple_)
        if segment is None:
            warnings.warn(f"Unknown motor neuron / segment: {s!r}", stacklevel=2)
        return segment


def _mn_tuple_from_string(s: str | Segment) -> tuple[str, ...]:
    """Normalize a motor neuron / segment name into a canonical word tuple."""
    if isinstance(s, Segment):
        s = s.value
    s = s.lower()
    for sep in "/-_.,":
        s = s.replace(sep, " ")
    word_map = {
        "long tendon muscle": "ltm",
        "accessory": "acc",
        "tibia": "ti",
        "femur": "fe",
        "trochanter": "tr",
        "tarsus": "ta",
        "ltm1": "ltm 1",
        "ltm2": "ltm 2",
    }
    for k, v in word_map.items():
        s = s.replace(k, v)
    ignored_words = {"and", "or", "mn"}
    words = set(s.split()) - ignored_words
    tuple_ = tuple(sorted(words))
    tuple_map = {
        ("tergotr",): ("extensor", "tergotr"),
        ("sternotr",): ("extensor", "sternotr"),
        ("1", "ltm", "ti"): ("1", "ltm"),
        ("2", "fe", "ltm"): ("2", "ltm"),
        ("reductor", "tr"): ("acc", "flexor", "tr"),
        ("flexor", "ta"): ("levator", "ta"),
        ("extensor", "ta"): ("depressor", "ta"),
        ("depressor", "retro"): ("depressor", "retro", "ta"),
        ("retrodepressor", "ta"): ("depressor", "retro", "ta"),
    }
    return tuple_map.get(tuple_, tuple_)


# The segments that are muscles, in enum order (the rest are parts of the tarsus).
_MUSCLES = tuple(Segment)[: list(Segment).index(Segment.TIBIA_TARSUS)]
# What a plain sequence of values can stand for, by its length: the 18 muscles or all 24
# segments of the default drawing, or every member of `Segment`.
_SEQUENCES = {
    len(order): order
    for order in (
        _MUSCLES[:18],
        tuple(s for s in Segment if s not in _MUSCLES[18:]),
        tuple(Segment),
    )
}
_LEGS = ("front", "middle", "hind")
_LEG_POSES = ("flat", "natural")

# Mapping from normalized tuple representation to Segment enum.
_mn_tuple_to_segment = {
    _mn_tuple_from_string(segment.value): segment for segment in Segment
}

# Mapping from Segment enum to SVG path IDs in `leg.svg` and `leg_{front,middle,hind}.svg`.
svg_ids: dict[Segment, str] = {
    Segment.TERGOPLEURAL_OR_PLEURAL_PROMOTOR: "Tergopleural-Pleural-promotor",
    Segment.PLEURAL_REMOTOR_AND_ABDUCTOR: "Pleural-remotor-abductor",
    Segment.STERNAL_ANTERIOR_ROTATOR: "Sternal-anterior-rotator",
    Segment.STERNAL_POSTERIOR_ROTATOR: "Sternal-posterior-rotator",
    Segment.STERNAL_ADDUCTOR: "Sternal-adductor",
    Segment.TERGOTROCHANTER_EXTENSOR: "Tergotr.",
    Segment.STERNOTROCHANTER_EXTENSOR: "Sternotrochanter",
    Segment.TROCHANTER_EXTENSOR: "Tr-extensor",
    Segment.TROCHANTER_FLEXOR: "Tr-flexor",
    Segment.ACCESSORY_TROCHANTER_FLEXOR: "Tr-reductor",
    Segment.FEMUR_REDUCTOR: "Fe-reductor",
    Segment.TIBIA_EXTENSOR: "Ti-extensor",
    Segment.TIBIA_FLEXOR: "Ti-flexor",
    Segment.ACCESSORY_TIBIA_FLEXOR: "Ti-acc.-flexor",
    Segment.TARSUS_DEPRESSOR: "Ta-extensor",
    Segment.TARSUS_LEVATOR: "Ta-flexor",
    Segment.LONG_TENDON_MUSCLE_2: "LTM-2",
    Segment.LONG_TENDON_MUSCLE_1: "LTM-1",
    Segment.TIBIA_TARSUS: "Ti-Ta",
    Segment.TARSUS_1: "Ta-1",
    Segment.TARSUS_2: "Ta-2",
    Segment.TARSUS_3: "Ta-3",
    Segment.TARSUS_4: "Ta-4",
    Segment.TARSUS_5: "Ta-5",
    Segment.PLEURAL_TROCHANTER_FLEXOR: "Pleural-tr-flexor",
    Segment.TARSUS_RETRO_DEPRESSOR: "Ta-retro-depressor",
}
# Outlines in `leg_{front,middle,hind}.svg`, behind the muscles.
_OUTLINE_IDS = ("Coxa", "Trochanter", "Femur", "Tibia")

_svg_id_set = frozenset(svg_ids.values()) | frozenset(_OUTLINE_IDS)


def _to_svg_id(key: str | Segment) -> str:
    """Resolve a segment, segment name or raw SVG ID to an SVG path ID."""
    if key in _svg_id_set:
        return key  # already an SVG path ID
    segment = (
        key
        if isinstance(key, Segment)
        else _mn_tuple_to_segment.get(_mn_tuple_from_string(key))
    )
    if segment is None:
        raise KeyError(f"Cannot resolve {key!r} to a leg SVG path ID.")
    return svg_ids[segment]


def _leg_svg(leg: str | None, svg_path: str | Path | None, leg_pose: str) -> str | Path:
    """The drawing that these arguments of `add_muscles` stand for."""
    if leg_pose not in _LEG_POSES:
        raise ValueError(f"`leg_pose` must be one of {_LEG_POSES}, got {leg_pose!r}.")
    if leg is None:
        if leg_pose != "flat":
            raise ValueError("`leg_pose` needs a `leg`.")
        return get_data_dir() / "leg.svg" if svg_path is None else svg_path
    if svg_path is not None:
        raise ValueError("Pass either `leg` or `svg_path`, not both.")
    if leg not in _LEGS:
        raise ValueError(f"`leg` must be one of {_LEGS} or None, got {leg!r}.")
    suffix = "" if leg_pose == "flat" else f"_{leg_pose}"
    return get_data_dir() / f"leg_{leg}{suffix}.svg"


def _drawn_segments(svg_path: str | Path) -> frozenset[Segment]:
    """The segments that a drawing contains."""
    ids = {shape.id for shape in svg2mpl.load(_resolve_svg_path(svg_path)).shapes}
    return frozenset(segment for segment, id_ in svg_ids.items() if id_ in ids)


def add_muscles(
    xy: tuple[float, float] = (0, 0),
    rotation: float = 0,
    width: float | None = None,
    height: float | None = 1,
    scale: tuple[float, float] | float = (1, -1),
    origin: tuple[float, float] = (0.5, 0.5),
    transform=None,
    svg_path: str | Path | None = None,
    exclude: Iterable[str | Segment] = (),
    bbox_exclude: Iterable[str | Segment] = (),
    force_patches: bool = True,
    ax=None,
    per_path_kwargs: Mapping[str, Mapping[str | Segment, Any]] | None = None,
    leg: str | None = None,
    leg_pose: str = "flat",
    **global_kwargs: Any,
):
    """Add the fly leg muscles to a matplotlib axes.

    Parameters
    ----------
    xy : tuple, optional
        The position of the leg in data coordinates. The default is `(0, 0)`.
    rotation : float, optional
        The rotation angle in degrees. The default is `0`.
    width : float or None, optional
        The width of the leg. If `None`, derived from `height`.
    height : float or None, optional
        The height of the leg. The default is `1`.
    scale : float or tuple of float, optional
        An additional scaling factor. The default is `(1, -1)`.
    origin : tuple, optional
        The anchor point, in normalized coordinates. The default is
        `(0.5, 0.5)`.
    transform : Transform, optional
        The transform to compose with. The default is `ax.transData`.
    svg_path : str or Path, optional
        Path to the SVG file. Defaults to the bundled `leg.svg`, a schematic front
        leg.
    exclude : Iterable[str or Segment], optional
        Segments (or regular expressions) to exclude.
    bbox_exclude : Iterable[str or Segment], optional
        Segments (or regular expressions) to ignore for placement.
    force_patches : bool, optional
        Return individual patches keyed by SVG ID instead of a single
        `PathCollection`. The default is `True` so individual muscles can be
        styled after drawing.
    ax : Axes, optional
        The axes to draw on. Defaults to the current axes.
    per_path_kwargs : Mapping, optional
        Per-path keyword arguments. The inner mapping may be keyed by
        `Segment`, a segment name or a raw SVG ID.
    leg : {"front", "middle", "hind"} or None, optional
        Draw this leg's own muscles, with the outlines of the leg segments, instead
        of the default schematic. It is a left leg opened up flat, with the fly facing
        left (`scale=(-1, -1)` gives the right leg). The front leg is seen from
        outside, the other two from outside and in front. The muscles lie where
        they do in a 3D model traced from X-ray scans, cut off at the outline of their
        leg segment. Tendons are not drawn, so muscles from the thorax that move the
        trochanter stop short of it. Widths and overlaps are schematic, and femur,
        tibia and tarsus are shortened. The outlines have the IDs `"Coxa"`,
        `"Trochanter"`, `"Femur"` and `"Tibia"`.
    leg_pose : {"flat", "natural"}, optional
        How `leg` is posed. `"flat"` (default) opens it up. `"natural"` shows it bent
        as in the neutral standing pose, seen straight onto the plane through its
        joints and with the true proportions of its segments; a few muscles in and
        near the thorax are moved slightly apart.
    **global_kwargs
        Keyword arguments applied to every path.

    Returns
    -------
    PathCollection or dict
        See `flyplotlib.add_paths`.
    """
    svg_path = _leg_svg(leg, svg_path, leg_pose)

    if per_path_kwargs is not None:
        per_path_kwargs = {
            prop: {_to_svg_id(k): v for k, v in mapping.items()}
            for prop, mapping in per_path_kwargs.items()
        }

    exclude = [_segment_pattern(s) for s in exclude]
    bbox_exclude = [_segment_pattern(s) for s in bbox_exclude]

    return add_paths(
        svg_path=svg_path,
        xy=xy,
        width=width,
        height=height,
        scale=scale,
        origin=origin,
        rotation=rotation,
        transform=transform,
        flip_y=False,  # `scale` already flips the leg
        exclude=exclude,
        bbox_exclude=bbox_exclude,
        force_patches=force_patches,
        ax=ax,
        per_path_kwargs=per_path_kwargs,
        **global_kwargs,
    )


def _segment_pattern(s: str | Segment) -> str:
    """Resolve a segment to its SVG ID, leaving unknown strings as regex."""
    if isinstance(s, str) and s in _svg_id_set:
        return s
    segment = Segment.from_str(s)
    return svg_ids[segment] if segment is not None else s


def mushow(
    x: Mapping[str | Segment, float] | Iterable[float],
    cmap="viridis",
    norm=None,
    vmin: float | None = None,
    vmax: float | None = None,
    missing: Any = "white",
    leg: str | None = None,
    leg_pose: str = "flat",
    **kwargs: Any,
):
    """Color the leg muscles by a per-muscle scalar value ("muscle imshow").

    Parameters
    ----------
    x : Mapping or Iterable
        Muscle values. Either a mapping of `{segment: value}` or a pandas Series
        indexed by segment (segments may be `Segment` members, names or SVG
        IDs), or a plain sequence of values in `Segment` order: one for each of the
        18 muscles or 24 segments of the default drawing, or for each member of
        `Segment`. Muscles that are left out, have no finite value (`nan`, `None`) or
        one that the norm cannot scale (e.g. 0 with a `LogNorm`) get the `missing`
        color. A value for a muscle that the drawing lacks gives a warning and does not
        count for the color limits.
    cmap : str or Colormap, optional
        The colormap. The default is `"viridis"`.
    norm : Normalize, optional
        A normalization instance. If given, `vmin`/`vmax` are ignored. Limits
        that it leaves open are computed from all finite values, as in `imshow`.
    vmin, vmax : float, optional
        The color scale limits. Auto-computed from finite values if `None`.
    missing : color, optional
        The fill of muscles without a value. The default is `"white"`. Choose
        another color (e.g. `"0.85"`) if white is also a color of `cmap`. Avoid
        `"none"`: some muscles overlap, and a transparent one shows the color of
        the muscle behind it. Leg segments without a value are never filled.
    leg : {"front", "middle", "hind"} or None, optional
        The leg to draw, see `add_muscles`. The legs do not have the same muscles.
    leg_pose : {"flat", "natural"}, optional
        How `leg` is posed, see `add_muscles`.
    **kwargs
        Additional keyword arguments forwarded to `add_muscles`.

    Returns
    -------
    tuple
        `(paths, mappable)` where `paths` is the return value of
        `add_muscles` and `mappable` is a
        `ScalarMappable` suitable for `colorbar`.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    # A mapping or a pandas Series. A Series with a plain integer index is a sequence.
    items = list(x.items()) if hasattr(x, "items") else None
    if items is None or (
        items and not any(isinstance(k, str | Segment) for k, _ in items)
    ):
        x = list(x) if items is None else [v for _, v in items]
        if len(x) not in _SEQUENCES:
            raise ValueError(
                "Expected 18 values (one per muscle of the default drawing), 24 (one "
                f"per segment of it) or {len(Segment)} (one per member of `Segment`), in "
                f"the order of `Segment`, got {len(x)}. Pass a dict to color only some "
                "muscles."
            )
        items = zip(_SEQUENCES[len(x)], x, strict=True)

    svg_path = _leg_svg(leg, kwargs.pop("svg_path", None), leg_pose)
    drawn = _drawn_segments(svg_path)

    values = {segment: float("nan") for segment in Segment if segment in drawn}
    for k, v in items:
        segment = k if isinstance(k, Segment) else Segment.from_str(k)
        if segment is None or v is None:
            continue
        if segment in drawn:
            values[segment] = v
        elif isfinite(v):
            _warn_not_drawn(segment, leg, svg_path)

    finite = [v for v in values.values() if isfinite(v)]
    if norm is None:
        if vmin is None:
            vmin = min(finite) if finite else 0.0
        if vmax is None:
            vmax = max(finite) if finite else 1.0
        norm = Normalize(vmin=vmin, vmax=vmax)
    mappable = ScalarMappable(norm=norm, cmap=cmap)
    # Fix open limits from all values at once; otherwise the norm would take them from
    # the first muscle it is called with.
    if finite:
        mappable.norm.autoscale_None(np.array(finite))
    facecolor = dict.fromkeys(_OUTLINE_IDS, "none") if leg is not None else {}
    for segment, v in values.items():
        if isfinite(v) and not np.ma.is_masked(mappable.norm(v)):
            color = mappable.to_rgba(v)
        else:
            color = missing if segment in _MUSCLES else "none"
        facecolor[svg_ids[segment]] = color
    paths = add_muscles(
        svg_path=svg_path, per_path_kwargs={"facecolor": facecolor}, **kwargs
    )
    return paths, mappable


def _warn_not_drawn(segment: Segment, leg: str | None, svg_path: str | Path) -> None:
    """Warn that a value given to `mushow` has no place in the drawing."""
    message = f"{Path(svg_path).name} has no {segment.value}: its value is not shown."
    if segment is Segment.PLEURAL_REMOTOR_AND_ABDUCTOR and leg in ("middle", "hind"):
        message += (
            f" The {leg} leg has no such muscle. Connectomes name its motor neurons"
            " after similar ones of the front leg; which muscle they supply is not settled."
        )
    warnings.warn(message, stacklevel=3)
