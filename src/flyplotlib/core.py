"""Core functionality for plotting anatomical structures from SVG files.

The generic SVG-to-matplotlib rendering now lives in the standalone
`svg2mpl` package. This module is a thin layer on top of it: it locates
the bundled SVG assets and applies flyplotlib-friendly defaults.

The bundled artwork is drawn in raw SVG coordinates (`flip_y=False`) to keep its
historical appearance. Any other SVG is flipped from SVG's y-down to matplotlib's
y-up axis, so that it is upright. svg2mpl does not flip gradients and rotated text.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

from svg2mpl import add_svg

__all__ = ["get_data_dir", "add_paths", "add_fly"]


def get_data_dir() -> Path:
    """Return the path to the bundled SVG data directory.

    Returns
    -------
    Path
        The path to the `data` directory shipped with the package.
    """
    return Path(__file__).parent / "data"


def _resolve_svg_path(svg_path: str | Path) -> Path:
    """Resolve `svg_path`, falling back to the bundled data directory."""
    svg_path = Path(svg_path)
    if svg_path.exists():
        return svg_path
    if svg_path.is_absolute():
        raise FileNotFoundError(f"SVG file not found: {svg_path}")
    candidate = get_data_dir() / svg_path
    if not candidate.exists():
        raise FileNotFoundError(
            f"SVG file not found: {svg_path} (also looked in {get_data_dir()})"
        )
    return candidate


def add_paths(
    svg_path: str | Path,
    xy: tuple[float, float] = (0, 0),
    width: float | None = 1,
    height: float | None = None,
    scale: tuple[float, float] | float = (1, 1),
    origin: tuple[float, float] = (0.5, 0.5),
    rotation: float = 0,
    transform=None,
    flip_y: bool | None = None,
    exclude: str | Iterable[str] = (),
    bbox_exclude: str | Iterable[str] = (),
    grayscale: bool = False,
    force_patches: bool = False,
    ax=None,
    per_path_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    **global_kwargs: Any,
):
    """Add the paths of an SVG file to a matplotlib axes.

    A thin wrapper around `svg2mpl.add_svg` that resolves relative paths
    against the bundled data directory.

    Parameters
    ----------
    svg_path : str or Path
        Path to the SVG file. Relative paths that do not exist are looked up in
        the bundled data directory.
    xy : tuple, optional
        The position of the SVG in data coordinates. The default is `(0, 0)`.
    width : float or None, optional
        The width of the bounding box. The default is `1`. If `None`, the
        width is derived from `height` to keep the aspect ratio.
    height : float or None, optional
        The height of the bounding box. The default is `None`, deriving the
        height from `width`.
    scale : float or tuple of float, optional
        An additional scaling factor. The default is `(1, 1)`.
    origin : tuple, optional
        The anchor point of the bounding box, in normalized coordinates. The
        default is `(0.5, 0.5)` (the center).
    rotation : float, optional
        The rotation angle in degrees. The default is `0`.
    transform : Transform, optional
        The transform to compose with. The default is `ax.transData`.
    flip_y : bool, optional
        Flip SVG's y-down axis, so that the drawing is upright. The default is
        `True`, except for the SVGs bundled with flyplotlib. Gradient fills and
        the angle of rotated text are not flipped.
    exclude : str or Iterable[str], optional
        Regular expressions used to exclude paths by their ID.
    bbox_exclude : str or Iterable[str], optional
        Regular expressions for paths to ignore when computing the bounding box
        used for placement.
    grayscale : bool, optional
        Convert fill colors to grayscale if `True`. The default is `False`.
    force_patches : bool, optional
        Return individual `PathPatch` objects instead
        of a single `PathCollection`. This is
        required if you need to address paths individually after drawing.
    ax : Axes, optional
        The axes to draw on. Defaults to the current axes.
    per_path_kwargs : Mapping of Mapping, optional
        Per-path keyword arguments. The outer mapping is keyed by property name
        and the inner mapping by path ID.
    **global_kwargs
        Keyword arguments applied to every path.

    Returns
    -------
    PathCollection or dict
        A `PathCollection` when the paths can be
        batched (the fast path), otherwise a dict mapping path ID to
        `PathPatch`.
    """
    svg_path = _resolve_svg_path(svg_path)
    if flip_y is None:
        # Resolve the folder, not the file: installers may symlink the files.
        flip_y = svg_path.parent.resolve() != get_data_dir().resolve()
    draw = partial(
        add_svg,
        svg_path,
        xy=xy,
        width=width,
        height=height,
        scale=scale,
        origin=origin,
        rotation=rotation,
        transform=transform,
        flip_y=flip_y,
        exclude=exclude,
        bbox_exclude=bbox_exclude,
        grayscale=grayscale,
        ax=ax,
        per_path_kwargs=per_path_kwargs,
        **global_kwargs,
    )
    # svg2mpl 0.1.0 passes a batch one value per path, which a PathCollection does not
    # accept for these properties.
    if force_patches or not {"zorder", "hatch"}.isdisjoint(global_kwargs):
        return draw(force_patches=True)
    try:
        return draw()
    except ValueError as e:
        # The same for a stroke cap or join set by the SVG or the caller. The
        # PathCollection is rejected before anything is drawn.
        if "CapStyle" not in str(e) and "JoinStyle" not in str(e):
            raise
        return draw(force_patches=True)


def add_fly(
    xy: tuple[float, float] = (0, 0),
    rotation: float = 90,
    length: float | None = 3,
    width: float | None = None,
    scale: tuple[float, float] | float = (1, 1),
    origin: tuple[float, float] = (0.65, 0.5),
    transform=None,
    svg_path: str | Path | None = None,
    exclude: str | Iterable[str] = (),
    bbox_exclude: str | Iterable[str] = ("leg", "wing"),
    grayscale: bool = False,
    force_patches: bool = False,
    per_path_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    ax=None,
    **global_kwargs: Any,
):
    """Add a static top-view fly to a matplotlib axes (deprecated).

    Deprecated since 0.8.0: use `flyplotlib.add_neuromechfly` with
    `view="top"`. Its fly points up at `rotation=0`, which is `rotation=90`
    here, and its parts are named differently (see
    `flyplotlib.neuromechfly_segments`).

    Parameters
    ----------
    xy : tuple, optional
        The position of the fly in data coordinates. The default is `(0, 0)`.
    rotation : float, optional
        The rotation angle in degrees. The default is `90` (head up).
    length : float or None, optional
        The length of the fly (head to abdomen). The default is `3`.
    width : float or None, optional
        The width of the fly. If `None`, derived from `length` to keep the
        aspect ratio.
    scale : float or tuple of float, optional
        An additional scaling factor. The default is `(1, 1)`.
    origin : tuple, optional
        The anchor point, in normalized coordinates. The default is
        `(0.65, 0.5)` (roughly the body center of mass).
    transform : Transform, optional
        The transform to compose with. The default is `ax.transData`.
    svg_path : str or Path, optional
        Path to the SVG file. Defaults to the bundled `fly.svg`.
    exclude : str or Iterable[str], optional
        Regular expressions used to exclude paths by their ID.
    bbox_exclude : str or Iterable[str], optional
        Paths to ignore when computing the placement bounding box. Defaults to
        `("leg", "wing")` so flies align by their body.
    grayscale : bool, optional
        Convert fill colors to grayscale if `True`. The default is `False`.
    force_patches : bool, optional
        Return individual patches instead of a single `PathCollection`.
    per_path_kwargs : Mapping of Mapping, optional
        Per-path keyword arguments (see `add_paths`).
    ax : Axes, optional
        The axes to draw on. Defaults to the current axes.
    **global_kwargs
        Keyword arguments applied to every path.

    Returns
    -------
    PathCollection or dict
        See `add_paths`.
    """
    warnings.warn(
        "add_fly is deprecated and will be removed in a future release. Use "
        "add_neuromechfly(view='top', rotation=rotation - 90) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if svg_path is None:
        svg_path = get_data_dir() / "fly.svg"
    return add_paths(
        svg_path=svg_path,
        xy=xy,
        width=length,
        height=width,
        scale=scale,
        origin=origin,
        rotation=rotation,
        transform=transform,
        flip_y=False,
        exclude=exclude,
        bbox_exclude=bbox_exclude,
        grayscale=grayscale,
        force_patches=force_patches,
        per_path_kwargs=per_path_kwargs,
        ax=ax,
        **global_kwargs,
    )
