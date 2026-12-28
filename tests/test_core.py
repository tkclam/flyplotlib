"""Tests for `flyplotlib.core`.

Generic SVG-rendering behavior (bounding boxes, affine placement, the path
caching, vectorization, ...) is tested in the svg2mpl package; here we only
exercise the bundled-asset path resolution.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.collections import PathCollection

from flyplotlib import add_fly, add_paths
from flyplotlib.core import get_data_dir


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def test_get_data_dir():
    data_dir = get_data_dir()
    assert data_dir.name == "data"
    assert (data_dir / "leg.svg").exists()


def test_add_paths_missing_absolute_file_raises():
    with pytest.raises(FileNotFoundError):
        add_paths("/nonexistent/path/to/file.svg")


def test_add_paths_relative_resolves_to_data_dir(ax):
    # "leg.svg" does not exist relative to cwd but lives in the data dir.
    result = add_paths("leg.svg", ax=ax)
    assert "Ti-extensor" in result
    # The bundled drawings are not flipped.
    unflipped = add_paths("leg.svg", ax=ax, flip_y=False)["Ti-extensor"]
    extents = result["Ti-extensor"].get_window_extent().bounds
    assert extents == unflipped.get_window_extent().bounds


def test_add_paths_shows_custom_svg_upright(ax, tmp_path):
    svg = tmp_path / "bars.svg"
    svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
        '<rect id="top" width="10" height="2"/>'
        '<rect id="bottom" y="8" width="4" height="2"/></svg>'
    )

    def heights(**kwargs):
        patches = add_paths(svg, ax=ax, force_patches=True, **kwargs)
        to_data = ax.transData.inverted()
        return {
            k: to_data.transform(p.get_window_extent().get_points())[:, 1].mean()
            for k, p in patches.items()
        }

    y = heights()
    assert y["top"] > y["bottom"]
    y = heights(flip_y=False)
    assert y["top"] < y["bottom"]


def test_add_paths_draws_nothing_twice_on_error(ax, tmp_path):
    svg = tmp_path / "text.svg"
    svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
        '<path id="a" d="M0 0H5V5Z"/><path id="b" d="M5 5H9V9Z"/>'
        '<text x="1" y="9" font-weight="bolder">a</text></svg>'
    )
    with pytest.raises(ValueError, match="bolder"):
        add_paths(svg, ax=ax)
    assert not ax.patches


@pytest.mark.parametrize("kwargs", [{"zorder": 3}, {"hatch": "//"}])
def test_add_paths_with_properties_that_cannot_be_batched(ax, kwargs):
    add_paths("pushing.svg", ax=ax, **kwargs)
    ax.figure.canvas.draw()


@pytest.mark.parametrize("svg_path", [None, "pushing.svg"])
def test_add_fly_is_deprecated_but_works(ax, svg_path):
    with pytest.warns(DeprecationWarning, match="add_neuromechfly"):
        result = add_fly(svg_path=svg_path, ax=ax)
    assert isinstance(result, PathCollection | dict)
