"""Tests for :mod:`flyplotlib.core`.

Generic SVG-rendering behavior (bounding boxes, affine placement, the path
caching, vectorization, ...) is tested in the svg2mpl package; here we only
exercise the bundled-asset path resolution.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.collections import PathCollection

from flyplotlib import add_paths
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
    result = add_paths("leg.svg", ax=ax, force_patches=True)
    assert isinstance(result, PathCollection | dict)
