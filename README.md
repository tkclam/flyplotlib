# flyplotlib

[![PyPI version](https://badge.fury.io/py/flyplotlib.svg)](https://badge.fury.io/py/flyplotlib)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/tkclam/flyplotlib/blob/main/LICENSE)

**flyplotlib** adds vector graphics of fruit flies (*Drosophila melanogaster*),
posed NeuroMechFly cartoons, and their leg muscles to
[matplotlib](https://matplotlib.org/) plots. Use it to illustrate postures,
trajectories, schematics, and to color leg muscles by per-muscle values (e.g.
activity or connectivity).

<p align="center">
  <img src="assets/muscles.png" width="22%" alt="Leg muscles colored by value"/>
</p>

## Installation

```sh
pip install flyplotlib
```

or with [uv](https://docs.astral.sh/uv/):

```sh
uv add flyplotlib
```

Requires Python ≥ 3.10. The runtime dependencies are `matplotlib`, `numpy`,
`shapely` and `svg2mpl`.

## Usage

### Add a posed NeuroMechFly

`add_neuromechfly` draws a fly cartoon in an arbitrary posture, built from the
[NeuroMechFly v2](https://github.com/NeLy-EPFL/flygym) biomechanical model. Given
joint angles and a view, it runs forward kinematics on the model's body segments,
projects them orthographically, and fills the silhouette of each segment's
projected mesh (z-ordered by depth):

```python
import matplotlib.pyplot as plt
from flyplotlib import add_neuromechfly

fig, ax = plt.subplots()
add_neuromechfly(view="right", ax=ax)          # neutral standing pose
ax.set_aspect("equal")
ax.autoscale()
```

`joint_angles` is a mapping of DOF name (`"{parent}-{child}-{axis}"`, e.g.
`"c_thorax-lf_coxa-pitch"`) to angle in degrees (pass `degrees=False` for radians).
Unspecified DOFs fall back to the neutral standing pose, so any subset can be set:

```python
add_neuromechfly(
    joint_angles={
        "c_thorax-lf_coxa-pitch": 60,
        "lf_coxa-lf_trochanterfemur-pitch": -60,
        "lf_trochanterfemur-lf_tibia-pitch": 40,
    },
    view="right",
)
```

Names, signs and units match [flygym](https://github.com/NeLy-EPFL/flygym), so you
can draw a recorded or simulated pose from its joint angles. Set `axis_order` to the
one of your flygym skeleton: `"pitch_roll_yaw"` (the default) or `"yaw_pitch_roll"`,
which joint angles from recorded behavior usually have:

```python
add_neuromechfly(angles, degrees=False, axis_order="yaw_pitch_roll", view="top")
```

The model is the one of flygym 2.1. Leave out wing, haltere and antenna (pedicel and
arista) angles that come from flygym 2.0, where these parts had a different rest
orientation or neutral angle.

`view` is one of `"left"`, `"right"`, `"front"`, `"back"`, `"top"` or `"bottom"`;
placement is controlled by `xy`, `rotation`, `length` and `origin`. A fly is one layer,
whose place among other artists is set by `zorder`. Segments are drawn with
black outlines by default (pass `edgecolor="none"` to disable) and lightly
smoothed to remove the mesh's triangle "staircase" (tune or disable via
`smoothing`). Segments can be hidden with `exclude` (regular expressions on segment
names, e.g. `"wing"` or `"r._"` for the right legs) and recolored with `colors` (a
`{pattern: color}` mapping); colors otherwise come from the model itself.
`neutral_pose()` and `neuromechfly_segments()` list the available DOF and segment
names.

The body meshes and model metadata are bundled with the package, so this needs no
`flygym`/`mujoco`. The silhouette of a given pose/view is cached, so laying out
many flies (e.g. varying only `xy`/`rotation`/`length`) is cheap. That makes it
practical to lay several out along a trajectory:

```python
import numpy as np

fig, ax = plt.subplots(figsize=(7, 2))
for x in np.arange(4 * np.pi, 0, -np.pi / 8):
    add_neuromechfly(
        view="right",
        xy=(x, np.sin(x)),
        rotation=np.rad2deg(np.arctan(np.cos(x))),
        length=1.2,
        ax=ax,
    )
ax.set_aspect(1)
ax.autoscale()
```

### Color leg muscles by value

`mushow` ("muscle imshow") colors each leg muscle by a scalar value and returns a
`ScalarMappable` you can pass to `colorbar`:

```python
import matplotlib.pyplot as plt
from flyplotlib import mushow, Segment

values = {
    Segment.TIBIA_EXTENSOR: 0.707,
    Segment.TARSUS_LEVATOR: -1.0,
    # names are parsed leniently, so this also works:
    "Sternal adductor MN": -0.638,
}

fig, ax = plt.subplots(figsize=(2.5, 4))
paths, mappable = mushow(values, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_aspect("equal")
ax.axis("off")
fig.colorbar(mappable, ax=ax, shrink=0.35, orientation="horizontal")
```

Muscles without a value (or with `nan`) are white; pass e.g. `missing="0.85"` to tell
them from muscles whose value maps to white. Muscle names are
resolved by `Segment.from_str`, which tolerates different separators,
abbreviations and word order (`"Tibia extensor MN"`, `"tibia_extensor"` and
`"ti-extensor"` all map to `Segment.TIBIA_EXTENSOR`).

The default drawing is a schematic front leg. The middle and hind leg have other muscles,
so draw them with `leg`:

```python
fig, axs = plt.subplots(1, 3, figsize=(7, 4))
for ax, leg in zip(axs, ("front", "middle", "hind")):
    mushow({Segment.TIBIA_EXTENSOR: 1}, leg=leg, ax=ax)
    ax.set_aspect("equal")
    ax.axis("off")
```

These are left legs opened up flat, with the fly facing left (`scale=(-1, -1)` gives the
right legs). The front leg is seen from outside, the other two from outside and in front.
The muscles lie where they do in a 3D model traced from X-ray scans, cut off at the
outline of their leg segment. Tendons are not drawn, so the thorax muscles that move the
trochanter stop short of it. Muscle widths and overlaps are schematic, and femur, tibia
and tarsus are shortened.

Pass `leg_pose="natural"` as well to draw the leg bent as in the neutral standing pose
instead, seen straight onto the plane through its joints and with the true proportions of
its segments.

Two muscles are only in these drawings: `Segment.TARSUS_RETRO_DEPRESSOR`, and
`Segment.PLEURAL_TROCHANTER_FLEXOR`, which Miller (1950) called the pleural remotor of the
middle and hind leg. A value for a muscle that a leg lacks gives a warning.

### Style individual muscles

For full control, use `add_muscles`, which returns a dict of patches keyed by
SVG ID, or accepts `per_path_kwargs` to style muscles by `Segment`:

```python
from flyplotlib import add_muscles, Segment

patches = add_muscles(
    per_path_kwargs={"facecolor": {Segment.TIBIA_EXTENSOR: "#f9dd16"}},
)
patches["Ti-flexor"].set_edgecolor("k")
```

### Custom SVGs

`add_paths` draws any SVG file (its `<path>` elements), so you can use your own
artwork with the same placement/rotation/scaling API. It is drawn upright; pass
`flip_y=False` to keep SVG's downward y-axis. Gradient fills and rotated text do not
follow the flip:

```python
from flyplotlib import add_paths

add_paths("my_drawing.svg", xy=(1, 2), rotation=45, width=3)
```

## Performance

Parsing an SVG and computing its exact (Bézier) bounding box is expensive, so
both are cached per file. Repeated `add_paths` calls reuse the cached geometry and take
about a millisecond if the drawing can be drawn as one collection. `add_muscles` and
`mushow` draw one patch per muscle, which takes some tens of milliseconds per leg.

## Development

This project uses [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/tkclam/flyplotlib
cd flyplotlib
uv sync                    # create the environment
uv run pytest              # run the test suite
uv run ruff check          # lint
uv run ruff format         # format
```

Runnable examples live in [`examples/`](examples/).

## Citing

The fly leg muscle anatomy and motor neuron naming follow Lesser et al. (2024),
*Synaptic architecture of leg and wing premotor control networks in Drosophila*,
Nature. https://doi.org/10.1038/s41586-024-07600-z

`add_neuromechfly` uses meshes and rigging from the
[flygym](https://github.com/NeLy-EPFL/flygym) project (Apache-2.0; see
`src/flyplotlib/data/neuromechfly/NOTICE`), the NeuroMechFly v2 model of
Wang-Chen et al. (2024), *NeuroMechFly v2, simulating embodied sensorimotor
control in adult Drosophila*, Nature Methods.
https://doi.org/10.1038/s41592-024-02497-y

## License

[MIT](LICENSE)
