"""Draw `leg_{front,middle,hind}.svg` and `leg_*_natural.svg` from a 3D muscle model.

The model (muscle fibers traced in X-ray scans of nine flies and placed in the legs of
NeuroMechFly) is not public, so the drawings are checked in and this script is only
needed to change them:

    M=path/to/leg_muscles
    uv run --frozen --project $M --with shapely python scripts/make_leg_drawings.py $M

A drawing shows a left leg from outside (the front leg), or from outside and in front,
at an angle that keeps the muscles in the thorax apart (`VIEW`). These muscles are
projected as they are; the fly faces left. The leg itself is opened up flat, toward the
side that flexes the trochanter: the front leg forward, the other two outward and
backward. Every muscle keeps its place along its segment, but muscles that reach out of
the model's mesh of their segment are cut off at its outline: about half of the hind
femur reductor and of the middle trochanter extensor (`INSIDE`). Schematic, so that
small and deep muscles stay visible: thorax muscles are slim strands along their mean
course (`STRAND`), femur, tibia and tarsus are shortened (`SHORTEN`), and small and deep
muscles are drawn on top. Tendons are not drawn; most were not traced.

The `_natural` drawings show the same leg in the neutral standing pose, projected onto the
plane fitted to its joints from the thorax to the tarsus, which lie within a few um of it.
It is drawn with the same strands and shortened segments, and some muscles in and near the
thorax are moved by up to 40 um to keep them apart (`MOVE`).
"""

import json
import sys
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
from shapely import Polygon

OUT = Path(__file__).parents[1] / "src" / "flyplotlib" / "data"
LEGS = {"front": ("lf", "Front leg"), "middle": ("lm", "Middle leg"), "hind": ("lh", "Hind leg")}  # fmt: skip
SEGMENTS = ("coxa", "trochanterfemur", "tibia", *(f"tarsus{i}" for i in range(1, 6)))
# Where the femur starts along the trochanter and femur (mm; flygym 2.1.1's
# `rigging_separate_trochanterfemur.yaml`).
FEMUR_START = {"lf": 0.129, "lm": 0.109, "lh": 0.125}
UM = 1e3  # the model is in mm, the drawings are in um

# Directions of femur, tibia and tarsus in the drawing (degrees, 0 = right, 90 = up), for
# a leg that opens to the left. `OPENS`: 1 = right, -1 = left.
POSE = (208.0, 258.0, *(242.0, 236.0, 230.0, 224.0, 218.0))
OPENS = {"lf": -1, "lm": 1, "lh": 1}
SHORTEN = (0.45, 0.45, *[0.55] * 5)  # length of femur, tibia and tarsus segments
TARSUS_WIDTH = 0.55  # so that the shortened tarsus stays slender
VIEW = {"lf": 0.0, "lm": 60.0, "lh": 30.0}  # degrees, 0 = side, 90 = front
STRAND = (
    1.4,
    34.0,
    100.0,
)  # width: times sqrt(volume / length), smallest, largest (um)
SMALLEST = 26.0  # width of muscles inside the leg (um)
# Share of their width at which muscles are drawn that would hide a neighbor.
NARROW = {(leg, "LTM-1"): 0.6 for leg in LEGS} | {("hind", "Tr-extensor"): 0.6}

# In the natural pose: shifts (um; right, up) of muscles that would hide each other.
MOVE = {
    ("front", "Tergotr."): (30, 10),
    ("front", "Tergopleural-Pleural-promotor"): (-5, 15),
    ("front", "Pleural-remotor-abductor"): (-35, -10),
    ("front", "Sternal-posterior-rotator"): (-20, 20),
    ("front", "Sternotrochanter"): (10, -15),
    ("middle", "Sternal-posterior-rotator"): (-30, 25),
    ("middle", "Sternal-anterior-rotator"): (10, -10),
    ("middle", "Sternal-adductor"): (-20, -5),
    ("hind", "Pleural-tr-flexor"): (10, 0),
    ("hind", "Tergopleural-Pleural-promotor"): (-10, 10),
    ("hind", "Tergotr."): (-10, 10),
    ("hind", "Tr-reductor"): (20, 0),
}

# Drawing ID: color, names in the model. Small and deep muscles last, to stay visible. Not
# drawn: two small bundles of middle leg muscles that are drawn (of the sternotrochanter
# and the anterior rotator), and the accessory trochanter extensors: a few short fibers in
# the front leg, which Azevedo et al. (2024) count as trochanter extensor, and two small,
# provisional bundles in the hind leg.
MUSCLES = {
    "Tr-flexor": ("#311ee2", ["Trochanter flexor", "Trochanter flexor, coxal head"]),
    "Tr-extensor": (
        "#faa400",
        [
            "Trochanter extensor",
            "Trochanter extensor, coxal",
        ],
    ),
    "Tr-reductor": ("#2cb54d", ["Accessory trochanter flexor"]),
    "Fe-reductor": ("#f82401", ["Femur reductor"]),
    "Ti-extensor": ("#fbc700", ["Tibia extensor"]),
    "Ti-flexor": ("#3456e2", ["Tibia flexor"]),
    "LTM-2": ("#f0eaa3", ["Long tendon muscle 2 (claw)"]),
    "Ti-acc.-flexor": (
        "#22944d",
        [
            "Accessory tibia flexor, lateral",
            "Accessory tibia flexor, medial",
            "Accessory tibia flexor, posterior",
            "Accessory tibia flexor, anterior",
        ],
    ),
    "Ta-extensor": ("#397ee2", ["Tarsus depressor"]),
    "Ta-flexor": ("#fcc87e", ["Tarsus levator"]),
    "LTM-1": ("#f0eaa3", ["Long tendon muscle 1 (claw)"]),
    "Ta-retro-depressor": (
        "#8fd3ff",
        ["Tarsus retro-depressor, anterior", "Tarsus retro-depressor, posterior"],
    ),
    "Tergotr.": ("#efe952", ["Tergotrochanter extensor"]),
    "Tergopleural-Pleural-promotor": (
        "#2280b8",
        ["Tergopleural promotor", "Pleural promotor"],
    ),
    "Pleural-remotor-abductor": ("#7b2dba", ["Pleural remotor and abductor"]),
    "Pleural-tr-flexor": ("#8478f0", ["Trochanter flexor, pleural head"]),
    "Sternotrochanter": (
        "#ccf750",
        [
            "Sternotrochanter extensor",
            "Sternotrochanter extensor, inner bundle",
            "Sternotrochanter extensor, outer bundle",
        ],
    ),
    "Sternal-posterior-rotator": ("#ae22ba", ["Sternal posterior rotator"]),
    "Sternal-anterior-rotator": (
        "#33c0d0",
        ["Sternal anterior rotator"],
    ),
    "Sternal-adductor": ("#145e67", ["Sternal adductor"]),
}
OUTLINES = {"Coxa": "coxa", "Trochanter": "trochanterfemur", "Femur": "trochanterfemur"}
OUTLINES |= {"Tibia": "tibia"} | {f"Ta-{i}": f"tarsus{i}" for i in range(1, 6)}


# Muscles that are cut off at the outline of their segment.
INSIDE = {"Fe-reductor": "Trochanter"}
INSIDE |= dict.fromkeys(("Tr-extensor", "Tr-flexor", "Tr-reductor"), "Coxa")


def turn(d, degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ d


def direction(degrees):
    return turn(np.array([1.0, 0.0]), degrees)


def shorten(along, k, trochanter):
    """Drawn position (mm) along segment `k`. The trochanter keeps its length."""
    if k == 0:
        return along
    if k > 1:
        return along * SHORTEN[k - 1]
    beyond = np.maximum(along - trochanter, 0)
    return np.minimum(along, trochanter) + beyond * SHORTEN[0]


def half_plane(start, d, along, proximal):
    """The part of the drawing before or after a cut across the femur."""
    n = turn(d, 90)
    cut = start + d * along
    far = -d if proximal else d
    corners = np.array([cut - n, cut + n, cut + n + 2 * far, cut - n + 2 * far])
    return Polygon(corners * UM)


class FlatLeg:
    """Maps model points (mm, x front, y left, z up) of a left leg to the drawing."""

    def __init__(self, model, prefix):
        self.model, self.prefix = model, prefix
        joints = [model.frames[f"{prefix}_{s}"][:3, 3] for s in SEGMENTS]
        self.hip = joints[0]
        self.length = [
            np.linalg.norm(b - a) for a, b in zip(joints[:-1], joints[1:], strict=True)
        ]
        self.length.append(0.0)  # nothing follows the last tarsus segment
        a = np.radians(VIEW[prefix])
        self.view = np.array([[-np.cos(a), np.sin(a), 0], [0, 0, 1]]).T
        coxa = (joints[1] - joints[0]) @ self.view
        coxa /= np.linalg.norm(coxa)
        side = OPENS[prefix]
        self.along = [coxa, *(direction(a) * [-side, 1] for a in POSE)]
        # The trochanter flexes away from the body, tibia and tarsus toward it.
        self.flex = [
            turn(coxa, 90 * side),
            *(turn(d, -90 * side) for d in self.along[1:]),
        ]
        self.start = [np.zeros(2)]
        self.trochanter = FEMUR_START[prefix]
        for k, (d, length) in enumerate(zip(self.along, self.length, strict=True)):
            self.start.append(self.start[-1] + d * self.shorten(length, k))

    def shorten(self, along, k):
        return shorten(along, k, self.trochanter)

    def local(self, x, segment):
        """Along the segment, toward its flexor side, and across (mm)."""
        k = min(SEGMENTS.index(segment), 2)
        frame = self.model.frames[f"{self.prefix}_{segment}"]
        return (x - frame[:3, 3]) @ frame[:3, :3] @ self.model.axes[k].T

    def draw(self, x, segment, from_thorax=False):
        k = SEGMENTS.index(segment)
        q = self.local(x, segment)
        flat = self.start[k] + self.shorten(q[..., :1], k) * self.along[k]
        width = TARSUS_WIDTH if segment.startswith("tarsus") else 1.0
        flat = flat + q[..., 1:2] * self.flex[k] * width
        if from_thorax:
            side = (x - self.hip) @ self.view
            # From the side at the hip to flat at the trochanter.
            t = np.clip(q[..., :1] / self.length[0], 0, 1)
            t = t * t * (3 - 2 * t)
            flat = (1 - t) * side + t * flat
        return flat * UM

    def half(self, along, proximal):
        return half_plane(self.start[1], self.along[1], along, proximal)


class NaturalLeg:
    """Projects a left leg in the neutral pose onto the plane through its joints."""

    def __init__(self, model, prefix):
        joints = np.array([model.frames[f"{prefix}_{s}"][:3, 3] for s in SEGMENTS])
        self.hip = joints[0]
        plane = joints[:4]  # the tarsus bends slightly out of their plane
        normal = np.linalg.svd(plane - plane.mean(0))[2][2]
        # Seen from the front for the middle leg, from outside for the others.
        normal *= np.sign(normal[0 if prefix == "lm" else 1])
        up = np.array([0, 0, 1]) - normal[2] * normal
        up /= np.linalg.norm(up)
        self.view = np.stack([np.cross(up, normal), up], 1)
        self.joints = (joints - self.hip) @ self.view
        steps = np.diff(self.joints, axis=0)
        length = np.linalg.norm(steps, axis=1)
        self.along = steps / length[:, None]
        self.along = np.r_[self.along, self.along[-1:]]
        self.trochanter = FEMUR_START[prefix]
        self.start = [np.zeros(2)]
        for k, (d, n) in enumerate(zip(self.along[:-1], length, strict=True)):
            self.start.append(self.start[-1] + d * self.shorten(n, k))

    def shorten(self, along, k):
        return shorten(along, k, self.trochanter)

    def draw(self, x, segment, from_thorax=False):
        k = SEGMENTS.index(segment)
        q = (x - self.hip) @ self.view
        if k > 0 and not from_thorax:
            q = q - self.joints[k]
            d = self.along[k]
            n = turn(d, 90)
            width = TARSUS_WIDTH if segment.startswith("tarsus") else 1.0
            along, across = (q @ d)[..., None], (q @ n)[..., None]
            q = self.start[k] + self.shorten(along, k) * d + across * width * n
        return q * UM

    def half(self, along, proximal):
        return half_plane(self.start[1], self.along[1], along, proximal)


class Model:
    def __init__(self, root):
        sys.path.insert(0, str(root / "src"))
        from flymuscles.nmf import build_fly, compile_zero_pose
        from flymuscles.posed import (
            AXES,
            NEUTRAL_AXIS_ORDER,
            forward,
            mesh,
            neutral_angles,
        )

        z = np.load(root / "data" / "auto" / "muscle_model.npz")
        rows = json.loads((root / "data" / "auto" / "muscle_model.json").read_text())
        self.rows = {f"{r['region']}|{r['name']}": r for r in rows}
        self.names = [str(n) for n in z["names"]]
        self.x = z["x"].astype(float)
        self.muscle = z["muscle"]
        self.left = z["side"] == ("L" if z["side"].dtype.kind == "U" else 0)
        self.axes, self.frames = AXES, forward(neutral_angles(), NEUTRAL_AXIS_ORDER)
        fly = build_fly()
        zero = compile_zero_pose(fly)
        self._mesh = lambda name: mesh(fly, zero, name)

    def fibers(self, name):
        keep = (self.muscle == self.names.index(name)) & self.left
        return self.x[keep]

    def triangles(self, name):
        g, frame = self._mesh(name), self.frames[name]
        return (g.verts_local @ frame[:3, :3].T + frame[:3, 3])[g.faces]


def smooth_outline(points, sigma, step=2.0):
    """A closed outline (n, 2), smoothed along its length by `sigma`."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    n = max(int(d[-1] / step), 24)
    s = np.linspace(0, d[-1], n, endpoint=False)
    p = np.stack([np.interp(s, d, points[:, i]) for i in (0, 1)], 1)
    f = np.fft.rfftfreq(n, d[-1] / n)
    kernel = np.exp(-2 * (np.pi * f * sigma) ** 2)[:, None]
    return np.fft.irfft(np.fft.rfft(p, axis=0) * kernel, n, axis=0)


def polygons(shape):
    return [g for g in getattr(shape, "geoms", [shape]) if g.area > 0]


def ribbon(center, half):
    """The outline of a band around a line (n, 2) with half widths (n,)."""
    tangent = np.gradient(center, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = tangent[:, ::-1] * [-1, 1]
    outline = np.r_[
        center + half[:, None] * normal, (center - half[:, None] * normal)[::-1]
    ]
    shape = max(polygons(Polygon(outline).buffer(0)), key=lambda g: g.area)
    shape = shape.buffer(-3).buffer(3)
    return Polygon(smooth_outline(np.array(shape.exterior.coords), 6)).buffer(0)


def strand(fibers, thickness):
    """A slim muscle along the mean course of its fibers, thinner at the insertion."""
    course = fibers.mean(0)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(course, axis=0), axis=1))]
    t = np.linspace(0, 1, 25)
    center = np.stack([np.interp(t * d[-1], d, course[:, i]) for i in (0, 1)], 1)
    factor, low, high = STRAND
    taper = np.interp(t, [0, 0.12, 0.35, 0.75, 1], [0.55, 0.9, 1, 0.75, 0.4])
    return ribbon(center, np.clip(factor * thickness, low, high) / 2 * taper)


def belly(fibers, smallest, share=1.0):
    """The smooth silhouette of all fibers of a muscle inside the leg."""
    points = fibers.reshape(-1, 2)
    middle = points.mean(0)
    axis = np.linalg.svd(points - middle, full_matrices=False)[2]
    s, w = ((points - middle) @ axis.T).T
    s0, s1 = np.quantile(s, [0.01, 0.99])
    t = np.linspace(s0, s1, 41)
    window = (s1 - s0) / 12
    near = [w[np.abs(s - x) < window] for x in t]
    edges = np.array([np.quantile(v, [0.02, 0.98]) if len(v) else [0, 0] for v in near])
    kernel = np.exp(-0.5 * (np.arange(-8, 9) / 4) ** 2)
    edges = np.stack(
        [
            np.convolve(np.pad(e, 8, "edge"), kernel / kernel.sum(), "valid")
            for e in edges.T
        ]
    )
    half = np.maximum(share * ((edges[1] - edges[0]) / 2 + 8), smallest / 2)
    u = np.linspace(-1, 1, len(t))
    half = half * (1 - np.abs(u) ** 6) ** 0.5  # round ends
    center = middle + t[:, None] * axis[0] + edges.mean(0)[:, None] * axis[1]
    return ribbon(center, np.maximum(half, 3))


def silhouette(triangles, gap=6.0):
    """The smooth outline of a mesh, given as projected triangles (n, 3, 2).

    Notches narrower than twice `gap` are closed."""
    shape = shapely.union_all(shapely.buffer(shapely.polygons(triangles), 1.5))
    shape = max(polygons(shape.buffer(gap).buffer(-gap)), key=lambda g: g.area)
    return Polygon(smooth_outline(np.array(shape.exterior.coords), 10)).buffer(0)


def path_data(shape, unit, corner, spacing=24.0):
    """SVG path data (closed cubic Bezier curves) through points along the outline."""
    out = []
    for g in polygons(shape):
        ring = np.array(g.exterior.coords)
        n = max(10, round(g.exterior.length / spacing))
        p = smooth_outline(ring, 4, g.exterior.length / n)
        p = (p - corner) * [1, -1] / unit
        before, after = np.roll(p, 1, 0), np.roll(p, -1, 0)
        c1 = p + (after - before) / 6
        c2 = after - (np.roll(p, -2, 0) - p) / 6
        curves = " ".join(
            "C" + " ".join(f"{v:.2f}" for v in np.r_[a, b, c])
            for a, b, c in zip(c1, c2, after, strict=True)
        )
        out.append(f"M{p[0, 0]:.2f} {p[0, 1]:.2f} {curves}Z")
    return "".join(out)


def make(model, leg, prefix, region, pose, move=None, unit=5.0):
    """The SVG of a leg drawn by `pose`, a `FlatLeg` or `NaturalLeg`."""
    shapes = {}
    for id_, segment in OUTLINES.items():
        triangles = pose.draw(model.triangles(f"{prefix}_{segment}"), segment)
        shape = silhouette(triangles, 60.0 if id_ == "Coxa" else 20.0)
        if id_ in ("Trochanter", "Femur"):
            shape &= pose.half(FEMUR_START[prefix], proximal=id_ == "Trochanter")
        shapes[id_] = shape, "none"
    for id_, (color, names) in MUSCLES.items():
        parts = []
        for name in (f"{region}|{n}" for n in names):
            if name not in model.rows:
                continue
            row = model.rows[name]
            segments = row["segments"]
            from_thorax = len(segments) > 1
            fibers = model.fibers(name)
            fibers = pose.draw(fibers, segments[-1].split("_")[1], from_thorax)
            if from_thorax:
                parts.append(strand(fibers, np.sqrt(row["volume"] / row["length"])))
            else:
                parts.append(belly(fibers, SMALLEST, NARROW.get((leg, id_), 1.0)))
        if not parts:
            continue
        shape = shapely.union_all(parts)
        if move and (leg, id_) in move:
            shape = shapely.affinity.translate(shape, *move[leg, id_])
        if id_ in INSIDE:
            # The model's meshes do not enclose all of these muscles' fibers.
            shape = max(polygons(shape & shapes[INSIDE[id_]][0]), key=lambda g: g.area)
        shapes[id_] = shape, color

    lo_x, lo_y, hi_x, hi_y = shapely.total_bounds([s for s, _ in shapes.values()])
    corner = np.array([lo_x, hi_y])
    paths = "".join(
        f'  <path id="{id_}"\n    d="{path_data(shape, unit, corner)}"\n'
        f'    fill="{color}" stroke="{"#808080" if color == "none" else "#000"}"'
        ' stroke-linejoin="round" stroke-width="1"\n  />\n'
        for id_, (shape, color) in shapes.items()
    )
    size = f"{(hi_x - lo_x) / unit:.2f} {(hi_y - lo_y) / unit:.2f}"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size}">\n{paths}</svg>\n'
    )


if __name__ == "__main__":
    model = Model(Path(sys.argv[1]).expanduser())
    for leg, (prefix, region) in LEGS.items():
        flat = make(model, leg, prefix, region, FlatLeg(model, prefix))
        (OUT / f"leg_{leg}.svg").write_text(flat)
        natural = make(model, leg, prefix, region, NaturalLeg(model, prefix), MOVE)
        (OUT / f"leg_{leg}_natural.svg").write_text(natural)
