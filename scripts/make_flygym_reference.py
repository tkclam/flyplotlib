"""Write `tests/data/flygym_reference.json`: poses and where flygym puts the segments.

Run it with the flygym release that the bundled model comes from (`REF` in
`vendor_neuromechfly_assets.py`), not in flyplotlib's own environment:

    uv run --no-project --with flygym==2.1.1 python scripts/make_flygym_reference.py

For each axis order it draws one random, left-right asymmetric pose of all DOFs and
records every segment's position and orientation (its x and y axes) relative to the
thorax, computed by MuJoCo from flygym's own model. The test then checks flyplotlib's own kinematics (axis
order, signs on the right side) against it.
"""

import json
from pathlib import Path

import mujoco
import numpy as np
from flygym.anatomy import ALL_SEGMENT_NAMES, AxisOrder, JointPreset, Skeleton
from flygym.compose import NeuroMechFly

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "tests/data/flygym_reference.json"


def make_pose(axis_order: AxisOrder, rng: np.random.Generator) -> dict:
    fly = NeuroMechFly()
    fly.add_joints(
        Skeleton(axis_order=axis_order, joint_preset=JointPreset.ALL_POSSIBLE)
    )
    model, data = fly.compile()
    data.qpos[:] = 0
    angles = {}
    for i in range(model.njnt):
        if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i).split("/")[-1]
        angles[name] = round(float(rng.uniform(-1.5, 1.5)), 4)
        data.qpos[model.jnt_qposadr[i]] = angles[name]
    mujoco.mj_forward(model, data)

    bodies = {}
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i).split("/")[-1]
        if name in ALL_SEGMENT_NAMES:
            bodies[name] = i
    root = bodies["c_thorax"]
    to_root = data.xmat[root].reshape(3, 3).T
    positions = {
        name: (to_root @ (data.xpos[i] - data.xpos[root])).round(6).tolist()
        for name, i in bodies.items()
    }
    x_and_y_axes = {
        name: (to_root @ data.xmat[i].reshape(3, 3))[:, :2].T.round(6).ravel().tolist()
        for name, i in bodies.items()
    }
    return {
        "angles_rad": angles,
        "positions_mm": positions,
        "x_and_y_axes": x_and_y_axes,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    orders = (AxisOrder.PITCH_ROLL_YAW, AxisOrder.YAW_PITCH_ROLL)
    reference = {order.to_str(): make_pose(order, rng) for order in orders}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(reference) + "\n")
