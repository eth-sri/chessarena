import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).parent.resolve() / "assets"
VISUAL = dict(contype=0, conaffinity=0, mass=0, group=2)
HIDDEN = dict(rgba=[0, 0, 0, 0], group=3)


def static_colliders(model, stage):
    """Keep each backend's original contact ordering, then include the camera rig."""
    for name in stage:
        yield model.geom(name).id
    for i in np.flatnonzero((model.geom_bodyid == 0) & (model.geom_contype != 0)):
        if model.geom(i).name not in stage:
            yield i


def vec(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return " ".join(f"{i:.10g}" for i in np.ravel(value))
    return str(value)


def add(parent, tag, **params):
    return ET.SubElement(parent, tag, {k: vec(v) for k, v in params.items()})


def motor(root, joint, kp, kv, force):
    name = joint.get("name")
    add(
        root.find("actuator"),
        "position",
        name=name,
        joint=name,
        kp=kp,
        kv=kv,
        ctrlrange=joint.get("range"),
        forcerange=[-force, force],
    )


def orient(angles):
    return np.roll(Rotation.from_euler("xyz", angles).as_quat(), 1)


def view(body, name, eye, target, fov, up=(0, 0, 1)):
    back = np.subtract(eye, target).astype(float)
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    add(body, "camera", name=name, pos=eye, xyaxes=[right, np.cross(back, right)], fovy=fov)


def visual(body, shape, pos, size, color, **kwargs):
    style = dict(material=color) if isinstance(color, str) else dict(rgba=(*color, 1))
    return add(body, "geom", type=shape, pos=pos, size=size, **style, **VISUAL, **kwargs)
