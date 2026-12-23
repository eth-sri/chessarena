"""Mount the Menagerie Shadow Hand E3M5 model on each iiwa."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from .mjcf import ASSETS, add, view

FOLDER = ASSETS / "shadow_hand"


def build_hand(root, side, flange):
    model = ET.parse(FOLDER / "right_hand.xml")
    asset = root.find("asset")
    if root.find("tendon") is None:
        # Both seats share the exact same mesh data and actuator defaults.
        add(root, "tendon")
        defaults = model.find("default/default")
        # Keep the hand's contact defaults independent of the chessboard's.
        defaults.find(".//default[@class='plastic_collision']/geom").attrib.update(
            rgba="0 0 0 0", friction="1 0.005 0.0001", condim="3"
        )
        for geom in defaults.findall(".//geom[@material]"):
            geom.set("material", "shadow/" + geom.get("material"))
        root.find("default").append(defaults)
        for item in model.find("asset"):
            if item.tag == "mesh":
                filename = item.get("file")
                item.set("name", Path(filename).stem)
                item.set("file", str(FOLDER / "assets" / filename))
            item.set("name", "shadow/" + item.get("name"))
            asset.append(item)

    forearm = model.find("worldbody/body")
    # The standalone model lies on its side. Mount the whole forearm along
    # flange +Z with the open palm's X axis aligned to the tool's X axis.
    forearm.set("quat", "1 0 0 -1")
    flange.append(forearm)
    for geom in forearm.iter("geom"):
        for field in ("mesh", "material"):
            if field in geom.attrib:
                geom.set(field, "shadow/" + geom.get(field))
    for group in ("contact", "tendon", "actuator"):
        root.find(group).extend(model.find(group))
    for section in (forearm, model.find("contact"), model.find("tendon"), model.find("actuator")):
        for node in section.iter():
            for attr in ("name", "joint", "tendon", "body1", "body2"):
                if attr in node.attrib:
                    node.set(attr, side + "/" + node.get(attr))
    # Reference frames for arm IK and the camera only. No added contact surfaces.
    for index, link in enumerate(("thdistal", "ffdistal")):
        tip = forearm.find(f".//body[@name='{side}/rh_{link}']")
        add(tip, "site", name=f"{side}/pad{index}", pos=[0, 0, 0.02], size=0.0004)
    add(flange, "site", name=side + "/tcp", pos=[0, 0, 0.4], size=0.0004)
    palm = forearm.find(f".//body[@name='{side}/rh_palm']")
    view(palm, side + "/wrist", [0.11, -0.03, 0.025], [0.025, -0.087, 0.105], 88, up=[0, 1, 0])
    return [motor.get("name") for motor in model.find("actuator")]


def joint_transmission(model, joints, motors):
    """Map joint angles or rates to the matching direct and fixed-tendon coordinates."""
    transmission = np.zeros((len(motors), len(joints)))
    index = {j: i for i, j in enumerate(joints)}
    for row, a in zip(transmission, motors, strict=True):
        tr = model.actuator_trnid[a, 0]
        if model.actuator_trntype[a] == mj.mjtTrn.mjTRN_TENDON:
            start = model.tendon_adr[tr]
            for k in range(start, start + model.tendon_num[tr]):
                row[index[model.wrap_objid[k]]] = model.wrap_prm[k]
        else:
            row[index[tr]] = 1
    return transmission


class HandDrives:
    """Map published joint and fixed-tendon drives to an engine's joint order.

    A J0 drive applies one torque to *both* distal joints. Its length is
    J1 + J2, so either joint can keep flexing when the other is blocked.
    """

    def __init__(self, model, joints, motors):
        self.motors = motors
        self.gain = model.actuator_gainprm[motors, 0]
        self.lo, self.hi = model.actuator_forcerange[motors].T
        self.transmission = joint_transmission(model, joints, motors)
        dofs = model.jnt_dofadr[joints]
        self.damping = model.dof_damping[dofs]
        self.loss = model.dof_frictionloss[dofs]
        # A dry-friction step must not reverse a tiny hinge at rest. Smooth
        # near zero over the velocity lost to friction in one physics step.
        self.speed = np.maximum(
            0.01,
            model.dof_frictionloss[dofs]
            * model.opt.timestep
            / np.maximum(1e-9, model.dof_armature[dofs]),
        )

    def torque(self, ctrl, positions, velocities=None):
        error = ctrl[self.motors] - self.transmission @ positions
        torque = (self.gain * error).clip(self.lo, self.hi) @ self.transmission
        if velocities is not None:
            torque -= self.loss * np.tanh(velocities / self.speed)
        return torque
