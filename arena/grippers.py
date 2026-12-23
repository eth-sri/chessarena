"""Mount published grippers on the arena wrists with local camera and IK frames.

The arena defaults apply to chess pieces. Restore the MJCF defaults on each
imported subtree before applying the model's own classes and contact settings.
See assets/NOTICE.md for pinned revisions and the corresponding licenses.
"""

import json
import xml.etree.ElementTree as ET
from copy import deepcopy
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .mjcf import ASSETS, add, vec, view

SOURCE = {
    "aloha": "aloha/published/aloha.xml",
    "piper": "piper/published/piper.xml",
    "franka": "franka_emika_panda/hand.xml",
    "ur5e": "robotiq_2f85/2f85.xml",
    "so101": "so101/published/so101_new_calib.xml",
}
MAX_GAP_MM = {"aloha": 58, "piper": 70, "franka": 80, "ur5e": 85, "so101": 55}
# Published maximum closing speeds of the opening: 50 mm/s per finger on the
# Franka Hand and 150 mm/s on the 2F-85. The other tools have no published
# figure and keep the requested ramp.
GRIP_SPEED_MM_S = {"franka": 100, "ur5e": 150}
# Squeeze per finger in newtons once a closing jaw is blocked. Franka: 60 N,
# the force libfranka's grasp example requests within the hand's adjustable
# 30-70 N continuous range. PiPER: AgileX's rated 40 N. ALOHA: 27.9 N measured
# at the follower fingertips (ALOHA 2 paper, Fig. 4). The published servos
# reached 0.2-8 N on a pawn. One motor drives both fingers and supplies twice
# the squeeze. The 2F-85 keeps its published model, about 45 N per pad and
# inside its adjustable 20-235 N.
GRIP_N = {"franka": 60, "piper": 40, "aloha": 27.9}
# Assumed blocked travel per finger. This sets effective stiffness. No
# force-versus-gap measurements are available for these three mechanisms.
SATURATION_M = 0.003
# LeRobot's SO-101 follower writes Max_Torque_Limit 500, Protection_Current
# 250 and Overload_Torque 25 to the gripper servo. In Feetech's STS table,
# Overload_Torque is the load that starts Protection_Time (default 2 s). The
# servo then outputs Protective_Torque (default 20%). Percentages refer to the
# 2.94 N m stall torque of the 12 V STS3215.
STS3215_STALL_NM = 2.94
# Inside-face separation in the standalone 2F-85, unloaded. Commands 0..255
# in steps of 17, 350 x 2 ms steps per command, gravity zero. Its four-bar
# linkage changes both reach and aperture. Never override the linked motion.
ROBOTIQ_MM = (
    85.162,
    80.270,
    75.178,
    69.905,
    64.464,
    58.871,
    53.139,
    47.283,
    41.320,
    35.265,
    29.133,
    22.943,
    16.709,
    10.448,
    4.177,
    0.882,
)


def grip_ramp_seconds(kind, initial, target):
    """Bound peak aperture speed along a smoothstep in native actuator units."""
    speed = GRIP_SPEED_MM_S.get(kind)
    if speed is None:
        return 0.0
    # Smoothstep peaks at 1.5 times its mean rate. Bound the Robotiq linkage
    # by its steepest calibrated segment, including on a partial reversal.
    mm_per_unit = max(-np.diff(ROBOTIQ_MM)) / 17 if kind == "ur5e" else MAX_GAP_MM[kind] / 255
    return 1.5 * abs(target - initial) * mm_per_unit / speed


def parallel_control(kind, width):
    """Convert a desired jaw gap in metres to one native actuator target."""
    if kind == "ur5e":
        return float(np.interp(width * 1000, ROBOTIQ_MM[::-1], np.arange(255, -1, -17)))
    if kind == "franka":
        return 255 * width / 0.08
    if kind == "aloha":
        # The rail encoder origin is at the finger bases, not the tips.
        return 0.008 + width / 2
    if kind == "piper":
        return width / 2
    raise ValueError(kind)


def _shared(node):
    for item in node.iter():
        for key in ("class", "childclass", "mesh", "material"):
            if key in item.attrib:
                item.set(key, "jaw/" + item.get(key))


def _install(root, src, folder):
    asset = root.find("asset")
    if any(node.get("name", "").startswith("jaw/") for node in asset):
        return
    for default in deepcopy(src.findall("default/default")):
        # Only the SO-101 has non-nested servo classes.
        if default.get("class") not in (
            "panda",
            "2f85",
            "vx300s",
            "piper",
            "so101_new_calib",
            "sts3215",
        ):
            continue
        geom = default.find("geom")
        if geom is None:
            geom = add(default, "geom")
        geom.attrib.update(
            friction="1 .005 .0001", solref=".02 1", solimp=".9 .95 .001 .5 2", condim="3"
        )
        _shared(default)
        root.find("default").append(default)
    for node in src.find("asset"):
        if node.tag == "mesh":
            file = folder / "assets" / node.get("file")
            # For complete robot XML only the gripper meshes are vendored.
            if not file.is_file():
                continue
            node.set("name", node.get("name", file.stem))
            node.set("file", str(file))
        node.set("name", "jaw/" + node.get("name"))
        _shared(node)
        asset.append(node)


def _scope(node, side):
    _shared(node)
    for item in node.iter():
        for key in ("name", "body1", "body2", "joint", "joint1", "joint2", "tendon"):
            if key in item.attrib:
                item.set(key, side + "/" + item.get(key).removeprefix("left/"))
        if item.tag == "geom" and item.get("class") != "jaw/visual":
            item.set("rgba", "0 0 0 0")
        if item.tag == "site":
            item.set("rgba", "0 0 0 0")


def _site(body, name, pos):
    add(body, "site", name=name, pos=pos, size=0.0004, rgba="0 0 0 0")


def _section(root, tag):
    section = root.find(tag)
    return add(root, tag) if section is None else section


def _xyz(node):
    return np.fromstring(node.get("pos", "0 0 0"), sep=" ")


def _rotation(node):
    return Rotation.from_quat(np.roll(np.fromstring(node.get("quat", "1 0 0 0"), sep=" "), -1))


@lru_cache
def _fixed_inertials():
    # The standalone file infers inertias on these fixed links from meshes.
    # The arena disables global inference to keep the furniture massless.
    model = mj.MjModel.from_xml_path(str(ASSETS / SOURCE["ur5e"]))
    return {
        b.name: dict(
            mass=b.mass.copy(), pos=b.ipos.copy(), quat=b.iquat.copy(), diaginertia=b.inertia.copy()
        )
        for b in (
            model.body("base_mount"),
            model.body("left_silicone_pad"),
            model.body("right_silicone_pad"),
        )
    }


def _robotiq(src, tool):
    tool.find("body").set("name", "robotiq_base")
    for pair in src.findall("contact/exclude[@body1='base']"):
        pair.set("body1", "robotiq_base")
    for node in tool.iter("body"):
        values = _fixed_inertials().get(node.get("name"))
        if values:
            add(node, "inertial", **values)
    for index, label in enumerate(("left", "right")):
        pad = tool.find(f".//body[@name='{label}_pad']")
        _site(pad, f"pad{index}", [0, -0.0066, 0.01875])
        # PhysX needs the frame at the hinge. Translate the
        # follower frame, preserving every shape, inertia and loop anchor.
        link = tool.find(f".//body[@name='{label}_follower']")
        pivot = _xyz(src.find("default/default/default[@class='follower']/joint"))
        link.set("pos", vec(_xyz(link) + pivot))
        for child in link:
            child.set("pos", "0 0 0" if child.tag == "joint" else vec(_xyz(child) - pivot))
        src.find(f"equality/connect[@body1='{label}_follower']").set("anchor", vec(-pivot))
    _site(tool, "tcp", [0, 0, 0.1488])


def _native(src, flange, kind):
    """Keep the compiled wrist's joint and merged inertia. Restore all tool geoms."""
    aloha = kind == "aloha"
    name = "left/gripper_base" if aloha else "link6"
    tool = src.find(f".//body[@name='{name}']")
    # PiPER's arena wrist has a 90 degree change of basis about the slide normal.
    rot = Rotation.identity() if aloha else Rotation.from_euler("z", np.pi / 2)
    for node in list(tool):
        if node.tag not in ("geom", "body"):
            tool.remove(node)
        elif not aloha:
            node.set("pos", vec(rot.apply(_xyz(node))))
            node.set("quat", vec(np.roll((rot * _rotation(node)).as_quat(), 1)))
    for index, body in zip((1, 0), tool.findall("body"), strict=True):
        at_zero = [(1 - 2 * index) * 0.008, 0.00345, 0.103] if aloha else [0, 0, 0.130]
        _site(body, f"pad{index}", _rotation(body).inv().apply(at_zero - _xyz(body)))
    for geom in flange.findall("geom"):
        flange.remove(geom)
    return tool


def _cad_contacts(asset, tool, kind):
    """Replace only the contact proxies that span visible gaps in the imported CAD."""
    shapes = json.loads((ASSETS / "jaw_sections_mm.json").read_text())

    def install(body, key, originals):
        # Retain the native contact classes, including both Robotiq friction
        # zones. All new points are local to the visible geometry's frame.
        frame = body.find(f"geom[@mesh='{key}'][@class='visual']")
        for node in originals:
            body.remove(node)
        for i, vertices in enumerate(shapes[key]):
            name = f"{key}_section{i}"
            if asset.find(f"mesh[@name='jaw/{name}']") is None:
                add(asset, "mesh", name="jaw/" + name, vertex=np.asarray(vertices) * 0.001)
            original = originals[i] if key == "pad" else originals[0]
            geom = add(
                body,
                "geom",
                type="mesh",
                mesh=name,
                pos=_xyz(frame) if frame is not None else [0, 0, 0],
            )
            geom.set("class", original.get("class"))
            if original.get("name"):
                geom.set("name", original.get("name"))
            if frame is not None and frame.get("quat"):
                geom.set("quat", frame.get("quat"))

    if kind == "franka":
        install(tool, "hand_c", [tool.find("geom[@mesh='hand_c']")])
        for finger in tool.findall("body"):
            pads = [
                g for g in finger.findall("geom") if g.get("class", "").startswith("fingertip_pad_")
            ]
            if pads:
                install(finger, "finger_1", pads)
    elif kind == "ur5e":
        for side in ("left", "right"):
            pad = tool.find(f".//body[@name='{side}_pad']")
            install(pad, "pad", [pad.find(f"geom[@class='pad_box{i}']") for i in (1, 2)])
            link = tool.find(f".//body[@name='{side}_follower']")
            install(link, "follower", [link.find("geom[@class='collision']")])
    else:
        for finger in tool.findall("body"):
            key = finger.find("geom[@class='visual']").get("mesh")
            install(finger, key, finger.findall("geom[@class='collision']"))
            # ALOHA's extra contact spheres extend beyond the tip of the STL.
            for node in finger.findall("geom[@class='sphere_collision']"):
                finger.remove(node)


def _rate(kind, actuator, tool):
    """Saturate the published jaw servo at the hardware squeeze within 3 mm per finger."""
    force = 2 * GRIP_N[kind]
    kp = force / SATURATION_M
    if kind == "franka":
        # The split tendon is the mean finger travel. Commands 0..255 span 0..40 mm.
        # 132 N s/m is 0.7 of critical for both fingers with their armature.
        actuator.attrib.update(
            gainprm=f"{kp * 0.04 / 255} 0 0", biasprm=f"0 {-kp} -132", forcerange=f"{-force} {force}"
        )
    elif kind == "piper":
        # 0.5 of critical for both fingers. A higher rate would exceed the
        # explicit damping bound of the driven finger at the 1 ms PhysX step.
        actuator.attrib.update(kp=str(kp), kv="40", forcerange=f"{-force} {force}")
    else:
        # ALOHA limits effort on the finger slides. Its published damping is
        # 0.9 of critical at the new stiffness.
        actuator.set("kp", str(kp))
        for joint in tool.iter("joint"):
            joint.set("actuatorfrcrange", f"{-force} {force}")


def attach(root, flange, side, kind):
    """Attach one gripper to an existing arena wrist and return its control name."""
    path = ASSETS / SOURCE[kind]
    src = ET.parse(path)
    _install(root, src, path.parent)
    native = kind in ("aloha", "piper")
    if native:
        tool = _native(src, flange, kind)
        joints = [src.find("equality/joint")]
        if kind == "aloha":
            ctrl = ET.parse(path.with_name("joint_position_actuators.xml")).find(
                "actuator/position[@name='left/gripper']"
            )
        else:
            ctrl = src.find("actuator/position[@name='gripper']")
        groups = {"equality": joints, "actuator": [ctrl]}
    else:
        tool = src.find("worldbody/body")
        groups = {tag: list(src.find(tag)) for tag in ("contact", "tendon", "equality", "actuator")}
        if kind == "franka":
            flange.remove(flange.find("inertial"))
            # The standalone hand's display pose is replaced by the Panda
            # attachment in panda.xml. Tool X follows the fingers' travel.
            flange.attrib.update(pos="0 0 .107", quat=".9238795 0 0 -.3826834")
            tool.attrib.pop("quat")
            frame = add(tool, "body", name="tool_frame", quat="1 0 0 1")
            _site(frame, "tcp", [0, 0, 0.1029])
            for index, body in enumerate(("right_finger", "left_finger")):
                _site(tool.find(f"body[@name='{body}']"), f"pad{index}", [0, 0, 0.0445])
            view(frame, "wrist", [0, 0.066, 0.037], [0, 0, 0.103], 74, up=[0, -1, 0])
        else:
            _robotiq(src, tool)
            view(tool, "wrist", [0, 0.063, 0.058], [0, 0, 0.144], 74, up=[0, -1, 0])
    if kind in GRIP_N:
        _rate(kind, groups["actuator"][0], tool)
    _cad_contacts(root.find("asset"), tool, kind)
    _scope(tool, side)
    if native:
        flange.extend(tool)
    else:
        flange.append(tool)
    for tag, nodes in groups.items():
        for node in nodes:
            _scope(node, side)
            _section(root, tag).append(node)
    return [groups["actuator"][0].get("name")]


def so101_tool(root, side, fixed, moving):
    """SO-101 uses a single rotating jaw and the fixed wrist shell."""
    path = ASSETS / SOURCE["so101"]
    src = ET.parse(path)
    _install(root, src, path.parent)
    # The full STL hull bridges the stepped pads, exerting force through
    # visible air. Use the measured cross-sections instead.
    sections = json.loads((path.parent / "jaw_sections_mm.json").read_text())
    asset = root.find("asset")
    gripper = src.find(".//body[@name='gripper']")
    jaw = gripper.find("body")
    for original, body in ((gripper, fixed), (jaw, moving)):
        for node in original:
            if node.tag in ("geom", "inertial"):
                if node.get("class") == "collision":
                    # At full STS3215 torque the default 20 ms soft contacts
                    # allowed 6.1 mm of overlap with a 30 mm-board pawn.
                    # Use the two-step time constant and weight these solver
                    # parameters locally. Keep friction and priority intact.
                    node.attrib.update(solref=".004 1", solimp=".98 .999 .0005", solmix="9")
                    mesh = node.get("mesh")
                    if mesh in sections:
                        for index, vertices in enumerate(sections[mesh]):
                            key = f"{mesh}_section{index}"
                            if asset.find(f"mesh[@name='jaw/{key}']") is None:
                                add(asset, "mesh", name="jaw/" + key, vertex=np.array(vertices) * 0.001)
                            part = deepcopy(node)
                            part.set("mesh", key)
                            _scope(part, side)
                            body.append(part)
                        continue
                _scope(node, side)
                body.append(node)
    joint = jaw.find("joint")
    command = src.find("actuator/position[@name='gripper']")
    # The published model allows 3.35 N m, more than the servo's stall torque.
    command.set("forcerange", f"{-Overload.limit} {Overload.limit}")
    for node in (joint, command):
        _scope(node, side)
    moving.append(joint)
    root.find("actuator").append(command)


def constraints(m, links):
    """Yield in-seat constraints in MJCF link frames for the native backends."""
    for eq in range(m.neq):
        a, b = m.eq_obj1id[eq], m.eq_obj2id[eq]
        kind = m.eq_type[eq]
        if kind == mj.mjtEq.mjEQ_JOINT:
            a, b = m.jnt_bodyid[[a, b]]
        if a not in links or b not in links:
            continue
        if kind == mj.mjtEq.mjEQ_JOINT:
            # Only a linear relation with zero offset is used by these jaws.
            if m.eq_data[eq, 0] or m.eq_data[eq, 2:5].any():
                raise ValueError("Unsupported gripper joint equality")
            yield a, b, m.eq_data[eq, 1], None
        elif kind == mj.mjtEq.mjEQ_CONNECT:
            yield a, b, None, m.eq_data[eq, :6].reshape(2, 3)
        else:
            raise ValueError("Unsupported gripper constraint")


class JawDrive:
    """Single motor with a joint or split tendon, in SI units.

    The foreign engines solve contacts and loop closures. Evaluate the
    published affine actuator here, saturating motor effort before splitting
    it across the two drivers. Springs also act on unpowered linkage joints.
    A motor on one slide of a mirrored pair drives both, like the mechanism.
    With a rigid coupling the work is unchanged. The compliant coupling then
    carries only unequal finger loads, not the squeeze.
    """

    def __init__(self, m, joints, actuator):
        self.actuator = a = int(actuator)
        self.gear = np.zeros(len(joints))
        target = m.actuator_trnid[a, 0]
        if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_TENDON:
            start = m.tendon_adr[target]
            for wrap in range(start, start + m.tendon_num[target]):
                self.gear[joints.index(m.wrap_objid[wrap])] = m.wrap_prm[wrap]
        else:
            self.gear[joints.index(target)] = 1
            for eq in range(m.neq):
                pair = m.eq_obj1id[eq], m.eq_obj2id[eq]
                if m.eq_type[eq] != mj.mjtEq.mjEQ_JOINT or target not in pair:
                    continue
                other = pair[0] if pair[1] == target else pair[1]
                ratio = m.eq_data[eq, 1]
                if other in joints and abs(ratio) == 1:
                    self.gear[joints.index(target)] = 0.5
                    self.gear[joints.index(other)] = 0.5 * ratio
        self.k = m.actuator_gainprm[a, 0]
        self.kp, self.kv = -m.actuator_biasprm[a, 1:3]
        self.limit = (
            m.actuator_forcerange[a] if m.actuator_forcelimited[a] else m.jnt_actfrcrange[target]
        )
        self.spring = m.jnt_stiffness[joints]
        self.reference = m.qpos_spring[m.jnt_qposadr[joints]]
        dofs = m.jnt_dofadr[joints]
        self.damping = m.dof_damping[dofs]
        self.friction = m.dof_frictionloss[dofs]
        self.slide = m.jnt_type[joints] == mj.mjtJoint.mjJNT_SLIDE

    def demand(self, ctrl, q, v):
        """Motor effort before saturation."""
        return self.k * ctrl[self.actuator] - self.kp * (self.gear @ q) - self.kv * (self.gear @ v)

    def torque(self, ctrl, q, v):
        force = max(self.limit[0], min(self.limit[1], self.demand(ctrl, q, v)))
        # Dry friction is a smooth approximation to MuJoCo's frictionloss.
        return (
            self.gear * force + self.spring * (self.reference - q) - self.friction * np.tanh(v / 0.01)
        )


class Overload:
    """STS3215 gripper protection with LeRobot's registers, in N m.

    Feetech does not document the release. Assume the servo recovers once the
    demanded effort drops below the threshold, for example when it opens.
    """

    limit = 0.5 * STS3215_STALL_NM
    threshold = 0.25 * STS3215_STALL_NM
    holding = 0.2 * STS3215_STALL_NM
    delay = 2.0

    def __init__(self):
        self.loaded = 0.0

    def update(self, demand, seconds):
        """Return the effort limit for the next interval."""
        self.loaded = self.loaded + seconds if abs(demand) > self.threshold else 0.0
        return self.holding if self.loaded >= self.delay else self.limit
