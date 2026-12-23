"""Build independent servo chains with side-scoped names and shared immutable mesh assets."""

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .grippers import STS3215_STALL_NM, attach, so101_tool
from .hand import build_hand
from .mjcf import ASSETS, HIDDEN, VISUAL, add, motor, orient, vec, view, visual
from .motors import ARM_TORQUE_NM


@dataclass
class Chain:
    kind: str
    names: list
    neutral: list
    fingers: list
    base: list
    direction: int


@lru_cache
def _link_properties():
    return json.loads((ASSETS / "link_inertias.json").read_text())


def _set_inertias(mount, side, kind):
    """Apply link-local central tensors after all tool frames are mounted."""
    for link, values in _link_properties().get(kind, {}).items():
        body = mount.find(f".//body[@name='{side}/{link}']")
        inertia = body.find("inertial")
        inertia.attrib.clear()
        for key in ("mass", "pos", "fullinertia"):
            inertia.set(key, vec(values[key]))
        if kind == "piper" and link in ("link7", "link8"):
            # The two translating fingers have no gravity feedforward of their own.
            body.attrib.pop("gravcomp", None)


def mount_distance(kind, pitch):
    return {
        "franka": 0.43,
        "ur5e": 0.46,
        "so101": 4 * pitch + 0.100,
        "aloha": 4 * pitch + 0.155,
        "piper": 4 * pitch + 0.118,
        "iiwa": 0.567,
    }[kind]


def build_arm(root, side, setup):
    kind = getattr(setup, side)
    sign = 1 if side == "white" else -1
    reach = mount_distance(kind, setup.pitch)
    rise = 0.14 if kind == "piper" else 0
    base = [0, -sign * reach, -0.009 + rise]
    mount = add(
        root.find("worldbody"), "body", name=side + "/mount", pos=base, euler=[0, 0, sign * math.pi / 2]
    )
    if kind == "so101":
        return so101(root, side, mount, base, sign)
    if rise:
        add(
            mount,
            "geom",
            type="cylinder",
            size=[0.061, rise / 2],
            pos=[0, 0, -rise / 2],
            rgba=".18 .21 .26 1",
        )
        for z in (-0.012, -rise + 0.012):
            visual(mount, "cylinder", [0, 0, z], [0.062, 0.002], (0.68, 0.72, 0.78))
    chain = mjcf_arm(root, side, kind, mount, base, sign)
    _set_inertias(mount, side, kind)
    return chain


def mjcf_arm(root, side, kind, mount, base, sign):
    folder = ASSETS / kind
    robot = ET.parse(folder / "robot.xml")
    asset = root.find("asset")
    if not any(m.get("name").startswith(kind + "/") for m in asset.findall("mesh")):
        for node in robot.find("asset"):
            node.set("name", kind + "/" + node.get("name"))
            if "file" in node.attrib:
                node.set("file", str(folder / node.get("file")))
            asset.append(node)
    names = []
    tree = robot.find("worldbody/body")
    mount.append(tree)
    native = kind in ("aloha", "piper")
    limits = ARM_TORQUE_NM[kind]
    hand_name = {"aloha": "gripper_base", "piper": "link6"}.get(kind, "right_hand")
    hand = tree.find(f".//body[@name='{hand_name}']")
    for body in tree.iter("body"):
        body.set("name", side + "/" + body.get("name"))
        body.set("gravcomp", "1")
        for site in body.findall("site"):
            if site.get("name"):
                site.set("name", side + "/" + site.get("name"))
        for camera in body.findall("camera"):
            body.remove(camera)
        for geom in body.findall("geom"):
            if geom.get("name"):
                geom.set("name", side + "/" + geom.get("name"))
            for attr in ["mesh", "material"]:
                if geom.get(attr):
                    geom.set(attr, kind + "/" + geom.get(attr))
            if geom.get("contype") != "0" and not native:
                geom.attrib.update(rgba="0 0 0 0", group="3")
        for j in body.findall("joint"):
            idx = len(names)
            names.append(side + "/" + j.get("name"))
            j.attrib.update(name=names[-1], armature=".02", damping="1.5")
            strong = idx < (4 if kind in ("franka", "iiwa") else 3)
            limit = limits[idx]
            motor(root, j, 3600 if strong else 1050, 150 if strong else 27, limit)
    if native:
        if kind == "aloha":
            home = [2.10, -0.17, 0.38, 0, 1.36, 0]
            shoulder = "shoulder_link"
            eye = [0, -0.082, 0.009]
        else:
            home = [2.32, 1.73, -0.86, 0, 0.79, 0]
            shoulder = "link1"
            eye = [0, -0.055, 0.055]
        add(root.find("contact"), "exclude", body1=side + "/base_link", body2=side + "/" + shoulder)
        fingers = attach(root, hand, side, kind)
        if kind == "aloha":
            hand.set("gravcomp", "0")
        center = np.fromstring(hand.find(f"site[@name='{side}/tcp']").get("pos"), sep=" ")
        view(hand, side + "/wrist", eye, center, 74, up=[0, -1, 0])
        return Chain(kind, names, home, fingers, base, sign)
    if kind in ("ur5e", "iiwa"):
        shoulder = "link1" if kind == "iiwa" else "shoulder_link"
        add(root.find("contact"), "exclude", body1=side + "/base", body2=side + "/" + shoulder)
    home = {
        "franka": [1.35, -0.76, 0, -2.38, 0, 1.62, 0.7854],
        "ur5e": [1.35, -2.1, 2.27, -1.74, -1.57, 0],
        "iiwa": [1.07, 0.15, 0, -1.45, 0, 1.54, 0],
    }[kind]
    if kind == "iiwa":
        fingers = build_hand(root, side, hand)
    else:
        fingers = attach(root, hand, side, kind)
    return Chain(kind, names, home, fingers, base, sign)


def so101_joints(model):
    """Visit the SO-101 links in the same base-first order for assembly and controls."""
    ready = {model["root"]}
    pending = model["joints"].copy()
    while pending:
        item = next(j for j in pending if j["parent"] in ready)
        pending.remove(item)
        ready.add(item["child"])
        yield item


def so101(root, side, mount, base, sign):
    folder = ASSETS / "so101"
    model = json.loads((folder / "model.json").read_text())
    urdf = ET.parse(folder / "so101_new_calib.urdf")
    asset = root.find("asset")
    if not any(m.get("name").startswith("so101/") for m in asset.findall("mesh")):
        for path in sorted((folder / "assets").glob("*.stl")):
            add(asset, "mesh", name="so101/" + path.stem, file=path)
    names = []
    bodies = {model["root"]: add(mount, "body", name=side + "/base_link")}
    # Preserve the CAD frames, including the non-parallel moving jaw.
    for item in so101_joints(model):
        link = item["child"]
        b = add(
            bodies[item["parent"]],
            "body",
            name=side + "/" + link,
            pos=item["xyz"],
            quat=orient(item["rpy"]),
            gravcomp=1,
        )
        bodies[link] = b
        add(root.find("contact"), "exclude", body1=side + "/" + item["parent"], body2=side + "/" + link)
        if item["type"] == "fixed":
            continue
        name = side + "/" + item["name"]
        if item["name"] == "gripper":
            fingers = [name]
            continue
        j = add(
            b,
            "joint",
            name=name,
            axis=item["axis"],
            range=item["limits"],
            armature=0.0005,
            damping=0.05,
        )
        names.append(name)
        motor(root, j, 65, 1.6, STS3215_STALL_NM)
    for link in model["links"]:
        name = link["name"]
        b = bodies[name]
        if name in ("gripper_link", "moving_jaw_so101_v1_link"):
            b.set("gravcomp", "0")
            continue
        inert = urdf.find(f"link[@name='{name}']/inertial")
        if inert is not None and name != "gripper_frame_link":
            tensor = inert.find("inertia")
            add(
                b,
                "inertial",
                mass=inert.find("mass").get("value"),
                pos=inert.find("origin").get("xyz"),
                fullinertia=" ".join(tensor.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")),
            )
        for item in link["visuals"]:
            mesh = Path(item["mesh"]).stem
            color = item.get("color", [0.25, 0.27, 0.31, 1])
            if color[:3] == [1, 0.82, 0.12]:
                color = [0.93, 0.66, 0.21, 1] if sign > 0 else [0.11, 0.48, 0.59, 1]
            pose = dict(type="mesh", pos=item["xyz"], quat=orient(item["rpy"]))
            add(b, "geom", mesh="so101/" + mesh, rgba=color, **pose, **VISUAL)
            add(b, "geom", mesh="so101/" + mesh, **pose, **HIDDEN)
    so101_tool(root, side, bodies["gripper_link"], bodies["moving_jaw_so101_v1_link"])
    for part, link, p in [
        ("pad0", "gripper_link", [-0.0079, -0.000218121, -0.0965]),
        ("pad1", "moving_jaw_so101_v1_link", [-0.0123, -0.0731, 0.0189]),
        ("tcp", "gripper_frame_link", [0, 0, 0]),
    ]:
        add(bodies[link], "site", name=side + "/" + part, pos=p, size=0.0004, rgba="0 0 0 0")
    view(
        bodies["gripper_link"],
        side + "/wrist",
        [0, 0.055, -0.015],
        [-0.006, 0, -0.105],
        75,
        up=[0, 1, 0],
    )
    home = np.deg2rad([96, -95, 85, -65, 79]).tolist()
    return Chain("so101", names, home, fingers, base, sign)
