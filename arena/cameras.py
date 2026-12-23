"""Body-mounted RGB cameras. All lengths are metres, including the optical offsets."""

import math
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .grippers import SOURCE
from .mjcf import ASSETS, add, view, visual

# Mount heights above the playing surface. The scaled SO-101 rooms have
# a lower ceiling. Keep the lens above the reach of both fully extended tools.
HEIGHT = {"so101": 0.68, "aloha": 1.06, "piper": 1.19, "franka": 1.52, "ur5e": 1.66, "iiwa": 1.675}
# Attachment points on the rigid hand shell in the existing wrist-view
# coordinate systems (mm). Converted to the optical frame when mounting.
ANCHOR_MM = {
    "franka": (0, 17, 28),
    "ur5e": (0, 37, 19),
    "so101": (0, 23.5, -17),
    "piper": (0, -28, 30),
    "iiwa": (40.5, 10, 12),
}
GRAPHITE = (0.075, 0.088, 0.105)
ALUMINIUM = (0.32, 0.36, 0.40)
GLASS = (0.055, 0.14, 0.19)


def _quat(axes):
    return Rotation.from_matrix(axes).as_quat(scalar_first=True)


def _axes(camera):
    x, y = np.fromstring(camera.get("xyaxes"), sep=" ").reshape(2, 3)
    return np.column_stack((x, y, np.cross(x, y)))


def _part(parent, name, pos, size, colour, axes=None):
    """One visible primitive and its exact contact surface."""
    return add(
        parent,
        "geom",
        name=name,
        type="box" if len(size) == 3 else "cylinder",
        pos=pos,
        size=size,
        quat=_quat(axes) if axes is not None else [1, 0, 0, 0],
        rgba=(*colour, 1),
        contype=1,
        conaffinity=1,
        group=0,
        solref=".004 1",
        solimp=".98 .999 .0005",
    )


def _payload(body, parts):
    """Combine the module and printed support inertias about their shared COM."""
    total = sum(mass for mass, *_ in parts)
    center = sum(mass * pos for mass, pos, *_ in parts) / total
    tensor = np.zeros((3, 3))
    for mass, pos, half, axes in parts:
        delta = pos - center
        # Solid cuboids, rotated before applying the parallel-axis theorem.
        covariance = axes @ np.diag(half**2 / 3) @ axes.T + np.outer(delta, delta)
        tensor += mass * (np.trace(covariance) * np.eye(3) - covariance)
    add(
        body,
        "inertial",
        mass=total,
        pos=center,
        fullinertia=tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
    )


def wrist(world, side, kind):
    """Install a module around the optical frame, rigidly fixed to the tool."""
    name = side + "/wrist"
    parent = world.find(f".//body/camera[@name='{name}']/..")
    camera = parent.find(f"camera[@name='{name}']")
    parent.remove(camera)
    if kind == "aloha":
        # The original D405 and bracket, including their inertia, are already
        # in the imported wrist. Restore its original RGB extrinsics and VFOV.
        ref = ET.parse(ASSETS / SOURCE[kind]).find(".//camera[@name='wrist_cam_left']")
        focal = float(ref.get("focal").split()[1])
        height = float(ref.get("sensorsize").split()[1])
        add(
            parent,
            "camera",
            name=name,
            pos=ref.get("pos"),
            euler=ref.get("euler"),
            fovy=math.degrees(2 * math.atan(height / (2 * focal))),
        )
        return

    eye = np.fromstring(camera.get("pos"), sep=" ")
    axes = _axes(camera)
    if kind == "franka":
        # Raise the board-side lens and bring it closer to the hand.
        # At the original offset the king occluded the entire pawn on e2.
        eye = np.array([0, 0.054, 0.024])
        back = eye - [0, 0, 0.103]
        back /= np.linalg.norm(back)
        axes = np.column_stack((axes[:, 0], np.cross(back, axes[:, 0]), back))
    anchor = axes.T @ (np.array(ANCHOR_MM[kind]) / 1000 - eye)
    # Attach to the actual rigid link, not the massless TCP or the flange
    # behind the Robotiq. Preserve the camera transform in the old frame.
    if kind == "franka":
        basis = Rotation.from_quat(np.fromstring(parent.get("quat"), sep=" "), scalar_first=True)
        eye, axes = basis.apply(eye), basis.as_matrix() @ axes
        parent = world.find(f".//body[@name='{side}/hand']")
    elif kind == "ur5e":
        parent = parent.find(f"body[@name='{side}/robotiq_base']")
        basis = Rotation.from_quat(np.fromstring(parent.get("quat"), sep=" "), scalar_first=True).inv()
        eye = basis.apply(eye - np.fromstring(parent.get("pos"), sep=" "))
        axes = basis.as_matrix() @ axes

    # Camera Module 3 Wide. Optical centre on the front face, looking down
    # local -Z. Keep the space around the projecting lens physically empty.
    tag = side + "/camera"
    body = add(parent, "body", name=tag, pos=eye, quat=_quat(axes), childclass="main")
    add(body, "camera", name=name, fovy=67)
    _part(body, tag + "/pcb", [0, 0, 0.0102], [0.0125, 0.012, 0.0008], (0.06, 0.26, 0.18))
    _part(body, tag + "/sensor", [0, 0, 0.0064], [0.0054, 0.0054, 0.003], GRAPHITE)
    _part(body, tag + "/lens", [0, 0, 0.0017], [0.002875, 0.0017], GRAPHITE)
    visual(body, "cylinder", [0, 0, 0.00004], [0.00235, 0.00005], GLASS)
    # The rear plate carries the connector and short ribbon strain relief.
    plate = np.array([0, 0, 0.0124])
    size = np.array([0.0125, 0.012, 0.0014])
    _part(body, tag + "/plate", plate, size, GRAPHITE)
    root = plate.copy()
    root[:2] = anchor[:2] * (0.011 / max(abs(anchor[:2])))
    z = anchor - root
    length = np.linalg.norm(z)
    z /= length
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    rotation = np.column_stack((x, np.cross(z, x), z))
    half = np.array([0.004, 0.002, length / 2])
    center = (root + anchor) / 2
    _part(body, tag + "/bracket", center, half, ALUMINIUM, rotation)
    # Published 4 g camera. Estimate the separate bracket as solid polymer.
    density = 1200
    _payload(
        body,
        [
            (0.004, np.array([0, 0, 0.0062]), np.array([0.0125, 0.012, 0.0062]), np.eye(3)),
            (density * 8 * np.prod(size), plate, size, np.eye(3)),
            (density * 8 * np.prod(half), center, half, rotation),
        ],
    )


def _fixed(world, name, eye, target, up, fovy, ceiling):
    """Cased camera on a ceiling drop or a rigid tabletop post."""
    view(world, name, eye, target, fovy, up=up)
    axes = _axes(world.find(f"camera[@name='{name}']"))
    tag = "rig/" + name
    eye = np.asarray(eye)
    back = axes[:, 2]
    _part(world, tag + "/lens", eye + 0.002 * back, [0.0055, 0.002], GLASS, axes)
    _part(world, tag + "/case", eye + 0.013 * back, [0.016, 0.016, 0.009], GRAPHITE, axes)
    pivot = eye + 0.025 * back
    _part(world, tag + "/joint", pivot, [0.006] * 3, ALUMINIUM)
    if ceiling:
        endpoint = ceiling
        plate = ceiling - 0.002
    else:
        endpoint = -0.009
        plate = endpoint + 0.002
    x, y, z = pivot
    _part(
        world,
        tag + "/post",
        [x, y, (endpoint + z) / 2],
        [0.005, 0.005, abs(endpoint - z) / 2],
        GRAPHITE,
    )
    _part(world, tag + "/foot", [x, y, plate], [0.018, 0.018, 0.002], ALUMINIUM)


def fixed(world, setup):
    """Preserve framing at the board centre using a crop of the fixed camera."""
    height = HEIGHT[setup.white]
    ceiling = 1.72 if setup.white != "so101" else 1.72 * 0.59 - 0.082
    pitch = setup.pitch
    corner = setup.cameras == "corner"
    original_height = (16 if corner else 14.5) * pitch
    half_angle = math.radians(20 if corner else 19.5)
    # Retain at least 640 lines of a 2592-line, 41 degree standard module.
    fovy = max(10.6, math.degrees(2 * math.atan(original_height / height * math.tan(half_angle))))
    if not corner:
        _fixed(world, "white/board", [0, 0, height], [0, 0, 0], [0, 1, 0], fovy, ceiling)
    for side, sign in (("white", 1), ("black", -1)):
        if corner:
            eye = [sign * height * 6 / 16, -sign * height * 3 / 16, height]
            _fixed(world, side + "/board", eye, [0, 0, 0], [0, sign, 0], fovy, ceiling)
        if setup.cameras == "stereo":
            # Keep the posts off the playing and capture areas. The wide
            # side modules look inwards across the table from opposite edges.
            eye = [-sign * 0.48, -sign * 0.31, 0.34]
            _fixed(world, side + "/side", eye, [0, 0, 0.02], [0, 0, 1], 55, None)
