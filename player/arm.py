"""Control your own robot from Python in the offline player workspace.

Each function makes one blocking call on your turn clock. Motion acceptance
does not guarantee arrival. Use state() or observe() to inspect the result.
"""

import base64
import io
import json

from mcp_stdio import arm_request as _request
from PIL import Image

__all__ = ["ArmError", "observe", "state", "move", "joints", "grip", "finish"]


class ArmError(RuntimeError):
    """The arena rejected the command or the connection ended before a reply."""


def _native(value):
    # NumPy arrays and scalars, including individual targets in a partial joint list.
    if isinstance(value, (list, tuple)):
        return [_native(item) for item in value]
    return value.tolist() if hasattr(value, "tolist") else value


def _call(name, **arguments):
    args = {key: _native(value) for key, value in arguments.items()}
    try:
        reply = _request(name, args)
    except (OSError, json.JSONDecodeError) as exc:
        # A lost reply does not mean the motion failed. Never replay a command.
        raise ArmError(f"No reply to {name}()") from exc
    if "error" in reply:
        raise ArmError(f"{name}() failed. {reply['error']}")
    return reply


def observe(camera):
    """Return an RGB Pillow image with the clock from 'board', 'wrist' or optional 'side'."""
    data = base64.b64decode(_call("observe", camera=camera)["image"])
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


def state():
    """Return joints_deg, joint_velocities_deg_s, gap_mm, xyz_mm and rotation_matrix as a dict."""
    return _call("state")


def move(x_mm, y_mm, z_mm, yaw_deg=0, seconds=1, pitch_deg=0):
    """Target the local pad or fingertip midpoint. Pitch is hand-only.

    Returns accepted, measured xyz_mm, error_mm (measured minus requested)
    and distance_error_mm at the end of the command.
    """
    return _call(
        "move", x_mm=x_mm, y_mm=y_mm, z_mm=z_mm, yaw_deg=yaw_deg, seconds=seconds, pitch_deg=pitch_deg
    )


def joints(angles_deg, seconds=1):
    """Set targets in the prompt's joint order. Use None to leave a target unchanged."""
    return _call("joints", angles_deg=angles_deg, seconds=seconds)


def grip(gap_mm, seconds=0.35):
    """Request a jaw opening in millimetres. On the five-finger hand use joints() instead."""
    return _call("grip", gap_mm=gap_mm, seconds=seconds)


def finish(promotion):
    """Select 'q', 'r', 'b' or 'n' for a promotion during play. The turn stays open."""
    return _call("finish", promotion=promotion)
