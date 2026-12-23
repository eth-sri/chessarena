"""Public robot specifications, independent of the table, cameras and match state."""

import json
import math
from functools import lru_cache

import mujoco as mj

from .arms import so101_joints
from .grippers import GRIP_SPEED_MM_S, MAX_GAP_MM
from .mjcf import ASSETS
from .motors import ARM_SPEED_RAD_S, REFERENCE_SPEED_RAD_S

MODELS = {
    "franka": ("Franka Emika Panda", "a Franka Hand with parallel jaws"),
    "ur5e": ("Universal Robots UR5e", "a Robotiq 2F-85 with linked fingers"),
    "so101": ("TheRobotStudio SO-101", "an STS3215 gripper with one fixed and one hinged jaw"),
    "aloha": ("ALOHA 2 ViperX 300 S follower", "a parallel gripper with coupled fingers"),
    "piper": ("AgileX PiPER", "a PiPER parallel gripper"),
    "iiwa": ("KUKA LBR iiwa 14 R820", "a Shadow Dexterous Hand E3M5 with five fingers"),
}

SHADOW_HAND_REFERENCE = """#### Shadow Hand reference

`rotation_matrix` tracks the forearm. Bending the wrist changes the palm’s orientation relative to
the forearm. The directions below describe positive joint motion from neutral.

- **Wrist.** WRJ2 bends the hand toward the thumb side. WRJ1 bends it toward the palm side.
- **Thumb.** THJ5 twists the thumb at its base. THJ4 and THJ3 bend it toward the palm side.
  THJ2 and THJ1 bend it across the palm.
- **Fingers.** FF is the index finger, MF the middle, RF the ring and LF the little finger.
  J4 moves FF and MF toward the little finger and RF and LF toward the thumb. J3 bends the
  knuckle. LFJ5 cups the palm.
- **Tendons.** On each finger except the thumb, J0 controls the combined bend of J2 and J1.
  One joint can keep bending when the other is blocked.

**Fingertips.** The thumb and index reference points move with the last segment of each finger.
`move()` targets their midpoint and `xyz_mm` reports its measured position. `gap_mm` measures
the distance between those points. The space between the finger surfaces can differ, so this
reading alone cannot confirm contact.

**Wrist camera.** The camera is fixed to the palm on the thumb side and looks diagonally across
the hand toward the fingers. It moves with the wrist and stays still when only the thumb moves."""


def arm_joints(kind):
    """Read the same angular ranges as the arm builder, without compiling a scene."""
    if kind == "so101":
        model = json.loads((ASSETS / kind / "model.json").read_text())
        for joint in so101_joints(model):
            if joint["type"] != "fixed" and joint["name"] != "gripper":
                yield joint["name"], joint["limits"]
    else:
        spec = mj.MjSpec.from_file(str(ASSETS / kind / "robot.xml"))
        for joint in spec.joints:
            yield joint.name, joint.range.tolist()


@lru_cache
def robot_instructions(kind):
    model, tool = MODELS[kind]
    joints = list(arm_joints(kind))
    speeds = list(ARM_SPEED_RAD_S.get(kind, [REFERENCE_SPEED_RAD_S] * len(joints)))
    description = f"Your {model} has {len(joints)} arm joints and {tool}."
    if kind == "iiwa":
        hand = mj.MjSpec.from_file(str(ASSETS / "shadow_hand/right_hand.xml"))
        for motor in hand.actuators:
            joints.append((motor.name.removeprefix("rh_A_"), motor.ctrlrange.tolist()))
            speeds.append(REFERENCE_SPEED_RAD_S)
        description += (
            " The 20 hand controls follow the arm. Each J0 value is the sum of that finger's "
            "last two joint angles. The same convention applies to their velocities."
        )
    else:
        description += f" The grip command accepts 0 to {MAX_GAP_MM[kind]} mm."
        if kind in GRIP_SPEED_MM_S:
            description += f" The maximum commanded gap speed is {GRIP_SPEED_MM_S[kind]} mm/s."
        else:
            description += " The controller applies no separate gap speed limit."
    lines = [
        description,
        "",
        "Both joints() and state() use this order. Speeds limit the commanded motion.",
        "",
        "| # | Joint | Min (deg) | Max (deg) | Max speed (deg/s) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for i, ((name, limits), speed) in enumerate(zip(joints, speeds, strict=True), 1):
        # Round inwards so copying a displayed endpoint into joints() always works.
        lo, hi = map(math.degrees, limits)
        lo, hi = math.ceil(lo * 1000) / 1000, math.floor(hi * 1000) / 1000
        lines.append(f"| {i} | {name} | {lo:g} | {hi:g} | {math.degrees(speed):.3f} |")
    if kind == "iiwa":
        lines.extend(["", SHADOW_HAND_REFERENCE])
    return "\n".join(lines)
