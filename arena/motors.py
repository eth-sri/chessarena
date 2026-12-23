"""Arm torque limits and motor fits."""

from .mjcf import add

# Effective tracking times in ms, fitted to recorded motions of the real arms.
# These include controller and logging effects. They are not motor time constants.
TRACKING_MS = {
    "franka": (15.6045, 15.6110, 15.5590, 15.6151, 15.6139, 15.5434, 15.5816),
    # PiPER commands arrive at 20 Hz and are held until the next one.
    "piper": (28.4891, 34.3148, 29.2810, 28.5369, 34.2223, 29.6892),
    "ur5e": (0.5051, 0.5330, 0.6008, 0.4768, 0.6378, 0.5179),
    "iiwa": (2.8014, 2.8348, 2.7952, 2.7435, 2.4896, 2.6496, 2.6146),
}

# Stürz, Affolter and Smith (2017), Table 3, iiwa 14 R820. Joint viscous
# coefficient (N m s/rad) and Coulomb friction (N m).
IIWA_VISCOUS = (0.24150, 0.37328, 0.11025, 0.10000, 0.10000, 0.12484, 0.10000)
IIWA_COULOMB = (0.31909, 0.18130, 0.07302, 0.17671, 0.03463, 0.13391, 0.08710)


def tracking_servo(root, joint, motor, lag_ms):
    """Match constant-speed following error, preserving damping and total torque limits."""
    kp, kv = float(motor.get("kp")), float(motor.get("kv"))
    damping = kv + float(joint.get("damping"))
    # The 10 ms endpoint target is held for 10/h solver steps of h ms. The
    # pre-step position errors include 10, 10 - h, ... h ms of ramp travel,
    # an average lead of 5 + h/2: 6 ms at 2 ms steps and 5.25 ms at 0.5 ms.
    step_ms = float(root.find("option").get("timestep")) * 1000
    lag = (lag_ms + 5 + step_ms / 2) / 1000
    if damping / kp <= lag:
        motor.set("kp", str(damping / lag))
        return
    # For the faster arms introduce velocity feedforward. Both actuators
    # share the original joint torque cap and their damping still sums to kv.
    feed = damping - kp * lag
    if not 0 < feed < kv:
        raise ValueError("Incompatible tracking fit")
    motor.set("kv", str(kv - feed))
    joint.set("actuatorfrcrange", motor.attrib.pop("forcerange"))
    name = joint.get("name")
    add(root.find("actuator"), "velocity", name=name + "/rate", joint=name, kv=feed)


# MuJoCo Menagerie 526cc497b7, aloha/aloha.xml, vx300s. The arena carries
# the upstream license under arena/assets/aloha. Columns are position gain,
# damping, reflected inertia and friction loss (SI). The torque caps come from
# the physical servos in ARM_TORQUE_NM, not from the published model.
ALOHA = {
    "waist": (43, 5.76, 0, 0),
    "shoulder": (265, 20, 0.395, 2.0),
    "elbow": (227, 18.49, 0.383, 1.15),
    "forearm_roll": (78, 6.78, 0.14, 0),
    "wrist_angle": (37, 6.28, 0.008, 0),
    "wrist_rotate": (10.4, 1.2, 0, 0),
}

# Symmetric arm limits in Nm, base to flange.
# Panda, UR5e and iiwa use published maxima. SO-101 has its own servo builder.
ARM_TORQUE_NM = {
    "franka": (87, 87, 87, 87, 12, 12, 12),
    "ur5e": (150, 150, 150, 28, 28, 28),
    "iiwa": (320, 320, 176, 176, 110, 40, 40),
    # ViperX 300 S servos at 12 V stall: XM540-W270 (10.6) on the waist, forearm
    # roll and wrist angle, two of them on the shoulder and elbow, and an
    # XM430-W350 (4.1) on the wrist rotation.
    "aloha": (10.6, 21.2, 21.2, 10.6, 10.6, 4.1),
    # AgileX V188, S-V1.8-8. One firmware's feedforward command range (16*c),
    # used as a cap in the absence of measured shaft torque curves.
    "piper": (16, 16, 16, 13.012, 13.012, 13.012),
}

# Common bound on the commanded joint ramp, and the published maxima that are
# lower. Franka: FCI joint velocity limits. KUKA: LBR iiwa 14 R820 data sheet
# (85, 85, 100, 75, 130, 135 and 135 degrees per second).
REFERENCE_SPEED_RAD_S = 2.4
ARM_SPEED_RAD_S = {
    "franka": (2.175, 2.175, 2.175, 2.175, 2.4, 2.4, 2.4),
    "iiwa": (1.4835, 1.4835, 1.7453, 1.3090, 2.2689, 2.3562, 2.3562),
}
# Franka Control Interface, Franka Emika Robot (FER) joint-space limits.
PANDA_ACCEL_RAD_S2 = (15, 7.5, 10, 12.5, 15, 20, 20)


def tool_load(root, side, body):
    """A fixed tool load in the flange frame. No knowledge of the piece or finger poses."""
    # Arm locates this site at the mounted tool centre after compilation.
    # A world-referenced site transmits the vertical force to the
    # proximal drives only. The arm torque limits include this contribution.
    mount = root.find(f".//body[@name='{side}/{body}']")
    kwargs = dict(size=0.001, rgba=[0, 0, 0, 0])
    reference, load = side + "/vertical", side + "/load"
    add(root.find("worldbody"), "site", name=reference, **kwargs)
    add(mount, "site", name=load, **kwargs)
    add(
        root.find("actuator"), "motor", name=load, site=load, refsite=reference, gear=[0, 0, 1, 0, 0, 0]
    )


def configure_arm(root, side, chain):
    """Fit the motors of one seat, then limit the combined drive on each arm joint."""
    if chain.kind == "iiwa":
        tool_load(root, side, "rh_forearm")
    fit_motors(root, chain)
    for name in chain.names:
        # Weight compensation shares the torque limit with the position drive.
        joint = root.find(f".//worldbody//joint[@name='{name}']")
        joint.set("actuatorgravcomp", "true")
        if "actuatorfrcrange" not in joint.attrib:
            motor = root.find(f"actuator/*[@name='{name}']")
            joint.set("actuatorfrcrange", motor.attrib.pop("forcerange"))
    tool = {"aloha": "gripper_base", "so101": "gripper_link"}.get(chain.kind)
    if tool:
        tool_load(root, side, tool)


def fit_motors(root, chain):
    kind = chain.kind
    for i, name in enumerate(chain.names):
        joint = root.find(f".//worldbody//joint[@name='{name}']")
        motor = root.find(f"actuator/position[@name='{name}']")
        if kind == "iiwa":
            joint.attrib.update(damping=str(IIWA_VISCOUS[i]), frictionloss=str(IIWA_COULOMB[i]))
        if kind in TRACKING_MS:
            tracking_servo(root, joint, motor, TRACKING_MS[kind][i])
            continue
        del motor.attrib["kv"]
        if kind == "aloha":
            # The arm builder has already capped the drive at the servo torque.
            kp, damp, inertia, loss = ALOHA[name.split("/")[1]]
            joint.attrib.update(damping=str(damp), armature=str(inertia), frictionloss=str(loss))
            motor.set("kp", str(kp))
        else:
            # STS3215 bench fit proposed in google-deepmind/mujoco_menagerie#368.
            joint.attrib.update(damping="1.5616", frictionloss=".1905", armature=".02392")
            motor.tag = "pid"
            # Keep the identified gain, damping and reference slew. The 12 V
            # servo's stall rating in the arm builder bounds blocked output.
            motor.attrib.update(input="pos", kp="21.61", slewmax="2.871")
