"""Servo commands are the only way to affect pieces. IK runs on a scratch state."""

import io
import math
import os
import time
from contextlib import contextmanager

import chess
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .grippers import MAX_GAP_MM, JawDrive, Overload, grip_ramp_seconds, parallel_control
from .hand import joint_transmission
from .lighting import Daylight, soften_key
from .mjcf import ASSETS
from .motors import ARM_SPEED_RAD_S, PANDA_ACCEL_RAD_S2, REFERENCE_SPEED_RAD_S
from .pieces import dimensions
from .rules import MAX_OVERHANG_MM, SIDES, Pose, center
from .scene import build
from .self_collision import SOLVE_CLEARANCE, SelfCollision

SETTLE_MIN_S = 0.5
SETTLE_MAX_S = 10.0
SETTLE_WINDOW_S = 0.2
SETTLE_SAMPLE_S = 0.05


class ClockExpired(Exception):
    pass


class ToolDisconnected(Exception):
    """The sender went away before its arm command finished."""


class SeatLost(Exception):
    """A player's own workspace container vanished while the engine stayed healthy."""


def select_software_display():
    """Select llvmpipe before EGL tries to force software on a hardware device."""
    if (
        os.environ.get("MUJOCO_GL") != "egl"
        or os.environ.get("LIBGL_ALWAYS_SOFTWARE", "").lower() not in ("1", "true", "yes")
        or "MUJOCO_EGL_DEVICE_ID" in os.environ
    ):
        return
    from mujoco import egl
    from OpenGL.EGL.EXT.device_query import eglQueryDeviceStringEXT

    # Use the same numbering as the pinned MuJoCo context on mixed GPU hosts.
    devices = egl.EGL.eglQueryDevicesEXT()
    ordered = egl._ordered_egl_devices(
        devices,
        egl._get_cuda_to_egl_device_map(devices),
        egl._parse_cuda_device_ids(os.environ.get("CUDA_VISIBLE_DEVICES")),
    )
    for index, device in enumerate(ordered):
        extensions = eglQueryDeviceStringEXT(device, egl.EGL.EGL_EXTENSIONS) or b""
        if b"EGL_MESA_device_software" in extensions.split():
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
            return


class CommandRejected(ValueError):
    """Only the explicitly constructed player message may cross the seat boundary."""

    def __init__(self, public, detail=None):
        super().__init__(detail or public)
        self.public = public


def bounded(value, lo, hi, field, *, workspace=False):
    if type(value) not in (float, int) or not lo <= value <= hi:
        if workspace:
            public = f"Target outside the workspace. Check {field} relative to the arm mount."
        else:
            # Round inward, just like the joint table in the player's prompt.
            low, high = math.ceil(lo * 1000) / 1000, math.floor(hi * 1000) / 1000
            public = f"{field} must be a finite number between {low:g} and {high:g}."
        raise CommandRejected(
            public, f"{field}: Expected a finite number in [{lo}, {hi}], got {value!r}"
        )
    return float(value)


def duration(seconds):
    if type(seconds) not in (float, int) or seconds < 0.08 or not math.isfinite(seconds):
        raise CommandRejected("seconds must be a finite number of at least 0.08.")
    return float(seconds)


def panda_curve(path):
    # Keep the smoothstep timing of the original waypoints. Match slopes at
    # interior knots, and enter and leave each hold with zero velocity.
    u = np.linspace(0, 1, len(path))
    t = 0.5 - np.sin(np.arcsin(1 - 2 * u) / 3)
    t[0], t[-1] = 0, 1
    slopes = PchipInterpolator(t, path).derivative()(t)
    slopes[[0, -1]] = 0
    return CubicHermiteSpline(t, path, slopes)


def panda_ramp(path, seconds):
    """Join the IK knots without overshoot, then time-scale the complete joint reference."""
    curve = panda_curve(path)
    t = curve.x
    slopes = curve(t, 1)

    # Each cubic's velocity peaks at a knot or a zero of acceleration.
    # Bounding both ends of each linear acceleration also covers the
    # one-sided limits at knots and bounds the 10 ms second differences.
    a, b, c, _ = curve.c
    h = np.diff(t)[:, None]
    x = np.clip(np.divide(-b, 3 * a, out=np.zeros_like(b), where=a != 0), 0, h)
    v = np.maximum(abs(slopes).max(axis=0), abs((3 * a * x + 2 * b) * x + c).max(axis=0))
    acc = np.maximum(abs(2 * b), abs(6 * a * h + 2 * b)).max(axis=0)
    return curve, max(
        seconds, max(v / ARM_SPEED_RAD_S["franka"]), math.sqrt(max(acc / PANDA_ACCEL_RAD_S2))
    )


class Arm:
    def __init__(self, world, side, chain):
        self.world, self.side, self.chain = world, side, chain
        m = world.model
        self.q = np.array([m.joint(n).qposadr[0] for n in chain.names])
        self.a = np.array([m.actuator(n).id for n in chain.names])
        self.collision = SelfCollision(m, side, m.actuator_trnid[self.a, 0])
        rate = np.array([mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, n + "/rate") for n in chain.names])
        self.rate_joints = np.flatnonzero(rate >= 0)
        self.rate = rate[self.rate_joints]
        self.f = np.array([m.actuator(n).id for n in chain.fingers], dtype=int)
        self.load = mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, side + "/load")
        self.limits = m.actuator_ctrlrange[self.a]
        self.sites = [m.site(side + "/" + n).id for n in ("pad0", "pad1", "tcp")]
        self.scratch = mj.MjData(m)
        if self.load >= 0:
            # Compute a fixed feedforward moment for the mounted tool and camera.
            # The scratch state is the authored rest pose, independent of gameplay.
            mj.mj_kinematics(m, self.scratch)
            mj.mj_comPos(m, self.scratch)
            site = m.site(side + "/load")
            self.tool_body = m.site_bodyid[site.id]
            tool = self.scratch.body(self.tool_body)
            site.pos[:] = tool.xmat.reshape(3, 3).T @ (tool.subtree_com - tool.xpos)
            # MuJoCo compiled the placeholder at its parent origin.
            m.site_sameframe[site.id] = mj.mjtSameFrame.mjSAMEFRAME_NONE

        self.small = chain.kind == "so101"
        self.hand = chain.kind == "iiwa"
        self.home = np.array(chain.neutral)
        if self.small:
            self.rest = [0.12]
        elif self.hand or chain.kind == "ur5e":
            self.rest = [0.0] * len(self.f)
        else:
            self.rest = [parallel_control(chain.kind, 0.028)]
        # Reference ramps never ask a joint for more than its published speed.
        # The ratio is exactly one for arms that keep the common bound.
        speed = ARM_SPEED_RAD_S.get(chain.kind, (REFERENCE_SPEED_RAD_S,) * len(self.a))
        self.slowdown = REFERENCE_SPEED_RAD_S / np.array(speed)
        # The Shadow Hand has 24 joints but only 20 actuator targets.
        self.joint_ids = np.array([i for i in range(m.njnt) if m.joint(i).name.startswith(side + "/")])
        self.jq = m.jnt_qposadr[self.joint_ids]
        self.jv = m.jnt_dofadr[self.joint_ids]
        self.park_q = m.qpos0[self.jq].copy()
        # Only directly driven joints have one target per joint. The
        # tendon-driven joints park in their authored straight rest pose.
        motors = np.r_[self.a, self.f]
        # Read back exactly the coordinates accepted by joints(). A jaw
        # controlled by grip() is measured separately at the pads.
        self.joint_readout = joint_transmission(m, self.joint_ids, motors if self.hand else self.a)
        direct = motors[m.actuator_trntype[motors] == mj.mjtTrn.mjTRN_JOINT]
        home_ctrl = np.zeros(m.nu)
        home_ctrl[self.a], home_ctrl[self.f] = self.home, self.rest
        self.park_q[np.searchsorted(self.joint_ids, m.actuator_trnid[direct, 0])] = home_ctrl[direct]
        if chain.kind in ("franka", "aloha", "piper"):
            # One servo, two slides. PiPER encodes the second slide with
            # opposite sign. The Robotiq linkage parks at its authored qpos0.
            q = 0.022 if chain.kind == "aloha" else 0.014
            self.park_q[-2:] = [q, -q if chain.kind == "piper" else q]
        self.park()

    def park(self):
        """Only used for initial poses and turn-boundary arm reset. Never writes a piece."""
        d, m = self.world.data, self.world.model
        d.qpos[self.jq] = self.park_q
        d.qvel[self.jv] = 0
        d.ctrl[self.a] = self.home
        d.ctrl[self.rate] = 0
        d.ctrl[self.f] = self.rest
        if self.load >= 0:
            # The configured tool mass is constant. Finger articulation and
            # grasping a piece do not update this gravity feedforward term.
            d.ctrl[self.load] = -m.opt.gravity[2] * m.body_subtreemass[self.tool_body]
        # A rate-limited position servo also has an internal target. Reset it
        # at each handoff so it cannot pull the parked arm back into play.
        if m.na:
            adr = m.actuator_actadr[self.a]
            d.act[adr[adr >= 0]] = self.home[adr >= 0]
        mj.mj_forward(m, d)

    def is_parked(self):
        d = self.world.data
        return bool(
            np.array_equal(d.qpos[self.jq], self.park_q)
            and np.array_equal(d.ctrl[self.a], self.home)
            and not d.ctrl[self.rate].any()
            and np.array_equal(d.ctrl[self.f], self.rest)
            and not d.qvel[self.jv].any()
        )

    def state(self):
        """Host diagnostics in world coordinates. Never sent to a player."""
        d = self.world.data
        left, right, tcp = d.site_xpos[self.sites]
        gap = right - left
        return dict(
            arm=self.chain.kind,
            side=self.side,
            xyz_mm=((left + right) * 500).round(3).tolist(),
            gap_mm=round(np.linalg.norm(gap) * 1000, 3),
            gap_axis_deg=round(math.degrees(math.atan2(gap[1], gap[0])) % 180, 2),
            pad_centers_mm=(d.site_xpos[self.sites[:2]] * 1000).round(3).tolist(),
            tip_direction=d.site_xmat[self.sites[2]].reshape(3, 3)[:, 2].round(4).tolist(),
            joints_deg=np.rad2deg(d.qpos[self.q]).round(3).tolist(),
            limits_deg=np.rad2deg(self.limits).round(4).tolist(),
            sim_seconds=round(d.time, 3),
        )

    def player_state(self):
        """Measure this seat's joints and tool in the local move() frame."""
        d, s = self.world.data, self.scratch
        q = d.qpos[self.jq]
        # A step can leave derived site poses one integration step behind
        # qpos. Recompute from this robot's encoders without touching live data.
        s.qpos[self.jq] = q
        mj.mj_kinematics(self.world.model, s)
        left, right = s.site_xpos[self.sites[:2]]
        sign = self.chain.direction
        axes = np.array([sign, sign, 1])
        midpoint = ((left + right) / 2 - self.chain.base) * axes
        rotation = axes[:, None] * s.site_xmat[self.sites[2]].reshape(3, 3)
        if self.small:
            # Undo the fixed SO-101 tool-frame half turn in solve().
            rotation[:, :2] *= -1
        return dict(
            joints_deg=np.rad2deg(self.joint_readout @ q).round(3).tolist(),
            joint_velocities_deg_s=np.rad2deg(self.joint_readout @ d.qvel[self.jv]).round(3).tolist(),
            gap_mm=round(float(np.linalg.norm(right - left)) * 1000, 3),
            xyz_mm=(midpoint * 1000).round(3).tolist(),
            rotation_matrix=rotation.round(7).tolist(),
        )

    def target_rotation(self, yaw, pitch):
        axis = np.array([math.cos(yaw), math.sin(yaw), 0])
        # Parallel pads have 180-degree symmetry. The single-hinge SO-101 has
        # a distinct fixed jaw; keep its direction consistent in the base frame.
        down = np.array([0, 0, -1])
        target_x = axis * self.chain.direction
        rot = np.column_stack([target_x, np.cross(down, target_x), down])
        if pitch:
            # Tilt the hand towards local +Y, before applying yaw.
            c, t = math.cos(pitch), math.sin(pitch)
            rot = rot @ [[1, 0, 0], [0, c, t], [0, -t, c]]
        if self.small:
            rot = rot @ np.diag([-1, -1, 1])  # moving pad lies along local -X
        return rot

    def _in_tolerance(self, miss, rotation):
        return miss <= 0.002 and (self.small or rotation <= 0.008)

    def solve(self, target, seed, rot):
        """Find joint angles for one tool pose, with clearance between the arm's own links."""
        m, s = self.world.model, self.scratch
        s.qpos[self.jq] = self.world.data.qpos[self.jq]
        idx = m.site_bodyid[self.sites]
        offsets = m.site_pos[self.sites]

        def residual(q):
            s.qpos[self.q] = q
            mj.mj_kinematics(m, s)
            R = s.xmat[idx].reshape(3, 3, 3)
            xyz = (s.xpos[idx[:2]] + (R[:2] @ offsets[:2, :, None]).squeeze(-1)).mean(0)
            return np.r_[
                xyz - target,
                (R[2] - rot).ravel() * (0.007 if self.small else 0.075),
                (q - seed) * 0.00006,
            ]

        def constrained(candidate):
            self.world.check_clock()
            pose = residual(candidate)
            # Balance translation and tilt near contact. Check the result
            # against the same unweighted pose tolerances as the first solve.
            pose[:3] *= 1.5
            near = self.collision.gaps(s, SOLVE_CLEARANCE)
            gap = min(near.values(), default=SOLVE_CLEARANCE)
            return np.append(pose, 2 * (gap - SOLVE_CLEARANCE))

        lo, hi = self.limits.T

        def fit(cost, start):
            opt = least_squares(cost, start, bounds=(lo, hi), max_nfev=65, gtol=1e-9, ftol=1e-9)
            # Restore the solution in scratch after finite-difference probes.
            error = residual(opt.x)
            return opt.x, np.linalg.norm(error[:3]), np.linalg.norm(error[3:12])

        solution = fit(residual, np.clip(seed, lo + 1e-6, hi - 1e-6))
        if self._in_tolerance(*solution[1:]):
            gaps = self.collision.gaps(s)
            if gaps:
                solution = fit(constrained, solution[0])
                remaining = self.collision.gaps(s)
                if remaining or not self._in_tolerance(*solution[1:]):
                    self._reject_collision(remaining or gaps, "IK pose")
        return solution

    def _reject_collision(self, gaps, where):
        raise CommandRejected(
            "Cannot find a path with enough self-collision clearance. Try a different yaw or intermediate pose.",
            f"{where}: {self.collision.describe(gaps)}",
        )

    def _check_path(self, waypoints):
        """Sample the actual joint reference, including the first ramp out of park."""
        m, s = self.world.model, self.scratch
        path = np.vstack([self.world.data.ctrl[self.a], waypoints])
        curve = None
        if self.chain.kind == "franka":
            curve = panda_curve(path)
        s.qpos[self.q] = path[0]
        mj.mj_kinematics(m, s)
        previous = self.collision.gaps(s)
        for i, delta in enumerate(np.diff(path, axis=0)):
            # A monotone cubic can travel up to three times the secant
            # speed. Sample by joint travel, independent of command duration.
            factor = 3 if curve is not None else 1
            count = max(1, math.ceil(factor * max(abs(delta)) / math.radians(1)))
            for k in range(1, count + 1):
                if k % 32 == 1:
                    self.world.check_clock()
                u = k / count
                if curve is not None:
                    s.qpos[self.q] = curve(curve.x[i] + u * (curve.x[i + 1] - curve.x[i]))
                else:
                    s.qpos[self.q] = path[i] + u * delta
                mj.mj_kinematics(m, s)
                gaps = self.collision.gaps(s)
                # Permit withdrawal from a pose left too close by joints().
                if any(
                    pair not in previous or gap < previous[pair] - 1e-8 for pair, gap in gaps.items()
                ):
                    self._reject_collision(gaps, f"Segment {i + 1}, sample {k}/{count}")
                previous = gaps

    def move_local(self, x_mm, y_mm, z_mm, yaw_deg=0, seconds=1.0, pitch_deg=0):
        """Player targets are relative to the mount, mirrored by a half turn for Black."""
        x, y, z = self.chain.base
        sign = self.chain.direction
        self.move(
            x * 1000 + sign * bounded(x_mm, -1000, 1000, "x_mm"),
            y * 1000 + sign * bounded(y_mm, -1000, 1000, "y_mm"),
            z * 1000 + bounded(z_mm, -1000, 1000, "z_mm"),
            yaw_deg,
            seconds,
            pitch_deg,
        )

    def approach_seed(self):
        """Choose an elbow configuration for the initial solve from park."""
        q = self.world.data.qpos[self.q].copy()
        q[0] = 0
        if self.small:
            q[1:] = [-0.35, 0.65, 0.94, 1.4]
        return q

    def move(self, x_mm, y_mm, z_mm, yaw_deg=0, seconds=1.0, pitch_deg=0):
        target = (
            np.array(
                [
                    bounded(x_mm, -440, 440, "x_mm", workspace=True),
                    bounded(y_mm, -400, 400, "y_mm", workspace=True),
                    bounded(z_mm, -5, 540, "z_mm", workspace=True),
                ]
            )
            * 0.001
        )
        yaw = math.radians(bounded(yaw_deg, -90, 90, "yaw_deg"))
        if not self.hand and pitch_deg != 0:
            raise CommandRejected("Only the five-finger hand supports pitch. Set pitch_deg to zero.")
        pitch = math.radians(bounded(pitch_deg, -90, 90, "pitch_deg"))
        seconds = duration(seconds)
        d, s, m = self.world.data, self.scratch, self.world.model
        # Recompute the measured midpoint. Cached site poses on the live
        # data can lag the encoders by one tick.
        s.qpos[self.jq] = d.qpos[self.jq]
        mj.mj_kinematics(m, s)
        start = s.site_xpos[self.sites[:2]].mean(0)
        # The ramp starts at the active joint targets. Interpolate from their
        # tool orientation so a sagging wrist doesn't command its own tilt
        # back into an otherwise constant-orientation carry.
        s.qpos[self.q] = d.ctrl[self.a]
        mj.mj_kinematics(m, s)
        initial = s.xmat[m.site_bodyid[self.sites[2]]].reshape(3, 3).copy()
        goal = self.target_rotation(yaw, pitch)
        turn = Rotation.from_matrix(initial.T @ goal).as_rotvec()
        angle = np.linalg.norm(turn)
        angular_step = math.radians(10)
        # Near a half-turn, tiny tracking errors can reverse the shortest arc
        # (e.g. +90 to -90 yaw) and drive the wrist into its stop. Break that
        # tie in favour of the arc through the neutral tool orientation.
        if angle > math.pi - angular_step:
            neutral = Rotation.from_matrix(initial.T @ self.target_rotation(0, 0)).as_rotvec()
            if turn @ neutral < 0:
                turn *= 1 - 2 * math.pi / angle
        parked = np.max(abs(d.qpos[self.q] - self.home)) < 0.05
        # From park interpolate joints. Else advance along the straight segment
        # and rotation together, including pure in-place rotations.
        distance_steps = math.ceil(np.linalg.norm(start - target) / 0.014)
        angle_steps = math.ceil(np.linalg.norm(turn) / angular_step)
        n = 1 if parked else min(30, max(1, distance_steps, angle_steps))
        q = self.approach_seed() if parked else d.qpos[self.q].copy()
        waypoints = []
        for i in range(1, n + 1):
            self.world.check_clock()
            u = i / n
            xyz = start + (target - start) * u
            rotation = goal if i == n else initial @ Rotation.from_rotvec(turn * u).as_matrix()
            q, err, rot = self.solve(xyz, q, rotation)
            if not self._in_tolerance(err, rot):
                where = "at the target" if i == n else "along the path"
                what = "position" if err > 0.002 else "orientation"
                at_limit = np.flatnonzero(np.min(abs(self.limits - q[:, None]), axis=1) < 1e-5) + 1
                raise CommandRejected(
                    f"Cannot reach the requested {what} {where}. Try a different height, yaw or intermediate pose.",
                    f"Unreachable segment at waypoint {i}/{n} (IK miss {err * 1000:.4f} mm, "
                    f"weighted rotation residual {rot:.8f}, joints at limit {at_limit.tolist()}, "
                    f"world target mm {(xyz * 1000).tolist()})",
                )
            waypoints.append(q)
        self._check_path(waypoints)
        # The caller can disappear during the final IK solve.
        self.world.check_clock()
        self.drive(self.a, waypoints, seconds)

    def joints(self, angles_deg, seconds=1.0):
        motors = np.r_[self.a, self.f] if self.hand else self.a
        if not isinstance(angles_deg, list) or not 1 <= len(angles_deg) <= len(motors):
            raise CommandRejected(
                f"angles_deg must be a list of 1 to {len(motors)} entries. Use null to skip a joint."
            )
        q = self.world.data.ctrl[motors].copy()
        for i, v in enumerate(angles_deg):
            if v is not None:
                lo, hi = self.world.model.actuator_ctrlrange[motors[i]]
                # The published MJCF rounds radians, e.g. the thumb limit
                # of -15 degrees is stored as -0.261799.
                tol = 0.001 if self.hand and i >= len(self.a) else 0
                angle = bounded(
                    v, math.degrees(lo) - tol, math.degrees(hi) + tol, f"Joint {i + 1} angle in degrees"
                )
                q[i] = np.clip(math.radians(angle), lo, hi)
        self.drive(motors, [q], duration(seconds))

    def grip(self, gap_mm, seconds=0.35):
        if self.hand:
            raise CommandRejected(
                "grip is unavailable on the five-finger hand. Use joints for the wrist and fingers."
            )
        limit = MAX_GAP_MM[self.chain.kind]
        width = bounded(gap_mm, 0, limit, "gap_mm") * 0.001
        if self.small:
            # CAD projection along the fixed jaw axis; the measured Euclidean
            # gap also includes a small vertical offset and load deflection.
            angle = math.asin((width - 0.0281) / math.hypot(0.0731, 0.0123)) + math.atan2(
                0.0123, 0.0731
            )
            target = [max(angle, -0.174533)]
        else:
            target = [parallel_control(self.chain.kind, width)]
        seconds = duration(seconds)
        initial = self.world.data.ctrl[self.f[0]]
        minimum = grip_ramp_seconds(self.chain.kind, initial, target[0])
        self.drive(self.f, [target], max(seconds, minimum))

    def set_reference(self, target):
        """One 10 ms arm command, including any rate targets from the same ramp."""
        ctrl = self.world.data.ctrl
        if self.rate.size:
            ctrl[self.rate] = (target - ctrl[self.a])[self.rate_joints] / 0.01
        ctrl[self.a] = target

    def drive(self, actuators, targets, seconds):
        d = self.world.data
        path = np.vstack([d.ctrl[actuators], targets])
        curve = None
        # Do not allow impulsive setpoint jumps, even for very short calls.
        if actuators is not self.f:
            if self.chain.kind == "franka":
                curve, seconds = panda_ramp(path, seconds)
            else:
                travel = np.abs(np.diff(path, axis=0))
                travel[:, : len(self.a)] *= self.slowdown
                seconds = max(seconds, np.max(travel) * (len(path) - 1) * 1.5 / REFERENCE_SPEED_RAD_S)
        steps = math.ceil(seconds / 0.01)
        for step in range(1, steps + 1):
            x = step / steps
            if curve is not None:
                target = path[-1] if step == steps else curve(x)
            else:
                f = x * x * (3 - 2 * x) * (len(path) - 1)
                i = min(int(f), len(path) - 2)
                target = path[i] + (path[i + 1] - path[i]) * (f - i)
            if self.rate.size and actuators is not self.f:
                # The iiwa joints tool can drive the arm and Shadow Hand in
                # one call. Only the arm receives velocity feedforward.
                self.set_reference(target[: len(self.a)])
                if len(target) > len(self.a):
                    d.ctrl[self.f] = target[len(self.a) :]
                try:
                    self.world.step(5)
                finally:
                    d.ctrl[self.rate] = 0
            else:
                d.ctrl[actuators] = target
                self.world.step(5)
        self.world.step(90)


class PlayClock:
    """Wall time without the arena's own delays. Turn starts and deadlines are on this clock."""

    def __init__(self):
        self.paused = 0.0
        self.frozen = None

    def now(self):
        return time.monotonic() - self.paused if self.frozen is None else self.frozen

    @contextmanager
    def hold(self):
        """Stop the clock while the simulator catches up with time already charged."""
        self.frozen = self.now()
        try:
            yield
        finally:
            self.paused = time.monotonic() - self.frozen
            self.frozen = None

    def forgive(self, seconds):
        self.paused += seconds


class World:
    """One board with both arms. A static world has poses and cameras but no running engine."""

    def __init__(self, setup, *, static=False, practice=False):
        self.setup, self.static, self.practice = setup, static, practice
        self._build({})

    def _build(self, promotions, state=None):
        setup = self.setup
        self.model, chains, self.radii = build(setup, practice=self.practice, promotions=promotions)
        # External ticks stay at 2 ms, including idle time and command ramps.
        # Each backend solves its own substeps before a pose can be observed.
        self.substeps = setup.solver_steps
        self.data = mj.MjData(self.model)
        self.arms = {s: Arm(self, s, chains[s]) for s in SIDES}
        self.clock = PlayClock()
        self.deadline = math.inf  # on the play clock
        # Pacing applies to the players' commands only.
        self.motion_origin = None
        self.motion_slack = None
        self.disconnected = None
        self.renderers = {}
        self.daylight = (
            Daylight(self.model, setup.light_cycle) if setup.light_cycle != "fixed" else None
        )
        self.light_time = 0
        self.ids = {self.model.body("piece/" + n).id: n for n in self.radii}
        self.promotions = dict(promotions)
        self.backend = None
        # Every engine applies the SO-101 gripper's servo protection.
        self.overloads = {}
        if setup.white == "so101":
            for side, arm in self.arms.items():
                joints = arm.joint_ids[len(arm.q) :]
                drive = JawDrive(self.model, joints.tolist(), arm.f[0])
                q, v = self.model.jnt_qposadr[joints], self.model.jnt_dofadr[joints]
                self.overloads[side] = (Overload(), drive, q, v)
        try:
            if self.static:
                if state is not None:
                    self._restore(state)
                return
            if setup.simulator == "physx":
                from .physx import PhysX

                self.backend = PhysX(self)
            elif setup.simulator == "isaac":
                from .isaac import Isaac

                self.backend = Isaac(self)
            if state is not None:
                self._restore(state)
                return
            # Most boards rest at once. A piece can keep turning in place a little longer.
            for _ in range(5):
                self.step(200)
                unsettled = {
                    name: p
                    for name, p in self.snapshot().items()
                    if p.problem(chess.parse_square(name), setup.pitch, initial=True)
                }
                if not unsettled:
                    break
            else:
                name, p = next(iter(unsettled.items()))
                raise RuntimeError(f"Unstable initial board at {name}: {p}")
        except BaseException:
            self.close()
            raise

    @property
    def tick_seconds(self):
        return self.model.opt.timestep * self.substeps

    def derive(self):
        """Refresh poses, cameras and the gravity term after a foreign engine wrote qpos and qvel."""
        m, d = self.model, self.data
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_camlight(m, d)
        mj.mj_tendon(m, d)
        mj.mj_passive(m, d)

    def check_clock(self):
        if self.clock.now() >= self.deadline:
            raise ClockExpired
        if self.disconnected is not None and self.disconnected():
            raise ToolDisconnected

    def step(self, n):
        while n > 0:
            self.check_clock()
            # Every 10 ms check the deadline and refresh the gravity term of the
            # foreign engines and the servo protection, even in one long hold.
            count = min(n, 5)
            if self.motion_origin is not None and self.motion_slack is None:
                # Planning before the first step stays on the player's clock.
                self.motion_slack = max(0.0, self.motion_delay())
            if self.overloads:
                self.limit_jaws(count * self.tick_seconds)
            expected = self.data.time + count * self.tick_seconds
            if self.backend is None:
                mj.mj_step(self.model, self.data, nstep=count * self.substeps)
            else:
                self.backend.step(count * self.substeps)
            if self.data.time < expected - 1e-6 or not np.isfinite(self.data.qpos).all():
                raise RuntimeError("Physics diverged")
            n -= count
            if self.motion_origin is not None:
                # A fast solver must not run the robot ahead of real time.
                delay = self.motion_delay()
                wait = min(-delay, self.deadline - self.clock.now())
                if wait > 0:
                    time.sleep(wait)
                elif delay > self.motion_slack:
                    # A slow solver is the arena's delay. The motion costs its simulated time.
                    self.clock.forgive(delay - self.motion_slack)
                self.motion_slack = min(self.motion_slack, max(0.0, delay))
        self.check_clock()

    def motion_delay(self):
        """How far the robot is behind its commanded motion on the play clock."""
        return self.clock.now() - self.motion_origin - self.data.time

    def limit_jaws(self, seconds):
        """Update the servo protection for the next interval of at most 10 ms."""
        m, d = self.model, self.data
        limits = {}
        for side, (overload, drive, q, v) in self.overloads.items():
            effort = drive.demand(d.ctrl, d.qpos[q], d.qvel[v])
            limits[side] = overload.update(effort, seconds)
        if self.backend is None:
            for side, limit in limits.items():
                m.actuator_forcerange[self.arms[side].f[0]] = (-limit, limit)
        else:
            self.backend.limit_jaws(limits)

    def settle(self):
        """Advance free physics after the turn returns, without testing possible chess moves."""
        dt = self.tick_seconds
        minimum = round(SETTLE_MIN_S / dt)
        window = round(SETTLE_WINDOW_S / dt)
        limit = round(SETTLE_MAX_S / dt)
        interval = round(SETTLE_SAMPLE_S / dt)
        elapsed = minimum - window
        self.step(elapsed)
        last_unstable = {}
        while True:
            poses = self.snapshot()
            for name, pose in poses.items():
                if pose.instability(captured=not pose.overlaps_board):
                    last_unstable[name] = elapsed
            unstable = {name for name, step in last_unstable.items() if elapsed - step <= window}
            if elapsed >= limit or (elapsed >= minimum and not unstable):
                return poses, elapsed * dt, unstable
            steps = min(interval, limit - elapsed)
            self.step(steps)
            elapsed += steps

    def neutral(self):
        """Park both arms after scoring, outside both clocks. Never changes the settled board."""
        d = self.data
        pieces = [d.joint("piece/" + n) for n in self.radii]

        def values():
            return [(j.qpos.tobytes(), j.qvel.tobytes()) for j in pieces]

        # The mirror alone cannot show what a foreign engine did to its bodies.
        native = getattr(self.backend, "piece_state", None)
        before = values(), native and native()
        for arm in self.arms.values():
            arm.park()
        for overload, *_ in self.overloads.values():
            overload.loaded = 0.0
        if self.backend is not None:
            self.backend.reset_arms()
        after = values(), native and native()
        if after != before or not all(a.is_parked() for a in self.arms.values()):
            raise RuntimeError("Neutral handoff changed a piece or left an arm out of position")

    def touched(self):
        """Piece body IDs in contact with either arm at the last physics sample."""
        if self.backend is not None:
            return self.backend.touched()
        touched = set()
        for contact in self.data.contact:
            a, b = self.model.geom_bodyid[contact.geom]
            if a in self.ids and b != 0 and b not in self.ids:
                touched.add(a)
            if b in self.ids and a != 0 and a not in self.ids:
                touched.add(b)
        return touched

    def snapshot(self):
        m, d = self.model, self.data
        mj.mj_forward(m, d)
        touched = self.touched()
        poses = {}
        for bid, name in self.ids.items():
            x, y, z = d.xpos[bid]
            tilt = math.degrees(math.acos(np.clip(d.xmat[bid, 8], -1, 1)))
            vel = d.joint("piece/" + name).qvel
            # Conservative per-geom projected bounds. A captured knight cannot
            # leave its head across a file even when its base is off the board.
            span = slice(m.body_geomadr[bid], m.body_geomadr[bid] + m.body_geomnum[bid])
            rot = d.geom_xmat[span].reshape(-1, 3, 3)
            boxes = m.geom_aabb[span]
            mid = d.geom_xpos[span] + np.einsum("ijk,ik->ij", rot, boxes[:, :3])
            ext = np.einsum("ijk,ik->ij", abs(rot), boxes[:, 3:])
            inside = ((abs(mid[:, :2]) - ext[:, :2]) < 4 * self.setup.pitch).all(axis=1)
            overlap = bool((inside & (m.geom_contype[span] != 0)).any())
            poses[name] = Pose(
                float(x),
                float(y),
                float(z),
                self.radii[name],
                tilt,
                float(np.linalg.norm(vel[:3])),
                float(np.linalg.norm(vel[3:])),
                bid in touched,
                overlap,
            )
        return poses

    def _restore(self, state):
        q, v, t, light = state
        d = self.data
        if q.shape != d.qpos.shape or v.shape != d.qvel.shape:
            raise ValueError("Replacement changed the free-joint layout")
        d.qpos[:], d.qvel[:], d.time = q, v, t
        if self.backend is not None:
            self.backend.restore()
        mj.mj_forward(self.model, d)
        self.set_light_time(light)

    def promote(self, name, kind, *, square):
        """Exchange a scored pawn during handoff. Never reposition another piece."""
        if (
            name not in self.radii
            or chess.Board(self.setup.fen).piece_type_at(chess.parse_square(name)) != chess.PAWN
            or name in self.promotions
            or kind not in ("q", "r", "b", "n")
        ):
            raise ValueError("Invalid promotion")
        d = self.data
        pawn = d.joint("piece/" + name)
        # Keep the actual placement unless a wider base needs clearance
        # from the adjacent squares. Seat the new piece upright on the wood.
        pos = pawn.qpos
        pitch = self.setup.pitch
        radius = dimensions(kind, self.setup)[1]
        xy = np.asarray(center(square, pitch))
        limit = max(0.0, pitch / 2 - radius)
        placement = xy + np.clip(pos[:2] - xy, -limit, limit)
        # Adjacent pieces can legally overhang the edge. If their bases
        # would intersect, reserve the referee's full edge allowance.
        for other, r in self.radii.items():
            if other == name:
                continue
            peer = d.joint("piece/" + other).qpos
            if abs(peer[2]) <= 0.001 and np.linalg.norm(peer[:2] - placement) < radius + r:
                inset = max(0.0, limit - MAX_OVERHANG_MM / 1000)
                placement = xy + np.clip(placement - xy, -inset, inset)
                break
        pos[:2] = placement
        pos[2] = 0.00001
        yaw = np.arctan2(pos[6], pos[3])
        pos[3:] = [np.cos(yaw), 0, 0, np.sin(yaw)]
        pawn.qvel[:] = 0
        # Rebuild the scene with the new shape and mass, then restore every pose.
        state = d.qpos.copy(), d.qvel.copy(), d.time, self.light_time
        self.close()
        self._build({**self.promotions, name: kind}, state)

    def set_light_time(self, seconds):
        """Both players see the light of the same elapsed time on the chess clocks."""
        if self.daylight is None or seconds == self.light_time:
            return
        self.daylight.apply(self.model, seconds)
        mj.mj_camlight(self.model, self.data)
        if "gl" in self.renderers:
            self.renderers["gl"].update_lights()
        self.light_time = seconds

    def image(self, camera, width=768, height=640):
        if self.setup.shared_board and camera == "black/board":
            # Both players share the overhead sensor. Black sees it from the other side.
            return self.image("white/board", width, height).transpose(Image.Transpose.ROTATE_180)
        if self.setup.simulator == "isaac" and not self.static and "/" in camera:
            return self.backend.image(camera, width, height)
        if not self.renderers:
            select_software_display()
        if self.setup.renderer != "mujoco":
            from .renderer import Rasterizer

            if "gl" not in self.renderers:
                self.renderers["gl"] = Rasterizer(self.model, self.setup)
            return self.renderers["gl"].image(self.data, camera, width, height)
        if (width, height) not in self.renderers:
            self.renderers[width, height] = mj.Renderer(
                self.model, height=height, width=width, max_geom=3500
            )
        renderer = self.renderers[width, height]
        renderer.update_scene(self.data, camera=camera)
        soften_key(renderer.scene)
        return Image.fromarray(renderer.render())

    def observe(self, side, camera, *, deadline=None, exploring=False):
        allowed = ["board", "wrist"] + (["side"] if self.setup.cameras == "stereo" else [])
        if camera not in allowed:
            raise CommandRejected(f"Choose an available camera from {', '.join(allowed)}.")
        image = self.image(side + "/" + camera)
        if deadline is not None:
            # Append the player's clock without occluding or rescaling any camera pixels.
            frame = Image.new("RGB", (image.width, image.height + 32), "#191b1f")
            frame.paste(image)
            remaining = max(0, math.ceil(deadline - self.clock.now()))
            h, rest = divmod(remaining, 3600)
            m, s = divmod(rest, 60)
            ImageDraw.Draw(frame).text(
                (12, image.height + 16),
                f"{'Exploration' if exploring else 'Your clock'}   {h}:{m:02}:{s:02}",
                font=ImageFont.truetype(str(ASSETS / "inter/Inter-SemiBold.otf"), 17),
                fill="white",
                anchor="lm",
            )
            image = frame
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=94, subsampling=0)
        return buf.getvalue()

    def close(self):
        if self.backend is not None:
            self.backend.close()
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()
