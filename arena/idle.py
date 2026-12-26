"""Bounded whole-scene sleep during a player's thinking time."""

import mujoco as mj
import numpy as np

QUIET_S = 1.0
SLEEP_S = 2.0
PROBE_S = 0.05


class IdlePhysics:
    """Only advance time without solving after a continuous quiet interval.

    Keep the native solver state, including velocities and warm starts. Every
    sleep is followed by real steps against the *same* reference pose so that
    slow drift accumulates across probes. A new command starts a new interval.
    """

    def __init__(self, world):
        self.world = world
        self.sleep_steps = 0
        dt = world.tick_seconds
        self.window = round(QUIET_S / dt)
        self.duration = round(SLEEP_S / dt)
        self.probe = round(PROBE_S / dt)
        self.wake()

        m = world.model
        joints = m.body_jntadr[list(world.ids)]
        self.pieces = m.jnt_qposadr[joints, None] + np.arange(7)
        self.radii = np.array([world.radii[name] for name in world.ids.values()])
        self.board, self.table = m.geom("board"), m.geom("table")
        # Static friction can leave alternating joint velocities even at a
        # fixed pose. Bound both speed and displacement over the whole window.
        self.speed = np.full(m.nv, 0.025)  # rad/s or m/s
        self.drift = np.full(m.nq, 1e-5)  # rad
        slides = m.jnt_type == mj.mjtJoint.mjJNT_SLIDE
        self.drift[m.jnt_qposadr[slides]] = 1e-6
        v = m.jnt_dofadr[joints, None] + np.arange(6)
        self.speed[v[:, :3]] = 0.00005  # m/s
        self.speed[v[:, 3:]] = 0.003  # rad/s
        self.drift[self.pieces[:, :3]] = 0.25e-6  # m
        self.drift[self.pieces[:, 3:]] = 5e-6

    def wake(self):
        self.anchor = None
        self.sleep_left = 0
        self.solve_left = self.window

    def _supported(self):
        # Never put a balanced, tipped, overhanging or airborne piece to sleep.
        # Free-joint origins are at the base. Yaw is unrestricted.
        p = self.world.data.qpos[self.pieces]
        if not np.all(np.linalg.norm(p[:, 4:6], axis=1) < 0.0005):
            return False

        def on(surface):
            delta = p[:, :3] - surface.pos
            inside = (abs(delta[:, :2]) + self.radii[:, None] < surface.size[:2]).all(axis=1)
            return inside & (abs(delta[:, 2] - surface.size[2]) < 0.00005)

        return (on(self.board) | on(self.table)).all()

    def _safe(self):
        w = self.world
        d = w.data
        if w.motion_origin is not None or d.qfrc_applied.any() or d.xfrc_applied.any():
            return False
        if not np.all(abs(d.qvel) < self.speed):
            return False
        for overload, drive, q, v in w.overloads.values():
            if overload.loaded or abs(drive.demand(d.ctrl, d.qpos[q], d.qvel[v])) > overload.threshold:
                return False
        return self._supported() and not w.touched()

    def _state(self):
        d = self.world.data
        targets = d.ctrl.tobytes(), d.act.tobytes()
        return targets, d.qpos.tobytes(), d.qvel.tobytes()

    def _sample(self, count):
        if not self._safe():
            self.wake()
            return
        state = self._state()
        q = self.world.data.qpos
        if (
            self.anchor is None
            or state[0] != self.last[0]  # a drive target is still changing
            or not np.all(abs(q - self.anchor) < self.drift)
        ):
            self.anchor = q.copy()
            self.solve_left = self.window
        else:
            self.solve_left -= count
        self.last = state
        if self.solve_left <= 0:
            self.sleep_left = self.duration
            self.solve_left = self.probe

    def advance(self, n):
        """Consume at most n idle ticks, returning the number actually accounted for."""
        w = self.world
        # Changes between solver calls are external to the quiet window.
        if self.anchor is not None and self._state() != self.last:
            self.wake()
        if self.sleep_left and not self._safe():
            self.wake()
        if not self.sleep_left:
            count = min(n, 25)
            w.step(count)
            self._sample(count)
            return count

        count = min(n, self.sleep_left)
        w.check_clock()
        w.data.time += count * w.tick_seconds
        self.sleep_left -= count
        self.sleep_steps += count
        return count
