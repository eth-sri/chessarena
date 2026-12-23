"""Rolling resistance at Isaac's board and table contacts, in SI units."""

import numpy as np

# Effective lever arm in metres and the waits before it acts. Empirical values from grasp trials.
ROLLING_LENGTH = 0.0004
SUPPORT_SECONDS = 0.010
RELEASE_SECONDS = 0.200
QUIET_RATE = 0.01  # rad/s, ignore numerical noise on resting bodies
MIN_TILT = 0.001  # radians
MIN_TILT_SIN2 = np.sin(MIN_TILT / 2) ** 2


def rolling_torque(omega, load, inertia, dt):
    """Oppose world roll and pitch. A vertical spin has no rolling component."""
    rate = np.sqrt((omega[:, :2] ** 2).sum(axis=1))
    # Taper below 0.2 rad/s. Limit the angular impulse using the smallest
    # principal inertia so a large impact cannot reverse the roll in one tick.
    coefficient = np.minimum(
        ROLLING_LENGTH * np.maximum(0.0, load) / np.maximum(rate, 0.2), 0.25 * inertia / dt
    )
    selected = np.flatnonzero((coefficient > 0) & (rate > QUIET_RATE)).astype(np.int32)
    torque = -omega * coefficient[:, None]
    torque[:, 2] = 0
    return torque, selected


class RollingResistance:
    def __init__(self, view, pieces, shapes, chessmen, order, robot_contacts):
        supports = [
            f"/World/table/C{s['id']}"
            for s in shapes
            if s["body"] == 0 and s["collision"] and s["name"] in ("board", "table")
        ]
        self.contacts = contacts = view.create_rigid_contact_view(
            "/World/pieces/*", filter_patterns=supports
        )
        if (
            len(supports) != 2
            or contacts.filter_count != 2
            or any(set(row) != set(supports) for row in contacts.filter_paths)
            or set(contacts.sensor_paths) != set(pieces.prim_paths)
        ):
            raise RuntimeError("Incomplete Isaac piece/support contact map")
        # Contact sensors, rigid bodies and the arena's free joints may all
        # have different orderings. Apply torques in rigid body order.
        self.sensors = np.array([contacts.sensor_paths.index(p) for p in pieces.prim_paths])
        self.robot_contacts = robot_contacts
        self.robot_sensors = np.array([robot_contacts.sensor_paths.index(p) for p in pieces.prim_paths])
        self.support_ticks = np.zeros(pieces.count, dtype=np.int32)
        self.release_wait = np.zeros(pieces.count, dtype=np.int32)
        self.inertia = np.empty(pieces.count, np.float32)
        self.inertia[order] = [min(b["inertia"]) for b in chessmen]

    def apply(self, pieces, dt):
        # A jaw can repeatedly lose and regain contact while lowering or
        # pinching a piece. Track the last force even on an upright piece.
        forces = self.robot_contacts.get_normal_contact_force_matrix(dt)
        touching = np.any(forces, axis=(1, 2))[self.robot_sensors]
        np.maximum(self.release_wait - 1, 0, out=self.release_wait)
        self.release_wait[touching] = round(RELEASE_SECONDS / dt)

        # A flat base already has a contact patch. Solver jitter there can
        # report angular speed with almost no change in orientation. In Kit's
        # xyzw world quaternion, x² + y² equals sin²(tilt / 2).
        xy = pieces.get_transforms()[:, 3:5]
        tilted = (xy**2).sum(axis=1) > MIN_TILT_SIN2
        if not tilted.any():
            self.support_ticks.fill(0)
            return
        # Only vertical normal forces from the preceding physics substep.
        # Finger and piece contacts never contribute to the support load.
        load = self.contacts.get_normal_contact_force_matrix(dt)[self.sensors, :, 2].sum(axis=1)
        free = tilted & (load > 0) & ~touching
        self.support_ticks[~free] = 0
        self.support_ticks[free] += 1
        eligible = (self.support_ticks >= round(SUPPORT_SECONDS / dt)) & (self.release_wait == 0)
        if eligible.any():
            omega = pieces.get_velocities()[:, 3:]
            torque, indices = rolling_torque(omega, np.where(eligible, load, 0), self.inertia, dt)
            if len(indices):
                pieces.apply_forces_and_torques_at_position(None, torque, None, indices, True)
