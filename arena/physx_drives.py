"""Translate the fitted MJCF arm servos to PhysX force drives.

The host computes drive references from arm state only. The native solvers
integrate their own masses, limits, contacts, drives and transmission torques.
"""

import numpy as np


def drive_parameters(world):
    """Actuator-indexed vectors. A joint's position and rate share one torque cap."""
    m = world.model
    kp = m.actuator_gainprm[:, 0].copy()
    damping = -m.actuator_biasprm[:, 2].copy()
    limit = m.actuator_forcerange[:, 1].copy()
    loss = np.zeros(m.nu)
    slew = np.zeros(m.nu)
    for arm in world.arms.values():
        a = arm.a
        j = m.actuator_trnid[a, 0]
        dof = m.jnt_dofadr[j]
        damping[a] += m.dof_damping[dof]
        damping[a[arm.rate_joints]] += kp[arm.rate]
        capped = m.jnt_actfrclimited[j].astype(bool)
        limit[a[capped]] = m.jnt_actfrcrange[j[capped], 1]
        loss[a] = m.dof_frictionloss[dof]
        if arm.small:
            # The position PID stores proportional gain in its bias term.
            kp[a] = -m.actuator_biasprm[a, 1]
            slew[a] = m.actuator_dynprm[a, 1]
        if np.any(kp[a] <= 0) or np.any(limit[a] <= 0):
            raise ValueError("Missing arm stiffness or torque limit")
    return kp, damping, limit, loss, slew


def friction_speed(loss, armature, dt):
    # Bound the slope of the explicit Coulomb approximation at zero speed
    # using the reflected inertia. Native PhysX joint friction is load dependent.
    return np.maximum(0.01, dt * loss / np.maximum(armature, 1e-9))


def references(world, kp):
    """Map extra torque into the native position spring, before effort limiting."""
    m, d = world.model, world.data
    target = d.ctrl.copy()
    for arm in world.arms.values():
        if arm.rate.size:
            a = arm.a[arm.rate_joints]
            target[a] += d.ctrl[arm.rate] * kp[arm.rate] / kp[a]
        # The simulator still applies gravity. Offset its known arm load
        # through the same force-limited drive as the tracking reference.
        j = m.actuator_trnid[arm.a, 0]
        torque = d.qfrc_gravcomp[m.jnt_dofadr[j]]
        if arm.load >= 0:
            point = d.site(arm.side + "/load").xpos
            lever = np.cross(d.xaxis[j], point - d.xanchor[j])[:, 2]
            torque += lever * d.ctrl[arm.load]
        target[arm.a] += torque / kp[arm.a]
    return target
