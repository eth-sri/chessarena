"""Self-clearance of the moving arm, using only its own kinematic model."""

from itertools import combinations

import mujoco as mj
import numpy as np

# Allow some tracking error. Aim a little farther out during the soft solve
# so numerical tolerances don't put the result back inside the hard margin.
CLEARANCE = 0.002
SOLVE_CLEARANCE = 0.003


class SelfCollision:
    def __init__(self, model, side, arm_joints):
        self.model = m = model
        # Finger positions are measured, but fixed during IK. Only compare
        # bodies whose relative pose can change under an arm command.
        moving = set(m.jnt_bodyid[arm_joints])
        link = np.zeros(m.nbody, dtype=int)
        for b in range(1, m.nbody):
            link[b] = b if b in moving else link[m.body_parentid[b]]
        geoms = [
            i
            for i in np.flatnonzero(m.geom_contype | m.geom_conaffinity)
            if m.body(m.geom_bodyid[i]).name.startswith(side + "/")
        ]
        excluded = set(m.exclude_signature)
        pairs = []
        for i, j in combinations(geoms, 2):
            a, b = m.geom_bodyid[i], m.geom_bodyid[j]
            if link[a] == link[b] or (a << 16) + b in excluded:
                continue
            # Neighbouring rigid links meet by construction at their joint.
            parent, child = m.body_weldid[a], m.body_weldid[b]
            if parent == child or m.body_weldid[m.body_parentid[child]] == parent:
                continue
            if m.geom_contype[i] & m.geom_conaffinity[j] or m.geom_contype[j] & m.geom_conaffinity[i]:
                pairs.append((i, j))
        self.left, self.right = np.asarray(pairs, dtype=int).reshape(-1, 2).T
        self.radii = m.geom_rbound[self.left] + m.geom_rbound[self.right]

    def gaps(self, data, limit=CLEARANCE):
        """Signed distances below limit, after kinematics on the scratch pose."""
        delta = data.geom_xpos[self.left] - data.geom_xpos[self.right]
        near = np.einsum("ij,ij->i", delta, delta) < (self.radii + limit) ** 2
        result = {}
        for k in np.flatnonzero(near):
            i, j = self.left[k], self.right[k]
            gap = mj.mj_geomDistance(self.model, data, i, j, limit, None)
            if gap < limit:
                result[i, j] = gap
        return result

    def describe(self, gaps):
        pair = min(gaps, key=gaps.get)
        names = [self.model.body(self.model.geom_bodyid[i]).name for i in pair]
        return f"{names[0]} to {names[1]} clearance {1000 * gaps[pair]:.3f} mm"
