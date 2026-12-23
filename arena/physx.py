"""SAPIEN / NVIDIA PhysX dynamics for the common chess scene.

Build native reduced-coordinate articulations, free rigid bodies and contacts.
MuJoCo is only used for the shared scene description, FK and rendering.
"""

from threading import Lock

import mujoco as mj
import numpy as np
import sapien
from sapien import Pose
from sapien import physx as px
from scipy.spatial.transform import Rotation

from .grippers import JawDrive, constraints
from .hand import HandDrives
from .mjcf import orient, static_colliders
from .physx_drives import drive_parameters, friction_speed, references

# PhysX cylinders and planes point along X. The authored primitives point up.
Z_AXIS = Pose(q=orient([0, -np.pi / 2, 0]))
_scene_lock = Lock()


def cpu_scene():
    """Use fresh contacts for the millimetre-scale convex parts of the pieces and jaws."""
    # With persistent contact manifolds a pawn can follow the outside of a
    # retreating finger, then receive a spurious impulse. SAPIEN reads its
    # process-wide defaults when constructing the CPU system. Restore them
    # immediately, including when scene creation fails.
    with _scene_lock:
        previous = px.get_scene_config()
        config = px.get_scene_config()
        config.enable_pcm = False
        try:
            px.set_scene_config(config)
            system = px.PhysxCpuSystem()
        finally:
            px.set_scene_config(previous)
    return sapien.Scene([system])


def joint_frame(axis):
    """Orient a PhysX joint's X axis along an arbitrary MJCF axis."""
    y = np.cross(axis, [0, 0, 1] if abs(axis[2]) < 0.95 else [0, 1, 0])
    y /= np.linalg.norm(y)
    basis = np.column_stack((axis, y, np.cross(axis, y)))
    return Pose(q=np.roll(Rotation.from_matrix(basis).as_quat(), 1))


def ellipsoid():
    t, phi = np.mgrid[0 : np.pi : 11j, 0 : 2 * np.pi : 21j]
    return np.stack([np.sin(t) * np.cos(phi), np.sin(t) * np.sin(phi), np.cos(t)], axis=-1).reshape(
        -1, 3
    )


class PhysX:
    version = px.version()

    def __init__(self, world):
        self.world = world
        self.kp, self.damping, self.limit, self.loss, self.slew = drive_parameters(world)
        self.loss_drives = []
        self.ramps = []
        self.model, self.data = world.model, world.data
        # The 31-axis hand and arm can trap a rook during release. Extra
        # position iterations reduce the persistent fingertip overlap.
        self.iterations = 128 if world.setup.white == "iiwa" else 64
        self.scene = cpu_scene()
        self.scene.timestep = self.model.opt.timestep
        self.arms = []
        self.hand_drives = []
        self.jaws = {}
        self.pieces = {}
        self.ball = ellipsoid()
        self.materials = {}
        try:
            self.static()
            for i in world.ids:
                self.piece(i)
            for side, arm in world.arms.items():
                self.arm(side, arm)
            self.index()
            self.reset_arms()
        except BaseException:
            self.close()
            raise

    def shape(self, j):
        m = self.model
        mu = m.geom_friction[j, 0]
        if mu not in self.materials:
            self.materials[mu] = px.PhysxMaterial(mu, mu, 0)
        mat = self.materials[mu]
        kind = mj.mjtGeom(m.geom_type[j])
        size = m.geom_size[j]
        pose = Pose(m.geom_pos[j], m.geom_quat[j])
        if kind == mj.mjtGeom.mjGEOM_BOX:
            shape = px.PhysxCollisionShapeBox(size, mat)
        elif kind == mj.mjtGeom.mjGEOM_SPHERE:
            shape = px.PhysxCollisionShapeSphere(size[0], mat)
        elif kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
            shape = px.PhysxCollisionShapeConvexMesh(self.ball, size, mat)
        elif kind == mj.mjtGeom.mjGEOM_MESH:
            idx = m.geom_dataid[j]
            start = m.mesh_vertadr[idx]
            vertices = m.mesh_vert[start : start + m.mesh_vertnum[idx]]
            # Cook small convex profiles at a normalized scale to avoid
            # collapsing thin edges. Shapes in the scene remain in metres.
            scale = np.ptp(vertices, axis=0).max()
            shape = px.PhysxCollisionShapeConvexMesh(vertices / scale, np.full(3, scale), mat)
        elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
            shape = px.PhysxCollisionShapeCapsule(size[0], size[1], mat)
            pose = pose * Z_AXIS
        elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
            shape = px.PhysxCollisionShapeCylinder(size[0], size[1], mat)
            pose = pose * Z_AXIS
        elif kind == mj.mjtGeom.mjGEOM_PLANE:
            shape = px.PhysxCollisionShapePlane(mat)
            pose = pose * Z_AXIS
        else:
            raise ValueError(f"Unsupported collision shape {kind}")
        shape.local_pose = pose
        shape.contact_offset = 0.00025
        return shape

    def static(self):
        table = px.PhysxRigidStaticComponent()
        for j in static_colliders(self.model, ("floor", "table", "board")):
            table.attach(self.shape(j))
        entity = sapien.Entity()
        entity.name = "stage"
        entity.add_component(table)
        self.scene.add_entity(entity)

    def entity(self, component, i):
        m = self.model
        # Match Isaac and MuJoCo. Joint damping remains in the drive model.
        component.linear_damping = 0.0
        component.angular_damping = 0.0
        for j in np.flatnonzero((m.geom_bodyid == i) & (m.geom_contype != 0)):
            component.attach(self.shape(j))
        if m.body_mass[i]:
            component.mass = m.body_mass[i]
            component.cmass_local_pose = Pose(m.body_ipos[i], m.body_iquat[i])
            component.inertia = m.body_inertia[i]
        entity = sapien.Entity()
        entity.name = component.name = m.body(i).name
        entity.add_component(component)
        return entity

    def piece(self, i):
        m = self.model
        body = px.PhysxRigidDynamicComponent()
        entity = self.entity(body, i)
        entity.pose = Pose(m.body_pos[i], m.body_quat[i])
        body.solver_position_iterations = self.iterations
        body.solver_velocity_iterations = 4
        body.sleep_threshold = 1e-6
        self.scene.add_entity(entity)
        self.pieces[body] = i

    def arm(self, side, arm):
        chain = arm.chain
        m = self.model
        links = {}
        entities = []
        for i in range(1, m.nbody):
            if not m.body(i).name.startswith(side + "/"):
                continue
            parent = links.get(m.body_parentid[i])
            if i != m.body(side + "/mount").id and parent is None:
                raise ValueError("Missing parent link")
            link = px.PhysxArticulationLinkComponent(parent)
            links[i] = link
            entity = self.entity(link, i)
            entities.append(entity)
            joint = link.joint
            frame = Pose(m.body_pos[i], m.body_quat[i])
            j = m.body_jntadr[i]
            if parent is None:
                joint.type = "fixed"
                entity.pose = frame
            elif j < 0:
                joint.type = "fixed"
                joint.pose_in_parent = frame
            else:
                if m.body_jntnum[i] != 1 or m.jnt_pos[j].any():
                    raise ValueError("Expected one joint at the link origin")
                joint.name = m.joint(j).name
                slide = m.jnt_type[j] == mj.mjtJoint.mjJNT_SLIDE
                joint.type = "prismatic" if slide else "revolute_unwrapped"
                axis = joint_frame(m.jnt_axis[j])
                joint.pose_in_parent = frame * axis
                joint.pose_in_child = axis
                joint.limit = m.jnt_range[j]
                dof = m.jnt_dofadr[j]
                joint.armature = [m.dof_armature[dof]]
                # The step loop applies the fitted friction and the tool's transmission.
                joint.friction = 0.0
                if joint.name not in chain.names:
                    joint.set_drive_properties(0, m.dof_damping[dof])
                    continue
                a = m.actuator(joint.name).id
                joint.set_drive_properties(self.kp[a], self.damping[a], self.limit[a])
        # Honour the MJCF exclusions, notably the two parts of the
        # thumb on either side of the small universal joint.
        for bit, key in enumerate(m.exclude_signature):
            one, two = key >> 16, key & 65535
            if one in links and two in links:
                for index in (one, two):
                    for shape in links[index].collision_shapes:
                        groups = shape.get_collision_groups()
                        groups[2] |= 1 << bit
                        shape.set_collision_groups(groups)
        for entity in entities:
            self.scene.add_entity(entity)
        robot = entities[0].components[0].articulation
        if not arm.hand:
            for a, b, ratio, anchors in constraints(m, links):
                first, second = links[a], links[b]
                if ratio is not None:
                    if first.parent != second.parent:
                        raise ValueError("Expected sibling gripper drivers")
                    coeff = [0, 1, -ratio]
                    robot.create_fixed_tendon(
                        [first.parent, first, second], coeff, coeff, stiffness=25000, damping=60
                    )
                else:
                    drive = px.PhysxDriveComponent(second)
                    drive.set_parent(first)
                    drive.pose_in_parent = Pose(anchors[0])
                    drive.pose_in_child = Pose(anchors[1])
                    drive.set_limit_x(0, 0)
                    drive.set_limit_y(0, 0)
                    drive.set_limit_z(0, 0)
                    second.entity.add_component(drive)
        robot.solver_position_iterations = self.iterations
        robot.solver_velocity_iterations = 4
        robot.sleep_threshold = 0
        motors = robot.active_joints
        joints = np.array([m.joint(j.name).id for j in motors])
        forces = np.zeros(len(joints), np.float32)
        indices = np.flatnonzero([j.name not in chain.names for j in motors])
        if arm.hand:
            drives = HandDrives(m, joints[indices], arm.f)
        else:
            drives = self.jaws[arm.side] = JawDrive(m, joints[indices].tolist(), arm.f[0])
        self.hand_drives.append((robot, drives, indices, forces))
        motors = [j for j in motors if j.name in chain.names]
        controls = np.array([m.actuator(j.name).id for j in motors])
        if self.loss[controls].any():
            indices = np.flatnonzero([j.name in chain.names for j in robot.active_joints])
            loss = self.loss[controls]
            inertia = m.dof_armature[m.jnt_dofadr[joints[indices]]]
            speed = friction_speed(loss, inertia, m.opt.timestep)
            # Arm drag and tool torque occupy disjoint slots in the same qf vector.
            self.loss_drives.append((robot, indices, loss, speed, forces))
        if self.slew[controls].any():
            self.ramps.append((motors, controls, self.slew[controls] * m.opt.timestep))
        if set(joints) != set(arm.joint_ids):
            raise ValueError("Incomplete PhysX joint map")
        self.arms.append((robot, motors, controls, joints))

    def index(self):
        """Fixed address tables for the per-step state transfer."""
        m = self.model
        self.arm_q = {robot: m.jnt_qposadr[joints] for robot, _, _, joints in self.arms}
        self.arm_v = {robot: m.jnt_dofadr[joints] for robot, _, _, joints in self.arms}
        self.bodies = list(self.pieces)
        ids = np.fromiter(self.pieces.values(), int)
        joints = m.body_jntadr[ids]
        q = m.jnt_qposadr[joints, None]
        v = m.jnt_dofadr[joints, None]
        self.piece_xyz = q + np.arange(3)
        self.piece_quat = q + 3 + np.arange(4)
        self.piece_linear = v + np.arange(3)
        self.piece_angular = v + 3 + np.arange(3)
        self.piece_com = m.body_ipos[ids]
        drags = {id(robot): drag for robot, *drag, _ in self.loss_drives}
        self.tools = [
            (robot, drive, indices, forces, drags.get(id(robot)))
            for robot, drive, indices, forces in self.hand_drives
        ]

    def limit_jaws(self, limits):
        for side, limit in limits.items():
            self.jaws[side].limit = (-limit, limit)

    def reset_arms(self):
        self.reference = self.data.ctrl.copy()
        for _, _, _, _, forces in self.loss_drives:
            forces.fill(0)
        for robot, motors, controls, joints in self.arms:
            targets = self.data.qpos[self.model.jnt_qposadr[joints]].astype(np.float32)
            robot.qf = np.zeros_like(targets)
            robot.qpos = targets
            robot.qvel = np.zeros_like(targets)
            for j, x in zip(motors, self.data.ctrl[controls], strict=True):
                j.set_drive_target(float(x))
            if not np.array_equal(robot.qpos, targets) or robot.qvel.any():
                raise RuntimeError("PhysX failed to park a joint")

    def step(self, n):
        ctrl = references(self.world, self.kp)
        if not self.ramps:
            for _, motors, controls, _ in self.arms:
                for j, x in zip(motors, ctrl[controls].tolist()):
                    j.set_drive_target(x)
        commands = self.data.ctrl
        advance = self.scene.step
        for _ in range(n):
            for motors, controls, delta in self.ramps:
                q = self.reference[controls]
                # Limit the SO-101 position request before adding its gravity
                # feedforward. Both terms then share the native cap.
                request = commands[controls]
                self.reference[controls] = q + np.clip(request - q, -delta, delta)
                target = self.reference[controls] + (ctrl[controls] - request)
                for j, x in zip(motors, target.tolist()):
                    j.set_drive_target(x)
            # One state read per robot and substep. Arm drag and tool torque
            # occupy disjoint slots of the same generalized force vector.
            for robot, drive, indices, forces, drag in self.tools:
                velocity = robot.qvel
                if drag is not None:
                    slots, loss, speed = drag
                    forces[slots] = -loss * np.tanh(velocity[slots] / speed)
                forces[indices] = drive.torque(commands, robot.qpos[indices], velocity[indices])
                robot.qf = forces
            advance()
        self.data.time += n * self.model.opt.timestep
        self.read_state()

    def restore(self):
        """Populate a replacement scene from settled arena free joints."""
        self.reset_arms()
        d = self.data
        quat = d.qpos[self.piece_quat]
        rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
        omega = rot.apply(d.qvel[self.piece_angular])
        linear = d.qvel[self.piece_linear] + np.cross(omega, rot.apply(self.piece_com))
        for i, body in enumerate(self.bodies):
            body.entity_pose = Pose(d.qpos[self.piece_xyz[i]], quat[i])
            body.linear_velocity = linear[i]
            body.angular_velocity = omega[i]

    def read_state(self):
        d = self.data
        for robot, _, _, _ in self.arms:
            d.qpos[self.arm_q[robot]] = robot.qpos
            d.qvel[self.arm_v[robot]] = robot.qvel
        # PhysX returns the body pose and world-space COM velocities.
        # A MuJoCo free joint uses the body origin and body-local angular velocity.
        bodies = self.bodies
        poses = [b.entity_pose for b in bodies]
        quats = np.array([p.q for p in poses])
        rot = Rotation.from_quat(quats[:, [1, 2, 3, 0]])
        omega = np.array([b.angular_velocity for b in bodies])
        d.qpos[self.piece_xyz] = [p.p for p in poses]
        d.qpos[self.piece_quat] = quats / np.linalg.norm(quats.astype(float), axis=1)[:, None]
        d.qvel[self.piece_linear] = np.array([b.linear_velocity for b in bodies]) - np.cross(
            omega, rot.apply(self.piece_com)
        )
        d.qvel[self.piece_angular] = rot.inv().apply(omega)
        self.world.derive()

    def piece_state(self):
        """PhysX's own poses and velocities, for the handoff check."""
        return b"".join(
            np.concatenate(
                (b.entity_pose.p, b.entity_pose.q, b.linear_velocity, b.angular_velocity)
            ).tobytes()
            for b in self.bodies
        )

    def touched(self):
        result = set()
        for c in self.scene.get_contacts():
            a, b = c.bodies
            if isinstance(a, px.PhysxArticulationLinkComponent):
                a, b = b, a
            if a in self.pieces and isinstance(b, px.PhysxArticulationLinkComponent):
                if any(p.separation <= 0 or np.any(p.impulse) for p in c.points):
                    result.add(self.pieces[a])
        return result

    def close(self):
        self.ramps.clear()
        self.loss_drives.clear()
        self.hand_drives.clear()
        self.tools = []
        self.arms.clear()
        self.pieces.clear()
        self.scene.clear()
