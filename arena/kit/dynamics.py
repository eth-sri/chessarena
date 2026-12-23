"""Native Kit PhysX simulation. Only the robots accept actuator commands."""

import carb
import numpy as np
import omni.physics.tensors as tensors
import omni.physx
from pxr import Usd, UsdUtils
from scipy.spatial.transform import Rotation

from .rolling import RollingResistance
from .usd_stage import author, body_path


class Tool:
    """Evaluate the same jaw or Shadow Hand transmission in each arm's joint order."""

    def __init__(self, desc, names):
        self.dt = desc["dt"]
        self.cols = [names.index(n) for n in desc["tool_joints"]]
        self.params = {k: np.asarray(v) for k, v in desc["jaw"].items() if v is not None}
        # One differential spring per joint equality. A tool may couple several pairs.
        self.couplings = []
        for a, b, ratio, _ in desc["constraints"]:
            if ratio is None:  # USD ball joints close the Robotiq linkages.
                continue
            j = np.zeros(len(self.cols))
            inv = 0
            for idx, coeff in ((a, 1), (b, -ratio)):
                link = desc["bodies"][idx]
                joint = link["joint"]
                j[desc["tool_joints"].index(joint["name"])] = coeff
                mass = joint["armature"] + (link["mass"] if joint["slide"] else 0)
                inv += coeff**2 / mass
            # Implicit differential spring between the two drivers.
            k, c = 25000.0, 60.0
            scale = 1 / (1 + self.dt * (c + self.dt * k) * inv)
            self.couplings.append((j, k * scale, (c + self.dt * k) * scale))

    def torque(self, control, q, v):
        p = self.params
        if "transmission" in p:
            row = p["transmission"]
            err = control[:, p["motors"]] - q @ row.T
            force = np.clip(err * p["gain"], p["lo"], p["hi"]) @ row
            if "loss" in p:
                force -= p["loss"] * np.tanh(v / p["speed"])
            return force
        gear = p["gear"]
        drive = p["k"] * control[:, p["actuator"]] - p["kp"] * (q @ gear) - p["kv"] * (v @ gear)
        force = np.clip(drive, *p["limit"])[:, None] * gear
        force += p["spring"] * (p["reference"] - q) - p["friction"] * np.tanh(v / 0.01)
        for j, k, c in self.couplings:
            force -= ((q @ j) * k + (v @ j) * c)[:, None] * j
        return force


class Dynamics:
    def __init__(self, root, desc):
        self.stage = Usd.Stage.CreateInMemory()
        author(self.stage, desc, root).close()
        self.cache = UsdUtils.StageCache.Get()
        self.sid = self.cache.Insert(self.stage).ToLongInt()
        # Every pose and velocity leaves through the tensor views. Writing
        # them back to the USD stage after each solver step changes nothing
        # in the simulation and dominated the step time.
        settings = carb.settings.get_settings()
        for key in ("updateToUsd", "updateVelocitiesToUsd", "updateParticlesToUsd"):
            settings.set_bool("/physics/" + key, False)
        self.sim = omni.physx.get_physx_simulation_interface()
        self.sim.attach_stage(self.sid)
        self.dt = desc["dt"]
        # The first physics step initializes the tensors. Count it toward
        # World's initial settling interval rather than advancing twice.
        self.sim.simulate(self.dt, 0.0)
        self.sim.fetch_results()
        self.tick = 1
        self.view = view = tensors.create_simulation_view("numpy", stage_id=self.sid)
        view.set_subspace_roots("/")
        bodies = desc["bodies"]
        roots = [b for b in bodies if b.get("fixed_root")]
        if len(roots) != 2:
            raise RuntimeError("Expected one fixed articulation per seat")
        self.robot = robot = view.create_articulation_view(
            body_path(roots[0]).replace("/white/", "/*/")
        )
        paths = ["white", "black"]
        order = [p.split("/")[2] for p in robot.prim_paths]
        if robot.count != 2 or set(order) != set(paths):
            raise RuntimeError(f"Wrong articulation roots {robot.prim_paths}")
        names = list(robot.shared_metatype.dof_names)
        self.indices = np.arange(2, dtype=np.int32)
        self.qmap = []
        self.motors = []
        for path in robot.prim_paths:
            arm = path.split("/")[2]
            links = {
                b["joint"]["name"]: b
                for b in bodies
                if "joint" in b and b["name"].startswith(arm + "/")
            }
            if set(names) != set(links):
                raise RuntimeError(f"Wrong joint names {names} for {arm}")
            self.qmap.append([links[n]["address"] for n in names])
            self.motors.append([links[n]["joint"]["ctrl"] for n in names])
            if arm == "white":
                drives = [links[n]["joint"] for n in names]  # identical bilateral drives
        self.qmap = np.asarray(self.qmap)
        self.motors = np.asarray(self.motors)
        self.tool = Tool(desc, names)
        # Rate and load actuators follow both seats. Gather by explicit ID.
        ids = desc["tool_controls"]
        self.sides = order
        self.tool_ids = np.asarray([ids[side] for side in order])
        self.tool_commands = np.zeros((2, len(desc["control"])))
        self.tool_dest = ids["white"]
        self.loss = np.array([j["loss"] for j in drives])
        self.speed = np.array([j["speed"] for j in drives])
        self.use_loss = self.loss.any()
        self.delta = self.dt * np.array([j["slew"] for j in drives])
        self.ramp = self.delta > 0
        self.use_ramp = self.ramp.any()
        self.reference = robot.get_dof_positions().copy()
        self.torques = np.zeros_like(self.qmap, dtype=np.float32)
        self.pieces = pieces = view.create_rigid_body_view("/World/pieces/*")
        self.chessmen = sorted(
            (b for b in bodies if b["name"].startswith("piece/")), key=lambda b: b["address"]
        )
        paths = [body_path(b) for b in self.chessmen]
        if not paths or set(pieces.prim_paths) != set(paths):
            raise RuntimeError("Unexpected physical chess pieces")
        self.order = [pieces.prim_paths.index(p) for p in paths]
        self.com = np.asarray([b["com"] for b in self.chessmen])
        filters = [body_path(b) for b in bodies if b["mass"] and not b["name"].startswith("piece/")]
        self.contacts = contacts = view.create_rigid_contact_view(
            "/World/pieces/*", filter_patterns=filters
        )
        if (
            contacts.sensor_count != len(paths)
            or contacts.filter_count != len(filters)
            or any(set(row) != set(filters) for row in contacts.filter_paths)
        ):
            raise RuntimeError("Incomplete Isaac piece/robot contact map")
        self.sensors = [contacts.sensor_paths.index(p) for p in paths]
        self.rolling = RollingResistance(
            view, pieces, desc["shapes"], self.chessmen, self.order, contacts
        )
        self.n = self.qmap.size
        np.testing.assert_array_equal(np.sort(self.qmap.ravel()), np.arange(self.n))
        np.testing.assert_allclose(
            robot.get_dof_positions(), np.asarray(desc["qpos"])[self.qmap], atol=0.03
        )
        np.testing.assert_allclose(
            pieces.get_transforms()[self.order, :3],
            np.reshape(desc["qpos"][self.n :], (-1, 7))[:, :3],
            atol=0.0002,
        )

    def targets(self, control, reset=False, request=None):
        target = control[self.motors].astype(np.float32)
        target[self.motors < 0] = 0
        if self.use_ramp:
            if request is not None:
                raw = request[self.motors].astype(np.float32)
                offset = target[:, self.ramp] - raw[:, self.ramp]
                target[:, self.ramp] = raw[:, self.ramp]
            if not reset:
                q = self.reference
                target[:, self.ramp] = (q + np.clip(target - q, -self.delta, self.delta))[:, self.ramp]
            self.reference[:] = target
            if request is not None:
                target[:, self.ramp] += offset
        self.robot.set_dof_position_targets(target, self.indices)

    def reset(self, control, q):
        # Between plies only. Do not set piece positions or velocities.
        self.targets(control, reset=True)
        self.torques.fill(0)
        self.robot.set_dof_actuation_forces(self.torques, self.indices)
        self.robot.set_dof_velocities(self.torques, self.indices)
        parked = q[self.qmap].astype(np.float32)
        self.robot.set_dof_positions(parked, self.indices)
        np.testing.assert_allclose(self.robot.get_dof_positions(), parked, atol=1e-6)

    def restore(self, control, q, v):
        """New stage at promotion. Reverse the free-joint conversion in step()."""
        self.reset(control, q)
        poses = q[self.n :].reshape(-1, 7)
        rot = Rotation.from_quat(poses[:, 3:], scalar_first=True)
        vel = v[self.n :].reshape(-1, 6).copy()
        vel[:, 3:] = rot.apply(vel[:, 3:])
        vel[:, :3] += np.cross(vel[:, 3:], rot.apply(self.com))
        order = np.argsort(self.order)
        indices = np.arange(len(order), dtype=np.int32)
        transforms = poses[order][:, [0, 1, 2, 4, 5, 6, 3]]
        self.pieces.set_transforms(np.ascontiguousarray(transforms, np.float32), indices)
        self.pieces.set_velocities(vel[order].astype(np.float32), indices)
        np.testing.assert_allclose(self.pieces.get_transforms()[:, :3], transforms[:, :3], atol=1e-6)

    def step(self, control, count, limits=None, request=None):
        if limits:
            limit = np.array([limits[side] for side in self.sides])
            self.tool.params["limit"] = np.stack([-limit, limit])
        if not self.use_ramp:
            self.targets(control)
        commands = self.tool_commands
        commands[:, self.tool_dest] = control[self.tool_ids]
        robot, cols = self.robot, self.tool.cols
        for _ in range(count):
            q = robot.get_dof_positions()[:, cols]
            if self.use_ramp:
                self.targets(control, request=request)
            v = robot.get_dof_velocities()
            if self.use_loss:
                self.torques[:] = -self.loss * np.tanh(v / self.speed)
            self.torques[:, cols] = self.tool.torque(commands, q, v[:, cols])
            robot.set_dof_actuation_forces(self.torques, self.indices)
            self.rolling.apply(self.pieces, self.dt)
            self.sim.simulate(self.dt, self.tick * self.dt)
            self.sim.fetch_results()
            self.tick += 1
        # Arena free joints use a wxyz quaternion, origin velocity and
        # body-local angular velocity. PhysX returns world COM velocities.
        poses = self.pieces.get_transforms()[self.order][:, [0, 1, 2, 6, 3, 4, 5]].astype(float)
        poses[:, 3:] /= np.linalg.norm(poses[:, 3:], axis=1, keepdims=True)
        rot = Rotation.from_quat(poses[:, 3:], scalar_first=True)
        velocities = self.pieces.get_velocities()[self.order].astype(float)
        velocities[:, :3] -= np.cross(velocities[:, 3:], rot.apply(self.com))
        velocities[:, 3:] = rot.inv().apply(velocities[:, 3:])
        pos, vel = np.empty(self.n), np.empty(self.n)
        pos[self.qmap] = robot.get_dof_positions()
        vel[self.qmap] = robot.get_dof_velocities()
        loads = self.contacts.get_normal_contact_force_matrix(self.dt)[self.sensors]
        touched = np.flatnonzero(np.any(loads != 0, axis=(1, 2)))
        return (
            np.r_[pos, poses.ravel()],
            np.r_[vel, velocities.ravel()],
            [self.chessmen[i]["id"] for i in touched],
        )

    def close(self):
        self.rolling = self.robot = self.pieces = self.contacts = self.view = None
        self.sim.detach_stage()
        self.cache.Erase(self.stage)
