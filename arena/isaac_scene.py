"""Export the arena's rigid bodies and visible meshes for the Isaac Sim workers."""

import json
from dataclasses import asdict

import mujoco as mj
import numpy as np
from PIL import Image

from .geometry import triangles
from .grippers import JawDrive, constraints
from .hand import HandDrives
from .physx_drives import drive_parameters, friction_speed
from .renderer import surface_table


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def write(file, data):
    file.write_text(json.dumps(data, allow_nan=False, default=plain, indent=1) + "\n")


def export_scene(root, w):
    m, d = w.model, w.data
    motors = {int(a) for arm in w.arms.values() for a in arm.a}
    kp, damping, limits, loss, slew = drive_parameters(w)
    bodies = []
    for i in range(m.nbody):
        body = m.body(i)
        b = dict(
            id=i,
            name=body.name,
            parent=m.body_parentid[i],
            pos=m.body_pos[i],
            quat=m.body_quat[i],
            mass=m.body_mass[i],
            inertia=m.body_inertia[i],
            com=m.body_ipos[i],
            principal=m.body_iquat[i],
            start=d.xpos[i],
            rotation=d.xquat[i],
        )
        j = m.body_jntadr[i]
        if j >= 0:
            b["address"] = m.jnt_qposadr[j]
        if j >= 0 and i not in w.ids:
            axis = m.jnt_axis[j]
            if m.jnt_pos[j].any() or m.body_jntnum[i] != 1:
                raise ValueError("Expected one joint at the link origin")
            a = mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, m.joint(j).name)
            if a not in motors:
                a = -1
            dof = m.jnt_dofadr[j]
            b["joint"] = dict(
                name=m.joint(j).name.split("/")[-1],
                axis=axis,
                slide=m.jnt_type[j] == mj.mjtJoint.mjJNT_SLIDE,
                initial=d.qpos[m.jnt_qposadr[j]],
                limits=m.jnt_range[j],
                armature=m.dof_armature[dof],
                stiffness=kp[a] if a >= 0 else 0,
                damping=damping[a] if a >= 0 else m.dof_damping[dof],
                limit=limits[a] if a >= 0 else 0,
                slew=slew[a] if a >= 0 else 0,
                loss=loss[a] if a >= 0 else 0,
                speed=friction_speed(loss[a], m.dof_armature[dof], m.opt.timestep) if a >= 0 else 1,
                ctrl=a,
            )
        if i and not b["mass"] and np.any(m.geom_contype[m.geom_bodyid == i]):
            # A massless fixed base with collision geometry (UR5e, PiPER)
            # is a fixed articulation root. It has no free or moving DOF.
            if m.body_mass[b["parent"]] or j >= 0:
                raise ValueError("Unexpected massless moving collision link")
            b.update(mass=1.0, inertia=[0.01] * 3)
        if b["mass"] and i not in w.ids:
            parent = b["parent"]
            while parent and not bodies[parent]["mass"]:
                parent = bodies[parent]["parent"]
            b["fixed_root"] = parent == 0
        bodies.append(b)
    shapes = []
    arrays = {}
    finishes = surface_table(m)[:, 4]
    for i in range(m.ngeom):
        visible = bool(m.geom_rgba[i, 3])
        collision = bool(m.geom_contype[i])
        if not (visible or collision):
            continue
        mat = m.geom_matid[i]
        kind = mj.mjtGeom(m.geom_type[i]).name.removeprefix("mjGEOM_").lower()
        s = dict(
            id=i,
            body=m.geom_bodyid[i],
            name=m.geom(i).name,
            kind=kind,
            pos=m.geom_pos[i],
            quat=m.geom_quat[i],
            size=m.geom_size[i],
            mu=m.geom_friction[i, 0],
            collision=collision,
            visible=visible,
        )
        if visible:
            colour = m.mat_rgba[mat, :3] if mat >= 0 else m.geom_rgba[i, :3]
            p, n, uv, f = triangles(m, i)
            finish, spec, *repeat = finishes[i]
            texture = {1: "interior", 2: "wood", 3: "floor"}.get(finish)
            if texture in ("wood", "floor"):
                xyz = p @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
                uv = (
                    (xyz[:, :2] + xyz[:, 2, None] * [0.87, 0.74])
                    / 0.89
                    * ([0.8, 1.6] if texture == "wood" else repeat)
                )
            s.update(colour=colour, finish=finish, specular=spec, texture=texture)
            arrays[f"p{i}"] = p.astype("f")
            arrays[f"n{i}"] = n.astype("f")
            arrays[f"f{i}"] = f.astype("i")
            if texture:
                arrays[f"u{i}"] = uv.astype("f")
        if collision and kind == "mesh":
            idx = m.geom_dataid[i]
            v = m.mesh_vertadr[idx]
            arrays[f"c{i}"] = m.mesh_vert[v : v + m.mesh_vertnum[idx]]
        shapes.append(s)
    for name in ("interior", "wood", "floor"):
        i = m.texture(name).id
        h, width = map(int, (m.tex_height[i], m.tex_width[i]))
        offset = m.tex_adr[i]
        a = m.tex_data[offset : offset + h * width * 3].reshape(h, width, 3)
        Image.fromarray(a[::-1]).save(root / (name + ".png"))
    np.savez(root / "geometry.npz", **arrays)
    tool = w.arms["white"]
    hand = [j for j in tool.joint_ids if m.joint(j).name not in tool.chain.names]
    if tool.hand:
        drive = HandDrives(m, np.array(hand), tool.f)
    else:
        drive = JawDrive(m, hand, tool.f[0])
    links = [b["id"] for b in bodies if b["name"].startswith("white/")]
    return dict(
        setup=asdict(w.setup),
        dt=m.opt.timestep,
        lights=list(zip(m.light_dir, m.light_diffuse)),
        bodies=bodies,
        shapes=shapes,
        jaw=vars(drive),
        tool_controls={side: arm.f for side, arm in w.arms.items()},
        tool_joints=[m.joint(j).name.split("/")[-1] for j in hand],
        constraints=list(constraints(m, links)),
        exclusions=[(sig >> 16, sig & 65535) for sig in m.exclude_signature],
        qpos=d.qpos,
        control=d.ctrl,
    )
