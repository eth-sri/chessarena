"""Isaac Sim host adapter. Only the isolated Python 3.12 workers import Kit."""

import os
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .physx_drives import drive_parameters, references

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / ".tools/isaac"
SETUP_HINT = "Install Isaac Sim in .tools/isaac and accept the NVIDIA EULA as described in README.md"


def interpreter():
    return Path(os.environ.get("ARENA_ISAAC_PYTHON", KIT / "bin/python")).absolute()


def configured():
    accepted = os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() == "YES"
    python = interpreter()
    return accepted and python.is_file() and os.access(python, os.X_OK)


class Worker:
    def __init__(self, directory, role):
        # Kit is a host process. Keep harness and model credentials out of it.
        names = (
            "PATH",
            "HOME",
            "USER",
            "LANG",
            "LC_ALL",
            "TMPDIR",
            "XDG_RUNTIME_DIR",
            "VK_ICD_FILENAMES",
            "CUDA_VISIBLE_DEVICES",
        )
        env = {k: os.environ[k] for k in names if k in os.environ}
        env.update(
            PYTHONPATH=str(ROOT),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            OMNI_KIT_ACCEPT_EULA="YES",
        )
        icd = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
        if icd.is_file():
            env.setdefault("VK_ICD_FILENAMES", str(icd))
        self.log = directory / f"{role}.log"
        self.name = role
        parent, child = socket.socketpair()
        with parent, child, self.log.open("wb") as log:
            fd = child.fileno()
            self.process = subprocess.Popen(
                [interpreter(), "-u", "-m", "arena.kit.worker", str(fd), directory, role],
                cwd=ROOT,
                env=env,
                pass_fds=(fd,),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            self.pipe = Connection(parent.detach())
        try:
            # A cold NVIDIA pipeline cache can take several minutes to build.
            self.version = self.receive(timeout=600)
        except BaseException:
            self.close()
            raise

    def receive(self, timeout=180):
        if not self.pipe.poll(timeout):
            raise RuntimeError(f"Isaac Sim {self.name} stopped responding")
        try:
            ok, value = self.pipe.recv()
        except (OSError, EOFError) as exc:
            with self.log.open("rb") as f:
                f.seek(max(0, self.log.stat().st_size - 2000))
                tail = f.read().decode(errors="replace")
            raise RuntimeError(f"Isaac Sim {self.name} exited. {tail}") from exc
        if not ok:
            raise RuntimeError(f"Isaac Sim {self.name} failed. {value}")
        return value

    def call(self, action, *args):
        self.pipe.send((action, args))
        return self.receive(timeout=600 if action == "frame" else 180)

    def close(self):
        try:
            self.pipe.send(("close", ()))
        except (OSError, EOFError):
            pass
        self.pipe.close()
        try:
            self.process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class Isaac:
    def __init__(self, world):
        from .isaac_scene import export_scene, write

        if not configured():
            raise RuntimeError(SETUP_HINT)
        self.world = world
        self.kp = drive_parameters(world)[0]
        self.files = TemporaryDirectory(prefix="arena-isaac-")
        self.directory = Path(self.files.name)
        self.physics = self.camera = self.camera_files = None
        self.jaw_limits = None
        self.contacts = set()
        try:
            write(self.directory / "scene.json", export_scene(self.directory, world))
            self.physics = Worker(self.directory, "physics")
            self.version = self.physics.version
        except BaseException:
            self.close()
            raise

    def step(self, n):
        d, m = self.world.data, self.world.model
        extra = int(d.time == 0.0)
        target = references(self.world, self.kp)
        # Keep the original SO-101 position command for the worker's slew limiter.
        arm = self.world.arms["white"]
        request = d.ctrl if arm.small else None
        pos, vel, touched = self.physics.call("step", target, n - extra, self.jaw_limits, request)
        d.qpos[:], d.qvel[:] = pos, vel
        d.time += n * m.opt.timestep
        self.contacts = set(touched)
        self.world.derive()

    def limit_jaws(self, limits):
        self.jaw_limits = limits

    def restore(self):
        d = self.world.data
        self.physics.call("restore", d.ctrl, d.qpos, d.qvel)
        self.contacts.clear()

    def reset_arms(self):
        d = self.world.data
        self.physics.call("reset", d.ctrl, d.qpos)
        self.contacts.clear()

    def touched(self):
        return self.contacts

    def take_camera(self, previous):
        """Keep only the visual stage warm between identical setups."""
        if (
            self.world.setup != previous.world.setup
            or self.world.promotions != previous.world.promotions
            or self.camera is not None
        ):
            raise ValueError("Renderer handoff requires the same arena")
        self.camera, previous.camera = previous.camera, None
        self.camera_files, previous.camera_files = previous.camera_files, None

    def image(self, camera, width, height):
        if self.camera is None:
            self.camera = Worker(self.directory, "rtx")
            self.camera_files, self.files = self.files, None
        w = self.world
        m, d = w.model, w.data
        i = m.cam(camera).id
        focal = height / (2 * np.tan(np.deg2rad(m.cam_fovy[i]) / 2))
        rotation = Rotation.from_matrix(d.cam_xmat[i].reshape(3, 3)).as_quat(scalar_first=True)
        pose = np.r_[d.cam_xpos[i], rotation]
        pixels = self.camera.call(
            "frame",
            width,
            height,
            focal,
            pose,
            np.c_[d.xpos, d.xquat],
            (m.light_dir[1], m.light_diffuse[1]),
        )
        return Image.fromarray(pixels)

    def close(self):
        for worker in (self.camera, self.physics):
            if worker:
                worker.close()
        self.camera = self.physics = None
        for files in (self.files, self.camera_files):
            if files is not None:
                files.cleanup()
