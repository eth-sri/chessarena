"""Serve one physics or camera process over a private pipe. No player or network sockets."""

import json
import sys
import traceback
from importlib.metadata import version
from multiprocessing.connection import Connection
from pathlib import Path

from .boot import boot_physics, boot_renderer


def serve(pipe, root, render):
    desc = json.loads((root / "scene.json").read_text())
    app = boot_renderer() if render else boot_physics()
    service = None
    try:
        if render:
            from .camera import Camera

            service = Camera(root, desc, app)
            actions = {"frame": service.frame}
        else:
            from .dynamics import Dynamics

            service = Dynamics(root, desc)
            actions = {"step": service.step, "reset": service.reset, "restore": service.restore}
        pipe.send((True, version("isaacsim")))
        while True:
            action, args = pipe.recv()
            if action == "close":
                break
            pipe.send((True, actions[action](*args)))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send((False, traceback.format_exc()))
    finally:
        pipe.close()
        if service is not None:
            service.close()
        app.close()


if __name__ == "__main__":
    _, channel, directory, role = sys.argv
    sys.argv = sys.argv[:1]
    serve(Connection(int(channel)), Path(directory), role == "rtx")
