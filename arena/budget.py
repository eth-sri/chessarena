"""One cgroup v2 budget for a subscription player, including the native CLI.

This file also runs as an isolated pre-exec check inside the CLI's transient
scope. Keep it independent of the simulator and third-party packages.
"""

import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

MEMORY_MIB = 1536
TASKS = 128
ROOT = Path("/sys/fs/cgroup")
MANAGER = "--user" if os.geteuid() else "--system"


def membership(pid):
    for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
        if line.startswith("0::/"):
            return ROOT / line.removeprefix("0::/")
    raise RuntimeError("Player budgets require cgroup v2")


def verify(group, pid, *, scope=None):
    try:
        actual = membership(pid)
    except OSError as exc:
        raise RuntimeError(f"Cannot verify player process {pid}: {exc}") from exc
    if not actual.is_relative_to(group) or (scope and actual != group / scope):
        raise RuntimeError(
            "Player process outside its budget. Use a local container engine with the "
            "same systemd manager as the harness (e.g. rootless Podman)."
        )
    try:
        quota, period = (group / "cpu.max").read_text().split()
        if quota != period or not quota.isdecimal() or int(quota) <= 0:
            raise RuntimeError("Expected one shared CPU for this player")
        for name, value in (
            ("memory.max", MEMORY_MIB * 1024**2),
            ("memory.swap.max", 0),
            ("pids.max", TASKS),
        ):
            if (group / name).read_text().strip() != str(value):
                raise RuntimeError(f"Player budget does not enforce {name}={value}")
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot verify player resource limits: {exc}") from exc


def systemctl(*args):
    return subprocess.run(
        ["systemctl", MANAGER, *args], text=True, capture_output=True, timeout=10, check=True
    ).stdout.strip()


class PlayerBudget:
    """A transient slice shared across turns, independent of the referee and other players."""

    def __init__(self):
        # A hyphen in a slice name would imply another parent slice.
        self.unit = "chess" + uuid.uuid4().hex + ".slice"
        self.group = None
        self.scope = self.unit.removesuffix(".slice") + ".scope"
        self.created = False

    def start(self):
        props = {
            "CPUQuotaPerSecUSec": 1_000_000,
            "MemoryMax": MEMORY_MIB * 1024**2,
            "MemorySwapMax": 0,
            "TasksMax": TASKS,
        }
        try:
            subprocess.run(
                [
                    "busctl",
                    MANAGER,
                    "call",
                    "org.freedesktop.systemd1",
                    "/org/freedesktop/systemd1",
                    "org.freedesktop.systemd1.Manager",
                    "StartTransientUnit",
                    "ssa(sv)a(sa(sv))",
                    self.unit,
                    "fail",
                    str(len(props)),
                    *(s for key, value in props.items() for s in (key, "t", str(value))),
                    "0",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.created = True
            # StartTransientUnit queues the job. Wait for the kernel hierarchy.
            until = time.monotonic() + 5
            while time.monotonic() < until:
                path = systemctl("show", "-p", "ControlGroup", "--value", self.unit)
                if path.startswith("/") and Path(path).name == self.unit:
                    self.group = ROOT / path.lstrip("/")
                    return
                time.sleep(0.02)
            raise RuntimeError("No cgroup for the subscription seat")
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                "Subscription matches require a systemd manager with delegated CPU, "
                "memory and PID controllers. " + (getattr(exc, "stderr", None) or str(exc))
            ) from exc

    def attach(self, pid, env):
        # Container engines can accept --cgroup-parent yet use another hierarchy.
        self.pid = pid
        # Exercise the exact launch path before the game starts.
        try:
            subprocess.run(
                self.wrap([]), env=env, check=True, capture_output=True, text=True, timeout=10
            )
        finally:
            self.end_turn()

    def wrap(self, command):
        verify(self.group, self.pid)
        # --scope preserves the restricted environment, working directory and stdio.
        # Check actual scope membership before executing any harness code.
        return [
            "systemd-run",
            MANAGER,
            "--scope",
            "--quiet",
            "--collect",
            "--description=Embodied Chess Arena player",
            "--expand-environment=no",
            "--property=KillSignal=SIGKILL",
            f"--unit={self.scope}",
            f"--slice={self.unit}",
            "--",
            sys.executable,
            "-I",
            str(Path(__file__).resolve()),
            str(self.group),
            self.scope,
            *command,
        ]

    def end_turn(self):
        # A helper may outlive the CLI, even in a different process group.
        if (self.group / self.scope).exists():
            try:
                systemctl("stop", self.scope)
            except subprocess.CalledProcessError:
                if (self.group / self.scope).exists():
                    raise

    def usage(self):
        cpu = dict(row.split() for row in (self.group / "cpu.stat").read_text().splitlines())
        counters = {
            "cpu_us": int(cpu["usage_usec"]),
            "throttled_us": int(cpu.get("throttled_usec", 0)),
            "memory_bytes": int((self.group / "memory.current").read_text()),
        }
        # Older cgroup v2 kernels lack one or both high-water marks.
        for name, key in (("memory.peak", "memory_peak_bytes"), ("pids.peak", "tasks_peak")):
            if (self.group / name).exists():
                counters[key] = int((self.group / name).read_text())
        return counters

    def close(self):
        if self.created:
            systemctl("stop", self.unit)
            self.created = False


if __name__ == "__main__":
    verify(Path(sys.argv[1]), "self", scope=sys.argv[2])
    if len(sys.argv) > 3:
        os.execv(sys.argv[3], sys.argv[3:])
