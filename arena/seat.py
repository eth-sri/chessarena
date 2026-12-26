"""A temporary, non-root, offline container per colour. No host shell execution."""

import hashlib
import json
import math
import os
import select
import selectors
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import antigravity, messages, muse, subscription
from .budget import MEMORY_MIB, TASKS, PlayerBudget
from .game import prompt
from .gateway import Inference, gateway
from .sim import ClockExpired, SeatLost, ToolDisconnected
from .traces import ApiTurn

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "localhost/chess-arena:1"
TOOL_TIMEOUT_S = 24 * 3600
# Claude Code drops its last output if nobody reads it for 30 seconds. A slow simulator
# leaves little time to read, so take everything that is waiting at once.
PIPE_BYTES = 1 << 20
# Snap's Docker daemon disallows the OCI NoNewPrivileges transition before
# exec. Install the identical Linux flag *inside* each trusted process before
# it can run any untrusted CLI, then verify it. Never retry without the flag.
GUARD = [
    "python",
    "-I",
    "-c",
    "import ctypes,os,sys; lib=ctypes.CDLL(None); "
    "assert lib.prctl(38,1,0,0,0)==0 and lib.prctl(39,0,0,0,0)==1; "
    "os.execvp(sys.argv[1],sys.argv[1:])",
]


def snap_docker(engine):
    return engine == "docker" and shutil.which(engine).startswith("/snap/")


@dataclass(frozen=True)
class Player:
    provider: str
    model: str
    effort: str | None = None
    endpoint: str | None = None
    auth: str = "api"
    temperature: float | None = None
    top_p: float | None = None

    def __post_init__(self):
        if self.provider == "muse":
            muse.validate(self.model, self.endpoint)
        if self.auth not in ("subscription", "api"):
            raise ValueError("Unsupported authentication method")
        if self.auth == "subscription" and (self.endpoint or self.provider not in ("codex", "claude")):
            raise ValueError("Subscription players only use their native CLI login")

    @property
    def sampling(self):
        return {
            k: v for k, v in (("temperature", self.temperature), ("top_p", self.top_p)) if v is not None
        }

    @property
    def label(self):
        return f"{self.provider}:{self.model}"

    @classmethod
    def parse(cls, value, effort=None):
        provider, _, model = value.partition(":")
        if (
            not model
            or provider not in ("codex", "claude", "antigravity")
            or model.startswith("-")
            or not model.isprintable()
        ):
            raise ValueError("Specify codex:MODEL, claude:MODEL or antigravity:MODEL")
        return cls(provider, model, effort)


def invoke(turn, conn):
    # Bound the whole frame, including a client that continually drips bytes.
    left = turn.deadline - turn.now() if hasattr(turn, "deadline") else 0.4
    until = time.monotonic() + max(0, min(0.4, left))
    try:
        line = bytearray()
        while len(line) < 8193 and b"\n" not in line:
            remaining = until - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            conn.settimeout(remaining)
            chunk = conn.recv(8193 - len(line))
            if not chunk:
                break
            line.extend(chunk)
        if len(line) > 8192 or not line.endswith(b"\n"):
            raise ValueError("Invalid frame")
        name, args = json.loads(line)
        json.dumps(args, allow_nan=False)
    except (ValueError, TypeError, OverflowError, RecursionError, OSError):
        reply = {"error": "Expected a short JSON tool request"}
    else:
        # An old request may still be queued after its client has gone away.
        # POLLHUP detects a closed peer even when request bytes were buffered.
        peer = select.poll()
        peer.register(conn, 0)
        turn.world.disconnected = lambda: bool(peer.poll(0))
        try:
            if turn.world.disconnected():
                return
            reply = turn.call(name, args)
        except ToolDisconnected:
            # A partially executed motion stays at its last commanded setpoint.
            turn.game.log("tool_cancelled", side=turn.side, tool=name, elapsed_s=turn.elapsed())
            return
        finally:
            turn.world.disconnected = None
    try:
        conn.settimeout(0.4)
        conn.sendall(json.dumps(reply, allow_nan=False).encode() + b"\n")
    except OSError:
        pass


class Seat:
    def __init__(self, engine, image, side, player, setup, limits, directory):
        self.engine = engine
        self.name = "chess-" + side + "-" + uuid.uuid4().hex[:12]
        self.directory = directory
        self.player = player
        self.side = side
        self.label = player.label
        self.session = None
        self.reset_at = 0
        self.rules = prompt(setup, side, limits)
        if player.provider == "antigravity":
            self.rules += (
                '\n\nFor direct MCP calls use call_mcp_tool with ServerName "arm", ToolName and Arguments. '
                "If an observation returns a file:/// path, use read_file on the absolute "
                "path without the file:// prefix to see the image."
            )
        self.subscribed = player.auth == "subscription"
        self.budget = PlayerBudget() if self.subscribed else None
        if self.subscribed:
            self.rules += subscription.WORKSPACE
            # Trusted CLI working directory is separate from the mounted socket folder.
            self.work = self.directory / "harness"
            self.work.mkdir(mode=0o700)
        self.inference = (
            None
            if player.provider == "demo" or self.subscribed
            else Inference(
                player.provider,
                player.model,
                player.endpoint or side,
                player.effort,
                sampling=player.sampling,
            )
        )
        self.details = dict(
            engine=engine,
            image=image,
            harness=player.provider,
            model=player.model,
            effort=player.effort,
            auth=player.auth if player.provider != "demo" else "demo",
            **player.sampling,
            resources=dict(
                scope="harness_and_container" if self.subscribed else "container",
                cpus=1,
                memory_mib=MEMORY_MIB,
                swap_mib=0,
                tasks=TASKS,
            ),
        )
        link = self.directory / "link"
        link.mkdir(mode=0o755)
        link.chmod(0o755)
        files = {ROOT / "player" / name: name for name in ("entry.py", "mcp_stdio.py", "arm.py")}
        if player.provider == "demo":
            files[ROOT / "examples/demo.py"] = "demo.py"
        else:
            if player.provider == "antigravity":
                cli = antigravity.executable()
            elif player.provider == "muse":
                cli = muse.executable()
            else:
                cli = shutil.which(player.provider)
            if cli is None:
                raise RuntimeError(f"Install the standalone {player.provider} CLI")
            exe = Path(cli).resolve()
            with exe.open("rb") as stream:
                self.details["executable_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            if self.subscribed:
                self.executable = str(exe)
                files[ROOT / "player/workspace.py"] = "workspace.py"
            else:
                files[exe] = player.provider
            if player.provider == "codex" and not self.subscribed:
                for name in ("codex-code-mode-host", "codex-exec-server"):
                    if exe.with_name(name).is_file():
                        files[exe.with_name(name)] = name
        self.cmd = [
            engine,
            "run",
            "--detach",
            "--rm",
            "--name",
            self.name,
            "--pull=never",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=1000:1000",
            "--cpus=1",
            f"--memory={MEMORY_MIB}m",
            f"--memory-swap={MEMORY_MIB}m",
            f"--pids-limit={TASKS}",
            "--ulimit",
            "nofile=512:512",
            "--ulimit",
            "core=0:0",
            "--tmpfs=/play:rw,nosuid,nodev,size=384m,mode=1777",
            "--tmpfs=/tmp:rw,nosuid,nodev,size=64m,mode=1777",
            "--shm-size=32m",
            "--env=HOME=/play/home",
            "--env=CODEX_HOME=/play/home/.codex",
            "--env=OPENBLAS_NUM_THREADS=1",
            "--env=PYTHONDONTWRITEBYTECODE=1",
            "--env=PYTHONPATH=/opt",
            "--volume",
            f"{link}:/link:ro",
        ]
        if snap_docker(engine):
            self.cmd.remove("--security-opt=no-new-privileges")
        if engine == "podman":
            # Podman copies the host's proxy variables into a container by default.
            self.cmd += ["--userns=keep-id:uid=1000,gid=1000", "--http-proxy=false"]
        if self.budget:
            self.cmd.append("--cgroup-parent=" + self.budget.unit)
        for src, name in files.items():
            if snap_docker(engine) and any(part.startswith(".") for part in src.parts):
                src = Path(shutil.copy(src, directory / name))
            self.cmd += ["--volume", f"{src}:/opt/{name}:ro"]
        self.cmd += [image, *GUARD, "tini", "--", "sleep", "infinity"]

    def command(self, *a):
        return subprocess.run(
            [self.engine, *a], capture_output=True, text=True, timeout=20, check=True
        ).stdout

    def start(self):
        try:
            if self.budget:
                # A system daemon would create a separate top-level slice with the same name.
                if self.engine == "docker" and os.geteuid():
                    security = self.command("info", "--format", "{{json .SecurityOptions}}")
                    if "name=rootless" not in (json.loads(security) or []):
                        raise RuntimeError(
                            "A user subscription harness cannot share its budget with "
                            "system Docker. Use rootless Podman."
                        )
                self.budget.start()
            subprocess.run(self.cmd, capture_output=True, text=True, timeout=30, check=True)
            if self.budget:
                pid = self.command("inspect", "--format", "{{.State.Pid}}", self.name)
                self.budget.attach(int(pid), subscription.environment())
            self.details["image_id"] = self.command(
                "inspect", "--format", "{{.Image}}", self.name
            ).strip()
            self.command(
                "exec",
                self.name,
                *GUARD,
                "sh",
                "-ec",
                "mkdir -p /play/home/.codex && git init -q /play/repo && "
                'test -z "$(ls /sys/class/net | grep -vx lo)" && '
                "test $(id -u) != 0 && test -r /opt/entry.py && python -c 'import arm'",
            )
            self.command("pause", self.name)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to initialise offline {self.side} seat: {e.stderr}") from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"Failed to initialise offline {self.side} seat: "
                f"{self.engine} did not answer within {e.timeout:g} s"
            ) from e

    def lost(self):
        """Whether this seat's container is gone while the engine itself still answers."""
        try:
            self.command("info")
            state = subprocess.run(
                [self.engine, "inspect", "--format", "{{.State.Status}}", self.name],
                capture_output=True,
                text=True,
                timeout=20,
            )
        except (OSError, subprocess.SubprocessError):
            # An unhealthy engine is an infrastructure failure, never the player's loss.
            return False
        if state.returncode:
            # Only an explicit "missing" response identifies a removed seat.
            # I/O, permissions and other inspect failures are infrastructure errors.
            reason = (state.stderr or "").lower()
            return self.name in reason and ("no such container" in reason or "no such object" in reason)
        return state.stdout.strip() in {"exited", "dead", "stopped"}

    def cleanup(self, turn):
        try:
            if self.budget:
                self.budget.end_turn()
                turn.game.log("resources", side=self.side, **self.budget.usage())
        finally:
            if turn.exploring:
                # Keep the workspace, but no old tool client may reach the live arm.
                try:
                    self.command(
                        "exec", self.name, *GUARD, "python", "-I", "/opt/entry.py", "--end-exploration"
                    )
                finally:
                    self.command("pause", self.name)
            elif turn.end is None and turn.now() >= turn.deadline:
                self.close()
            else:
                self.command("pause", self.name)

    def close(self):
        try:
            subprocess.run(
                [self.engine, "rm", "-f", self.name],
                timeout=20,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        finally:
            if self.budget:
                self.budget.close()

    def play(self, turn, message):
        if turn.side != self.side:
            raise RuntimeError("Wrong seat")
        request = dict(
            side=self.side,
            provider=self.player.provider,
            model=muse.CLI_MODEL if self.player.provider == "muse" else self.player.model,
            effort=self.player.effort,
            session=self.session,
            exploring=turn.exploring,
            message=message,
            rules=self.rules,
        )
        if math.isfinite(turn.deadline):
            # Let the host terminate the turn before a CLI can retry a slow tool.
            # The clock can stand still during a call, so no timeout follows from it.
            request["tool_timeout_s"] = TOOL_TIMEOUT_S
        path = self.directory / "link" / "arm"
        trace = None
        if self.inference:
            ply = 0 if turn.exploring else turn.game.plies + 1
            trace = ApiTurn(turn.game.output, self.side, ply, self.player.provider)
        try:
            with (
                socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as arm,
                gateway(
                    path.with_name("inference"),
                    self.inference,
                    lambda counts: turn.game.log("usage", side=self.side, **counts),
                    trace,
                    on_message=messages.writer(turn) if self.inference else None,
                ),
            ):
                arm.bind(str(path))
                path.chmod(0o666)
                arm.listen(8)
                outcome = None
                try:
                    try:
                        self.command("unpause", self.name)
                        response = self.execute(arm, request, turn)
                    except (ClockExpired, subscription.FiveHourLimit):
                        raise
                    except Exception as exc:
                        # The workspace shell can kill its own container. That forfeits
                        # the game. It must not become an unrated infrastructure abort.
                        if self.lost():
                            raise SeatLost(f"The {self.side} player's container is gone") from exc
                        raise
                except BaseException as exc:
                    outcome = exc
                    raise
                finally:
                    try:
                        self.cleanup(turn)
                    except Exception as exc:
                        # Cleanup can never replace a flag fall, a lost seat or the
                        # original failure. After a normal return, a container the
                        # player destroyed leaves the move to the referee. The next
                        # turn on this seat raises SeatLost.
                        if outcome is None and not self.lost():
                            raise
                        try:
                            turn.game.log("cleanup_error", side=self.side, error=str(exc)[:500])
                        except Exception:
                            pass
        finally:
            path.unlink(missing_ok=True)
        self.remember(turn, response["session"])

    def remember(self, turn, thread):
        session = str(uuid.UUID(thread))
        if self.session is not None and session != self.session:
            raise RuntimeError("Harness changed threads")
        self.session = session
        turn.game.log("session", side=self.side, thread=session)

    def execute(self, arm, request, turn):
        # Process tools on the main thread: the GL context is thread-affine.
        cmd = [
            self.engine,
            "exec",
            "-i",
            "--workdir=/play/repo",
            self.name,
            *GUARD,
            "python",
            "/opt/entry.py",
        ]
        events = None
        options = {}
        if self.subscribed:
            events = subscription.Events(request, turn.game.log, messages.writer(turn))
            harness = subscription.command(
                self.executable, request, [*cmd[:-1], "/opt/mcp_stdio.py", "--workspace"]
            )
            cmd = self.budget.wrap(harness)
            env = subscription.environment()
            if self.player.provider == "claude":
                env["MCP_TOOL_TIMEOUT"] = str(1000 * request["tool_timeout_s"])
                # Otherwise a call ends after 30 silent minutes. Zero turns this off.
                env["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] = "0"
            options = {"env": env, "cwd": self.work, "start_new_session": True}
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL if events else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pipesize=PIPE_BYTES,
            **options,
        )
        output = bytearray()
        error = bytearray()
        pending_tool = None
        interrupt_cli = not events and turn.exploring and self.player.provider == "claude"
        try:
            if not events:
                proc.stdin.write(json.dumps(request).encode() + b"\n")
                if interrupt_cli:
                    # The container entrypoint can interrupt its own Claude child.
                    # Signalling the host's exec process would only stop the relay.
                    proc.stdin.flush()
                else:
                    proc.stdin.close()
            with selectors.DefaultSelector() as selector:
                selector.register(arm, selectors.EVENT_READ)
                selector.register(proc.stdout, selectors.EVENT_READ, output)
                selector.register(proc.stderr, selectors.EVENT_READ, error)
                while len(selector.get_map()) > 1 or proc.poll() is None:
                    # A tool call, even a promotion choice, never stops the clock.
                    turn.world.check_clock()
                    delay = 0.04
                    if hasattr(turn, "advance_idle"):
                        turn.advance_idle(poll=True)
                        delay = max(0, min(delay, turn.cursor + 0.04 - turn.now()))
                    delay = min(delay, max(0, turn.deadline - turn.now()))
                    for key, _ in selector.select(delay):
                        if key.fileobj is arm:
                            # On timeout, keep the request open until the harness exits.
                            # An early EOF can trigger a retry on the expired turn.
                            pending_tool, _ = arm.accept()
                            invoke(turn, pending_tool)
                            pending_tool.close()
                            pending_tool = None
                            continue
                        chunk = os.read(key.fd, PIPE_BYTES)
                        if not chunk:
                            selector.unregister(key.fileobj)
                        else:
                            if events and key.data is output:
                                events.feed(chunk)
                                continue
                            key.data.extend(chunk)
                            del key.data[:-16384]
            status = proc.wait()
            if events:
                events.feed(b"\n")
                response = events.result(status, error.decode(errors="replace"))
            elif status != 0:
                raise RuntimeError(
                    f"{self.label} harness failed: {error.decode(errors='replace')[-2500:]}"
                )
            else:
                # entry.py sends the session ID at startup so a practice timeout
                # can resume it. A successful exit requires the final result event.
                response = json.loads(output)
            turn.complete()
            return response
        except ClockExpired:
            # The first turn can time out mid-generation. Resume its original thread
            # using the ID emitted at initialization, before a final response exists.
            if turn.exploring:
                # Stop accepting commands immediately. Let a native CLI flush the
                # transcript of completed tools before reaping its process tree.
                if self.inference:
                    # Prevent a failed practice tool from triggering a new paid
                    # generation while the container is being stopped.
                    (self.directory / "link/inference").unlink(missing_ok=True)
                arm.close()
                if (events or interrupt_cli) and proc.poll() is None:
                    try:
                        if interrupt_cli:
                            proc.stdin.write(b"\x03")
                            proc.stdin.close()
                        else:
                            os.killpg(proc.pid, signal.SIGINT)
                        proc.wait(timeout=1)
                    except (BrokenPipeError, ProcessLookupError, subprocess.TimeoutExpired):
                        pass
                if events and events.session:
                    self.remember(turn, events.session)
                elif not events and b"\n" in output:
                    self.remember(turn, json.loads(output)["session"])
            raise
        finally:
            if events:
                self.reset_at = max(self.reset_at, events.reset_at)
            if proc.poll() is None:
                if events:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc.kill()
            proc.wait()
            if pending_tool is not None:
                pending_tool.close()
            if proc.stdin:
                proc.stdin.close()
            proc.stdout.close()
            proc.stderr.close()


@contextmanager
def seats(players, setup, limits, engine="podman", image=IMAGE):
    if engine not in ("podman", "docker") or not shutil.which(engine):
        raise ValueError("A working Podman or Docker installation is required")
    with ExitStack() as stack:
        result = {}
        for side, player in players.items():
            base = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(
                        prefix="chess-", dir=Path.home() if snap_docker(engine) else "/tmp"
                    )
                )
            )
            seat = Seat(engine, image, side, player, setup, limits, base)
            stack.callback(seat.close)
            seat.start()
            result[side] = seat
        yield result
