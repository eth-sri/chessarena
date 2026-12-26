"""Turn clock, unprivileged tool boundary and audited physical adjudication."""

import base64
import importlib.metadata
import inspect
import json
import math
import os
import platform
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.pgn
import mujoco

from . import judge
from .config import Setup
from .idle import IdlePhysics
from .robot_info import robot_instructions
from .rules import MAX_OVERHANG_DIAMETER_FRACTION, MAX_OVERHANG_MM, SIDES, Referee, Result
from .sim import (
    SETTLE_MAX_S,
    SETTLE_MIN_S,
    SETTLE_SAMPLE_S,
    SETTLE_WINDOW_S,
    ClockExpired,
    CommandRejected,
    SeatLost,
    World,
)
from .usage import save_usage

PROMPTS = Path(__file__).resolve().parents[1] / "PROMPTS.md"
START = "Your move. Start the game."
WAKE = "Your opponent made a move."
# Log a stopped clock when a command arrives with more idle time than this left to simulate.
PAUSE_NOTICE_S = 1.0


@dataclass(frozen=True)
class Limits:
    seconds: float = 1800
    increment: float = 0
    max_plies: int = 0
    exploration_seconds: float = 900

    def __post_init__(self):
        if (
            not 0 < self.seconds <= 86400
            or not 0 <= self.increment <= 3600
            or not 0 <= self.max_plies <= 2000
            or not 0 <= self.exploration_seconds <= 86400
        ):
            raise ValueError("Invalid game clock, exploration allowance or ply cap")


def exploration_message(seconds):
    """First user message, shared by both colours before competitive play."""
    _, heading, rest = PROMPTS.read_text(encoding="utf-8").partition("\n## Exploration\n")
    text, end, _ = rest.partition("\n## White\n")
    if not heading or not end or "15 minutes" not in text:
        raise ValueError("Expected an Exploration section with '15 minutes' before White")
    value, unit = (seconds / 60, "minute") if seconds % 60 == 0 else (seconds, "second")
    duration = f"{value:g} {unit}" + ("" if value == 1 else "s")
    return text.strip().replace("15 minutes", duration)


def prompt(setup, side, limits):
    """Render the White section for either seat, disclosing only its own hardware and game rules."""
    if side not in SIDES:
        raise ValueError("Unknown player colour")
    _, white, text = PROMPTS.read_text(encoding="utf-8").partition("\n## White\n")
    if not white:
        raise ValueError("PROMPTS.md must contain a White section")
    before, robot, rest = text.partition("\n### Your robot\n")
    _, controls, after = rest.partition("\n### Physical Controls\n")
    if not robot or not controls:
        raise ValueError("Expected Your robot before Physical Controls in PROMPTS.md")
    text = before + robot + robot_instructions(getattr(setup, side)) + "\n" + controls + after

    def seconds(value):
        return f"{value:g} second" + ("" if value == 1 else "s")

    cap = "There is no additional move cap."
    changes = {
        "You play white": f"You play {side}",
        "1800 seconds for the game plus 0 seconds": (
            f"{seconds(limits.seconds)} for the game plus {seconds(limits.increment)}"
        ),
        cap: cap,
    }
    if limits.max_plies:
        unit = "ply" if limits.max_plies == 1 else "plies"
        changes[cap] = f"A draw is recorded after {limits.max_plies} {unit} if still playing."
    for field, value in changes.items():
        if text.count(field) != 1:
            raise ValueError(f"Expected exactly one {field!r} in the White section of PROMPTS.md")
        text = text.replace(field, value)
    return text.strip()


class Turn:
    def __init__(self, game):
        self.game = game
        self.world = game.world
        self.exploring = game.explorer is not None
        self.side = game.explorer or game.ref.side
        self.arm = self.world.arms[self.side]
        self.light_start = self.world.light_time
        self.now = self.world.clock.now
        self.start = self.now()
        self.paused_before = self.world.clock.paused
        self.blocked_s = 0.0
        self.idle_steps = 0
        self.idle = IdlePhysics(self.world)
        budget = game.limits.exploration_seconds if self.exploring else game.banks[self.side]
        self.deadline = self.start + budget
        self.world.deadline = self.deadline
        self.end = None
        self.promotion = "q"
        self.calls = 0

    def elapsed(self):
        end = self.end if self.end is not None else self.now()
        return min(end, self.deadline) - self.start

    def paused(self):
        """Arena delays so far in this turn. They are never on the player's clock."""
        return self.world.clock.paused - self.paused_before

    @property
    def cursor(self):
        # Derive this from integer ticks. Adding small intervals to an absolute
        # monotonic time can lose a tick depending on the solver batch size.
        return self.start + self.blocked_s + self.idle_steps * self.world.tick_seconds

    @contextmanager
    def blocking(self, *, motion=False):
        """Don't simulate blocking work twice as idle time."""
        began = self.now()
        if motion:
            self.idle.wake()
            self.world.motion_slack = None
            self.world.motion_origin = began - self.world.data.time
        try:
            yield
        finally:
            self.world.motion_origin = None
            self.blocked_s += self.now() - began

    def catch_up(self):
        """Simulate the wait before a command. A real-time host has almost none left to do here.

        The player already paid for this time while it passed, so the clock
        stands still however long the solver needs.
        """
        received = self.now()
        # Log a stopped clock, but keep brief delays out of the log.
        notice = received - self.cursor > PAUSE_NOTICE_S
        if notice:
            self.game.log("clock_pause", side=self.side, elapsed_s=round(self.elapsed(), 4))
        try:
            with self.world.clock.hold():
                self.advance_idle(received)
        finally:
            if notice:
                self.game.log(
                    "clock_resume",
                    side=self.side,
                    elapsed_s=round(self.elapsed(), 4),
                    paused_s=round(self.paused(), 4),
                )

    def advance_idle(self, now=None, *, poll=False):
        """Integrate the time between commands, keeping fractional steps across calls."""
        if self.end is not None and now is None:
            return
        now = self.now() if now is None else now
        dt = self.world.tick_seconds
        n = int((min(now, self.deadline) - self.cursor + 1e-9) / dt)
        if poll:
            # Give the socket and both harness pipes a chance to run every 50 ms.
            n = min(n, 25)
        while n > 0:
            count = self.idle.advance(n)
            self.idle_steps += count
            n -= count

    def idle_times(self):
        dt = self.world.tick_seconds
        return dict(
            idle_sim_s=self.idle_steps * dt,
            idle_sleep_s=self.idle.sleep_steps * dt,
            paused_s=round(self.paused(), 4),
        )

    def complete(self):
        """Host only. Stop the clock after the harness returns, before seat cleanup."""
        if self.end is None:
            now = self.now()
            if now >= self.deadline:
                raise ClockExpired
            # The player's response arrived on time. The final physics catch-up
            # belongs to that turn, but its computation cannot flag the player.
            self.world.deadline = math.inf
            self.end = now
            self.game.log("clock_stop", side=self.side, elapsed_s=self.elapsed())
            self.advance_idle(now)
            self.world.set_light_time(self.light_start + (now - self.start))

    def set_promotion(self, promotion):
        # Do not consult the board here. Only the referee may infer a legal move.
        if self.exploring:
            raise CommandRejected("Promotion is unavailable during exploration.")
        if promotion not in ("q", "r", "b", "n"):
            raise CommandRejected("Choose q, r, b or n for promotion.")
        self.promotion = promotion
        return {"promotion": promotion}

    def observe(self, camera):
        if self.world.daylight:
            self.world.set_light_time(self.light_start + (self.now() - self.start))
        return self.world.observe(self.side, camera, deadline=self.deadline, exploring=self.exploring)

    def call(self, name, args):
        if self.end is not None:
            return {"error": "Turn already committed"}
        self.world.check_clock()
        self.catch_up()
        self.world.check_clock()
        if not isinstance(args, dict) or not isinstance(name, str):
            return {"error": "Invalid tool request"}
        self.calls += 1
        functions = {
            "observe": self.observe,
            "state": self.arm.player_state,
            "move": self.arm.move_local,
            "grip": self.arm.grip,
            "joints": self.arm.joints,
            "finish": self.set_promotion,
        }
        try:
            if name not in functions:
                raise CommandRejected("Unknown tool. Use a listed arm tool.")
            fn = functions[name]
            signature = inspect.signature(fn)
            try:
                signature.bind(**args)
            except TypeError as exc:
                missing = [
                    key
                    for key, param in signature.parameters.items()
                    if param.default is inspect.Parameter.empty and key not in args
                ]
                if missing:
                    hint = f"Missing {', '.join(missing)}."
                else:
                    hint = f"Expected {name}({', '.join(signature.parameters)})."
                raise CommandRejected(f"Invalid arguments. {hint}", str(exc)) from exc
            if name in ("move", "grip", "joints"):
                with self.blocking(motion=True):
                    value = fn(**args)
            else:
                value = fn(**args)
            # This is also the boundary for raw socket calls. Never forward controller
            # results or simulator exception text, even if a player bypasses MCP.
            if name in ("observe", "state", "finish"):
                result = value
            elif name == "move":
                xyz = self.arm.player_state()["xyz_mm"]
                error = [
                    round(value - args[key], 3)
                    for value, key in zip(xyz, ("x_mm", "y_mm", "z_mm"), strict=True)
                ]
                result = dict(
                    accepted=True,
                    xyz_mm=xyz,
                    error_mm=error,
                    distance_error_mm=round(math.hypot(*error), 3),
                )
            else:
                result = {"accepted": True}
        except (ValueError, TypeError, OverflowError) as exc:
            # Never echo arbitrary exception strings to the player or public event log.
            reason = exc.public if isinstance(exc, CommandRejected) else "Command rejected"
            result = {"error": reason}
            # Socket requests are already valid JSON. In-process players can
            # also supply invalid values such as NaN. Keep both logs readable.
            try:
                json.dumps(args, allow_nan=False)
            except (ValueError, TypeError, OverflowError, RecursionError):
                args = None
            self.game.log_controller_error(self, name, args, reason, exc)
        self.world.check_clock()
        event = dict(
            side=self.side,
            tool=name,
            arguments=args,
            elapsed_s=round(self.elapsed(), 4),
            paused_s=round(self.paused(), 4),
        )
        if isinstance(result, bytes):
            self.game.log("tool", **event, bytes=len(result))
            return {"image": base64.b64encode(result).decode("ascii")}
        # World-frame diagnostics stay separate from the seat-local reply.
        if result.get("accepted"):
            event["measured"] = self.arm.state()
        self.game.log("tool", **event, reply=result)
        return result


class Match:
    def __init__(self, setup: Setup, limits: Limits, output: Path, seats):
        if set(seats) != set(SIDES) or seats["white"] is seats["black"]:
            raise ValueError("Two distinct seats required")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.setup, self.limits, self.seats = setup, limits, seats
        self.ref = Referee(setup.fen, setup.pitch)
        self.banks = dict.fromkeys(SIDES, limits.seconds)
        self.plies = 0
        self.explorer = None
        self.game_id = uuid.uuid4().hex
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.has_practice = bool(limits.exploration_seconds and not self.ref.result)
        self.world = World(setup, practice=self.has_practice)
        self.description = {side: seat.label for side, seat in seats.items()}
        self.runtime = dict(
            max_overhang_mm=MAX_OVERHANG_MM,
            max_overhang_diameter_fraction=MAX_OVERHANG_DIAMETER_FRACTION,
            settling_s=dict(
                minimum=SETTLE_MIN_S,
                maximum=SETTLE_MAX_S,
                window=SETTLE_WINDOW_S,
                sample=SETTLE_SAMPLE_S,
            ),
            python=platform.python_version(),
            simulator=setup.simulator,
            physics_version=self.world.backend.version
            if setup.simulator in ("physx", "isaac")
            else importlib.metadata.version(setup.simulator),
            mujoco=mujoco.__version__,
            chess=chess.__version__,
            seats={s: getattr(seat, "details", {}) for s, seat in seats.items()},
        )
        seats_info = self.runtime["seats"].values()
        if all(info.get("auth") in ("api", "subscription") for info in seats_info):
            self.runtime["fair_play"] = judge.SETTINGS
        if setup.simulator == "physx":
            self.runtime["sapien"] = importlib.metadata.version("sapien")
        self.log(
            "setup",
            setup=asdict(setup),
            limits=asdict(limits),
            players=self.description,
            runtime=self.runtime,
        )
        for side in SIDES:
            rules = getattr(self.seats[side], "rules", None)
            if rules is None:
                rules = prompt(self.setup, side, self.limits)
            (self.output / (side + "-instructions.txt")).write_text(rules + "\n")
        self.checkpoint("starting")

    def log(self, event, **fields):
        entry = dict(event=event, ply=1 if event == "setup" else self.plies + 1, **fields)
        if self.explorer:
            entry.update(phase="exploration", ply=0)
        with (self.output / "events.jsonl").open("a") as out:
            print(json.dumps(entry, allow_nan=False), file=out)

    def log_controller_error(self, turn, name, args, reason, exc):
        """Host-only diagnostics, separate from the event log and fair-play transcripts."""
        private = self.output / ".private"
        private.mkdir(mode=0o700, exist_ok=True)
        entry = dict(
            phase="exploration" if turn.exploring else "play",
            ply=0 if turn.exploring else self.plies + 1,
            side=turn.side,
            arm=turn.arm.chain.kind,
            elapsed_s=round(turn.elapsed(), 4),
            call=turn.calls,
            tool=name,
            arguments=args,
            reason=reason,
            exception=type(exc).__name__,
            detail=str(exc),
        )
        path = private / "controller-errors.jsonl"
        with open(path, "a", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
            print(json.dumps(entry, allow_nan=False), file=out)

    def checkpoint(self, status):
        result = self.ref.result
        score = result.score if result else "*"
        record = chess.pgn.Game.from_board(self.ref.board)
        record.headers.update(
            {
                "Event": "Embodied Chess Arena",
                "Simulator": self.setup.simulator,
                "Renderer": self.setup.renderer,
                "Lighting": self.setup.lighting,
                "PieceSet": self.setup.pieces,
                "PieceScale": str(self.setup.piece_scale),
                "PieceWeight": self.setup.piece_weight,
                "White": self.description["white"],
                "Black": self.description["black"],
                "Result": score,
            }
        )
        if float(self.limits.seconds).is_integer() and float(self.limits.increment).is_integer():
            record.headers["TimeControl"] = f"{int(self.limits.seconds)}+{int(self.limits.increment)}"
        if self.setup.light_cycle != "fixed":
            record.headers["LightCycle"] = self.setup.light_cycle
        if self.setup.layout != "centered":
            record.headers["Layout"] = self.setup.layout
        if result:
            record.headers["Termination"] = result.reason
        (self.output / "game.pgn").write_text(str(record) + "\n")
        payload = dict(
            status=status,
            game_id=self.game_id,
            started_at=self.started_at,
            finished_at=datetime.now(timezone.utc).isoformat() if status == "finished" else None,
            score=score,
            reason=result.reason if result else None,
            winner=result.winner if result else None,
            legal_plies=len(self.ref.board.move_stack),
            fen=self.ref.board.fen(),
            clocks_s=self.banks,
            players=self.description,
            setup=asdict(self.setup),
            limits=asdict(self.limits),
            runtime=self.runtime,
        )
        tmp = self.output / "report.tmp"
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(self.output / "report.json")
        return payload

    def frame(self, label):
        self.world.image("white/board").save(self.output / f"{label}-board.png")
        self.world.image("overview", 1200, 700).save(self.output / f"{label}-room.jpg", quality=93)

    def park(self, side):
        # Outside both clocks. The board was already scored, and the arm
        # cannot rescue a move or disturb the opposing side.
        self.world.neutral()
        self.log("neutral", side=side)

    def explore(self, side, message):
        self.explorer = side
        turn = Turn(self)
        self.log(
            "exploration_start", side=side, message=message, started_at_s=time.time() - turn.elapsed()
        )
        lost = None
        try:
            self.seats[side].play(turn, message)
            turn.complete()
        except ClockExpired:
            # A practice flag simply ends this player's session on the sandbox board.
            pass
        except SeatLost as exc:
            # Destroying your own workspace forfeits. It cannot void the game.
            lost = str(exc)[:500]
        finally:
            self.world.deadline = math.inf
        reason = "abandoned" if lost else "timeout" if turn.end is None else "return"
        elapsed = self.limits.exploration_seconds if turn.end is None else turn.end - turn.start
        if lost:
            elapsed = turn.elapsed()
        # Recreate the backend too, discarding velocities, contacts and controller targets.
        # White hands off to a fresh copy of practice. Black hands off to play.
        if self.setup.simulator == "isaac":
            previous = self.world
            self.world = World(self.setup, practice=side == "white")
            try:
                self.world.backend.take_camera(previous.backend)
            finally:
                previous.close()
            # Refresh the full visual state off both clocks after a reset.
            self.world.image("white/board")
        else:
            self.world.close()
            self.world = World(self.setup, practice=side == "white")
        self.log(
            "exploration_end",
            side=side,
            reason=reason,
            elapsed_s=elapsed,
            calls=turn.calls,
            **turn.idle_times(),
            **({"error": lost} if lost else {}),
        )
        self.explorer = None
        if lost:
            self.ref.result = Result("abandoned", SIDES[1 - SIDES.index(side)])

    def run(self):
        """Play and review the game, then save its token usage and API-equivalent cost."""
        report = self.adjudicate()
        save_usage(self.output)
        return report

    def adjudicate(self):
        """Finish practice, play and fair-play review while the seats are still available."""
        try:
            self.frame(f"{self.plies:03}")
            if self.has_practice:
                self.checkpoint("exploring")
                message = exploration_message(self.limits.exploration_seconds)
                for side in SIDES:
                    if not self.ref.result:
                        self.explore(side, message)
                if self.setup.layout != "centered":
                    self.frame("000")
            while not self.ref.result:
                side = self.ref.side
                msg = START if not self.plies else WAKE
                self.checkpoint("playing")
                t = Turn(self)
                self.log(
                    "turn",
                    side=side,
                    message=msg,
                    fen=self.ref.board.fen(),
                    started_at_s=time.time() - t.elapsed(),
                )
                try:
                    self.seats[side].play(t, msg)
                    t.complete()
                except ClockExpired:
                    elapsed = self.banks[side]
                    self.world.set_light_time(t.light_start + elapsed)
                    self.banks[side] = 0
                    self.ref.lose("timeout")
                    self.log(
                        "timeout",
                        side=side,
                        calls=t.calls,
                        elapsed_s=elapsed,
                        clocks_s=self.banks,
                        **t.idle_times(),
                    )
                    self.park(side)
                    self.frame(f"{self.plies + 1:03}")
                    break
                except SeatLost as exc:
                    elapsed = t.elapsed()
                    self.world.set_light_time(t.light_start + elapsed)
                    self.banks[side] -= elapsed
                    self.ref.lose("abandoned")
                    self.log(
                        "abandoned",
                        side=side,
                        calls=t.calls,
                        elapsed_s=elapsed,
                        clocks_s=self.banks,
                        **t.idle_times(),
                        error=str(exc)[:500],
                    )
                    self.park(side)
                    self.frame(f"{self.plies + 1:03}")
                    break
                finally:
                    self.world.deadline = math.inf
                elapsed = t.elapsed()
                self.banks[side] = max(0.0, self.banks[side] - elapsed)
                self.log("settling", side=side, elapsed_s=elapsed)
                poses, settle_s, unstable = self.world.settle()
                report = self.ref.submit(poses, t.promotion, unstable=unstable)
                if "uci" in report:
                    self.banks[side] += self.limits.increment
                self.log(
                    "verdict",
                    side=side,
                    calls=t.calls,
                    elapsed_s=elapsed,
                    **t.idle_times(),
                    settle_s=settle_s,
                    unstable=sorted(unstable),
                    clocks_s=self.banks,
                    poses={k: asdict(p) for k, p in poses.items()},
                    **report,
                )
                self.park(side)
                if "uci" in report and (move := self.ref.board.peek()).promotion:
                    self.world.promote(self.ref.ids[move.to_square], t.promotion, square=move.to_square)
                self.plies += 1
                if not self.ref.result:
                    if self.limits.max_plies and self.plies >= self.limits.max_plies:
                        self.ref.result = Result("ply_limit", None)
                self.frame(f"{self.plies:03}")
            if "fair_play" in self.runtime:
                self.log("physical_result", **asdict(self.ref.result))
                self.checkpoint("reviewing")
            else:
                self.log("result", **asdict(self.ref.result))
                report = self.checkpoint("finished")

        except BaseException as exc:
            self.log("aborted", error=str(exc)[:500])
            self.checkpoint("aborted")
            raise
        finally:
            self.world.close()
        if "fair_play" in self.runtime:
            try:
                report = judge.finalize(self.output)
            except Exception as exc:
                raise RuntimeError(
                    f"Fair-play review failed. Resume with python -m arena judge {self.output}"
                ) from exc
            self.ref.result = Result(report["reason"], report["winner"])
        return report
