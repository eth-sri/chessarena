"""Colour-balanced matches from named player profiles."""

import fcntl
import json
import multiprocessing
import os
import random
import re
import secrets
import signal
import time
from dataclasses import asdict, dataclass, replace
from itertools import combinations, product
from multiprocessing.connection import wait
from pathlib import Path

import yaml

from . import antigravity, judge, muse
from .config import (
    ARMS,
    LIGHTING,
    PIECE_SCALES,
    PIECE_WEIGHTS,
    PRESETS,
    RENDERERS,
    RIGS,
    ROOMS,
    SETS,
    SIMULATORS,
    STANDARD_SIMULATORS,
    Setup,
)
from .game import Limits, Match
from .gateway import Inference
from .isaac import SETUP_HINT, configured
from .rules import SIDES
from .seat import IMAGE, ROOT, Player, seats
from .subscription import FiveHourLimit, check_login


def options(parser):
    parser.add_argument(
        "--models", type=Path, nargs="+", help="Player profiles (default models/*.yaml)"
    )
    parser.add_argument(
        "--challenger",
        type=Path,
        action="append",
        default=[],
        help="Only play this profile against every other entrant in both colours (repeatable)",
    )
    parser.add_argument(
        "--simulators",
        nargs="+",
        choices=SIMULATORS,
        help="Physics engines to draw from (default all that are installed)",
    )
    parser.add_argument("--seconds", type=int, default=5400, help="Whole game wall seconds per player")
    parser.add_argument(
        "--exploration-seconds",
        type=float,
        default=Limits.exploration_seconds,
        help="Practice time for each player before the game (default 900, 0 to skip)",
    )
    parser.add_argument("--seed", type=int, help="Repeat a draw with the same profiles")
    parser.add_argument("--max-parallel", type=int, default=1, help="Simultaneous games (default 1)")
    parser.add_argument("--max-claude", type=int, help="Simultaneous games on a Claude subscription")
    parser.add_argument("--max-isaac", type=int, help="Simultaneous Isaac Sim games sharing the GPU")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--start-missing",
        action="store_true",
        help="Resume --out with its original options and seed, starting only the missing games",
    )
    parser.add_argument("--engine", choices=["podman", "docker"], default="podman")
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--dry-run", action="store_true", help="Print the schedule without starting it")


def profile(path):
    cfg = yaml.safe_load(path.read_text())
    fields = {"harness", "model", "effort", "auth"}
    allowed = fields | {"endpoint", "temperature", "top_p"}
    if not isinstance(cfg, dict) or not fields <= cfg.keys() <= allowed:
        raise ValueError(f"{path} must contain harness, model, effort and auth")
    if cfg["harness"] not in ("codex", "claude", "antigravity", "muse"):
        raise ValueError(f"{path} has an unknown harness")
    routed = "endpoint" in cfg
    if routed and (cfg["endpoint"] != "gateway" or cfg["harness"] not in ("claude", "muse")):
        raise ValueError(f"{path} only supports endpoint: gateway with Claude Code or Muse Code")
    sampling = {k: cfg[k] for k in ("temperature", "top_p") if k in cfg}
    if sampling and not routed:
        raise ValueError(f"{path} only supports sampling settings with endpoint: gateway")
    for key, value in sampling.items():
        if type(value) not in (float, int) or not 0 <= value <= 1 or (key == "top_p" and value == 0):
            raise ValueError(f"{path} has an invalid {key}")
    subscription = not routed and cfg["harness"] in ("codex", "claude")
    if cfg["auth"] not in (("subscription", "api") if subscription else ("api",)):
        raise ValueError(f"{path} has the wrong authentication method for this harness")
    efforts = ("low", "medium", "high", "xhigh", "max")
    if cfg["harness"] == "antigravity":
        efforts = antigravity.EFFORTS
    if cfg["effort"] not in efforts:
        raise ValueError(f"{path} has an invalid effort. Use one of {', '.join(efforts)}")
    part = "[a-zA-Z0-9][a-zA-Z0-9._-]*"
    pattern = f"{part}(/{part})+" if routed else part
    if not isinstance(cfg["model"], str) or not re.fullmatch(pattern, cfg["model"]):
        raise ValueError(f"{path} has an invalid model ID")
    return Player(
        cfg["harness"],
        cfg["model"],
        cfg["effort"],
        endpoint=cfg.get("endpoint"),
        auth=cfg["auth"],
        **sampling,
    )


@dataclass(frozen=True)
class Fixture:
    path: str
    white: Player
    black: Player
    preset: str
    setup: Setup

    @property
    def uses_claude(self):
        return any(
            p.provider == "claude" and p.auth == "subscription" for p in (self.white, self.black)
        )


def draw(players, seed, challengers=(), simulators=SIMULATORS):
    """Reverse colours and draw a different environment for every return game."""
    players = [*players, *challengers]
    if len(players) < 2 or len({p.label for p in players}) != len(players):
        raise ValueError("Provide two or more distinct models")
    if (
        not simulators
        or len(set(simulators)) != len(simulators)
        or not set(simulators) <= set(SIMULATORS)
    ):
        raise ValueError(f"Specify distinct game simulators from {', '.join(SIMULATORS)}")
    rng = random.Random(seed)

    def deck(values, source=rng):
        last = None
        while True:
            batch = source.sample(values, len(values))
            # A rematch may straddle a reshuffle, e.g. games three and four.
            if len(batch) > 1 and batch[0] == last:
                j = source.randrange(1, len(batch))
                batch[0], batch[j] = batch[j], batch[0]
            yield from batch
            last = batch[-1]

    arms, rooms, rigs, engines, designs = map(deck, (ARMS, ROOMS, RIGS, simulators, SETS))
    scales = deck(PIECE_SCALES, random.Random(f"piece-scale:{seed}"))
    weight_rng = random.Random(f"piece-weight:{seed}")
    renderers = deck(RENDERERS, random.Random(f"renderer:{seed}"))
    lights = deck(LIGHTING, random.Random(f"lighting:{seed}"))
    # Rooms are drawn separately. A new interior on an existing rig must
    # leave the odds of drawing that arm's square width unchanged.
    presets = {a: {} for a in ARMS}
    for key, base in PRESETS.items():
        presets[base.white].setdefault(base.square_mm, key)
    fixtures = []
    pairs = combinations(sorted(players, key=lambda p: p.label), 2)
    if challengers:
        # Select unordered pairs once, including matches between challengers.
        pairs = [pair for pair in pairs if any(p in challengers for p in pair)]
        if len(challengers) > 1:
            rng.shuffle(pairs)
    for i, (a, b) in enumerate(pairs, 1):
        # Several arms have only one tested board size. Draw compatible sizes together.
        candidates = product(presets[next(arms)].items(), presets[next(arms)].items())
        pair = rng.choice([(x, y) for (sx, x), (sy, y) in candidates if sx != sy])
        weights = weight_rng.sample(PIECE_WEIGHTS, 2)
        for (white, black), preset, weight in zip(((a, b), (b, a)), pair, weights):
            setup = replace(
                PRESETS[preset],
                room=next(rooms),
                simulator=next(engines),
                renderer=next(renderers),
                lighting=next(lights),
                cameras=next(rigs),
                pieces=next(designs),
                piece_scale=next(scales),
                piece_weight=weight,
                seed=rng.getrandbits(32),
                layout="random",
            )
            # The same model can also be compared through two harnesses.
            if white.model == black.model:
                path = f"{i:02}-{white.provider}-vs-{black.provider}-{white.model}"
            else:
                path = f"{i:02}-{white.model}-vs-{black.model}"
            # Provider-qualified model IDs must still yield one game folder.
            fixtures.append(Fixture(path.replace("/", "+"), white, black, preset, setup))
    return fixtures


def queue_order(fixtures, seed):
    """Choose the first colour randomly for each pair, keeping the original draw intact."""
    rng = random.Random(f"queue:{seed}")
    first, returns = [], []
    for a, b in zip(fixtures[::2], fixtures[1::2], strict=True):
        if rng.randrange(2):
            a, b = b, a
        first.append(a)
        returns.append(b)
    return first + returns


def play(setup, players, limits, folder, engine, image):
    """Run one game. Return its report and the time at which a nearly spent Claude quota resets."""
    with seats(players, setup, limits, engine, image) as pair:
        report = Match(setup, limits, folder, pair).run()
        reset_at = max(seat.reset_at for seat in pair.values())
    print(folder, report["score"], report["reason"], flush=True)
    return report, reset_at


def stop(*_):
    raise KeyboardInterrupt


def worker(game, limits, root, engine, image, result):
    # Send only the provider cooldown and retry flag, after both seats have closed.
    signal.signal(signal.SIGTERM, stop)
    players = {"white": game.white, "black": game.black}
    with result:
        try:
            _, reset_at = play(game.setup, players, limits, root / game.path, engine, image)
        except FiveHourLimit as exc:
            result.send((exc.reset_at, True))
        else:
            result.send((reset_at, False))


def save_quota_abort(root, game):
    folder = root / game.path
    report = json.loads((folder / "report.json").read_text())
    if report["status"] != "aborted":
        raise RuntimeError(f"Expected a quota abort in {folder}")
    archive = root / ".quota-aborts"
    archive.mkdir(exist_ok=True)
    folder.rename(archive / (game.path + "-" + report["game_id"]))


def run_queue(fixtures, limits, root, engine, image, *, games, claude, isaac):
    ctx = multiprocessing.get_context("spawn")
    pending = list(fixtures)
    active = {}
    retried = set()
    failed = []
    resume_at = 0
    # A second --start-missing must not start the next match during play or a cooldown.
    with (root / "schedule.json").open() as schedule:
        fcntl.flock(schedule, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = signal.signal(signal.SIGTERM, stop)
        try:
            while pending or active:
                # Skip blocked games so other providers can keep playing.
                claude_count = sum(game.uses_claude for _, game in active.values())
                isaac_count = sum(game.setup.simulator == "isaac" for _, game in active.values())
                for game in pending.copy():
                    if len(active) >= games:
                        break
                    if game.setup.simulator == "isaac" and isaac_count >= isaac:
                        continue
                    if game.uses_claude and (claude_count >= claude or time.time() < resume_at):
                        continue
                    reader, writer = ctx.Pipe(duplex=False)
                    job = ctx.Process(
                        target=worker,
                        name=game.path,
                        args=(game, limits, root, engine, image, writer),
                    )
                    job.start()
                    writer.close()
                    active[reader] = (job, game)
                    pending.remove(game)
                    claude_count += game.uses_claude
                    isaac_count += game.setup.simulator == "isaac"
                    print("Started", game.path, f"({len(active)} active)", flush=True)

                # Wake on a completion or the end of a Claude cooldown, whichever is first.
                delay = max(0, resume_at - time.time())
                if not active:
                    time.sleep(delay)
                    continue
                for reader in wait(active, timeout=delay or None):
                    job, game = active.pop(reader)
                    job.join()
                    with reader:
                        if job.exitcode:
                            failed.append(game.path)
                            continue
                        reset, rejected = reader.recv()
                    if reset and reset + 60 > max(time.time(), resume_at):
                        resume_at = reset + 60
                        print("Holding new Claude games until", time.ctime(resume_at), flush=True)
                    if rejected:
                        if game.path in retried:
                            failed.append(game.path)
                            continue
                        # Preserve the incomplete record. Replay this exact draw once after reset.
                        save_quota_abort(root, game)
                        retried.add(game.path)
                        pending.insert(0, game)
        finally:
            for job, _ in active.values():
                if job.is_alive():
                    job.terminate()
            for reader, (job, _) in active.items():
                reader.close()
                job.join()
            signal.signal(signal.SIGTERM, previous)
    if failed:
        raise SystemExit(f"Aborted matches: {', '.join(failed)}")


def preflight(entrants):
    """Check every login, key and CLI before the first seat opens. Entrants are (side, player)."""
    # The fair-play judge runs on a Codex subscription even when neither player does.
    logins = {"codex"} | {p.provider for _, p in entrants if p.auth == "subscription"}
    for harness in sorted(logins):
        check_login(harness)
    for side, player in entrants:
        if player.provider == "antigravity":
            antigravity.executable()
        elif player.provider == "muse":
            muse.executable()
        if player.auth == "api":
            Inference(player.provider, player.model, player.endpoint or side)


def run(args):
    if any(n is not None and n < 1 for n in (args.max_parallel, args.max_claude, args.max_isaac)):
        raise ValueError("Use positive concurrency limits")
    if os.environ.keys() & {"ARENA_WHITE_URL", "ARENA_BLACK_URL"}:
        raise ValueError("ARENA_WHITE_URL and ARENA_BLACK_URL only apply to single games")
    players = [profile(path) for path in args.models or sorted((ROOT / "models").glob("*.yaml"))]
    challengers = [profile(path) for path in args.challenger]
    seed = secrets.randbits(32) if args.seed is None else args.seed
    root = args.out or Path("runs") / time.strftime("%Y%m%d-%H%M%S-tournament")
    saved = json.loads((root / "schedule.json").read_text()) if args.start_missing else {}
    # The set of engines also affects the seeded arm and room draws. Keep it explicit.
    simulators = args.simulators or saved.get("simulators")
    if simulators is None:
        simulators = SIMULATORS if configured() else STANDARD_SIMULATORS
    fixtures = queue_order(draw(players, seed, challengers, simulators), seed)
    limits = Limits(seconds=args.seconds, exploration_seconds=args.exploration_seconds)
    concurrency = dict(
        games=args.max_parallel,
        claude=args.max_claude or args.max_parallel,
        isaac=args.max_isaac or args.max_parallel,
    )
    schedule = dict(
        seed=seed,
        simulators=list(simulators),
        limits=asdict(limits),
        fair_play=judge.SETTINGS,
        engine=args.engine,
        image=args.image,
        concurrency=concurrency,
        games=[asdict(game) for game in fixtures],
    )
    if args.start_missing:
        if saved != schedule:
            raise ValueError("Use --out and the exact options and seed of the saved draw")
        for game in fixtures:
            folder = root / game.path
            if folder.exists() and (
                not (folder / "report.json").exists()
                or json.loads((folder / "report.json").read_text())["status"] != "finished"
            ):
                raise ValueError(f"Unfinished game in {folder}. Move it away to play it again")
        fixtures = [game for game in fixtures if not (root / game.path).exists()]
        if not fixtures:
            raise ValueError("No missing games in this schedule")
    if args.dry_run:
        print(json.dumps(dict(schedule, games=[asdict(game) for game in fixtures]), indent=2))
        return
    if any(game.setup.simulator == "isaac" for game in fixtures) and not configured():
        raise ValueError(SETUP_HINT)
    preflight({(side, getattr(game, side)) for game in fixtures for side in SIDES})
    if not args.start_missing:
        root.mkdir(parents=True, exist_ok=False)
        (root / "schedule.json").write_text(json.dumps(schedule, indent=2) + "\n")
    print(root, "seed", seed, flush=True)
    run_queue(fixtures, limits, root, args.engine, args.image, **concurrency)
