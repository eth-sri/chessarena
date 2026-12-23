"""Run from the repository root with python -m arena."""

import argparse
import json
import secrets
import signal
import time
from dataclasses import asdict, replace
from pathlib import Path

from . import judge, ratings, tournament
from .config import (
    ARMS,
    LAYOUTS,
    LIGHT_CYCLES,
    LIGHTING,
    PIECE_WEIGHTS,
    PRESETS,
    RENDERERS,
    RIGS,
    ROOMS,
    SETS,
    SIMULATORS,
)
from .game import Limits, exploration_message, prompt
from .rules import SIDES
from .seat import IMAGE, Player
from .sim import World
from .usage import save_usage


def parser():
    p = argparse.ArgumentParser(prog="arena", description="Physical chess between two AI agents")
    subs = p.add_subparsers(dest="command", required=True)
    tournament.options(
        subs.add_parser("tournament", help="Play every pair of models twice, once per colour")
    )
    for name, help_text in [
        ("play", "Play a single game"),
        ("demo", "Play a scripted four-ply checkmate without any models"),
        ("prompt", "Print each player's instructions"),
        ("render", "Save an image from every camera"),
    ]:
        sub = subs.add_parser(name, help=help_text)
        sub.add_argument("--simulator", choices=SIMULATORS)
        sub.add_argument("--renderer", choices=RENDERERS)
        sub.add_argument("--lighting", choices=LIGHTING)
        sub.add_argument("--light-cycle", choices=LIGHT_CYCLES)
        if name != "demo":
            sub.add_argument("--preset", choices=PRESETS)
            sub.add_argument("--arm", choices=ARMS)
            sub.add_argument("--room", choices=ROOMS)
            sub.add_argument("--cameras", choices=RIGS)
            sub.add_argument("--pieces", choices=SETS)
            sub.add_argument("--piece-scale", type=float, help="Between 0.85 and 1.15")
            sub.add_argument("--piece-weight", choices=PIECE_WEIGHTS)
            sub.add_argument("--square-mm", type=float)
            sub.add_argument("--layout", choices=LAYOUTS, help="Where pieces stand on their squares")
            sub.add_argument("--fen", help="Start from another position")
            sub.add_argument("--seed", type=int)
        if name == "play":
            for side in SIDES:
                sub.add_argument(f"--{side}-model", required=True, metavar="PROFILE.yaml|HARNESS:MODEL")
                sub.add_argument(f"--{side}-effort", choices=["low", "medium", "high", "xhigh", "max"])
        if name in ("play", "prompt"):
            sub.add_argument("--seconds", type=float, default=1800, help="Wall seconds per player")
            sub.add_argument("--increment", type=float, default=0)
            sub.add_argument("--exploration-seconds", type=float, default=Limits.exploration_seconds)
            sub.add_argument("--max-plies", type=int, default=0, help="Draw after this many plies")
        if name in ("play", "demo"):
            sub.add_argument("--engine", default="podman", choices=["podman", "docker"])
            sub.add_argument("--image", default=IMAGE)
        if name != "prompt":
            sub.add_argument("--out", type=Path)
    sub = subs.add_parser("judge", help="Resume an interrupted fair-play review")
    sub.add_argument("directory", type=Path)
    sub = subs.add_parser("ratings", help="Rate the models over all finished games in these folders")
    sub.add_argument("directories", type=Path, nargs="+")
    return p


def competitor(value, effort):
    """A YAML profile, or a model on its provider's API or an endpoint from the environment."""
    if not value.endswith(".yaml"):
        return Player.parse(value, effort)
    if effort:
        raise ValueError("Set the effort in the profile")
    return tournament.profile(Path(value))


def render(setup, out):
    out.mkdir(parents=True, exist_ok=False)
    world = World(setup)
    try:
        cameras = [world.model.camera(i).name for i in range(world.model.ncam)]
        if setup.shared_board:
            cameras.append("black/board")
        for camera in cameras:
            size = (1440, 840) if camera == "overview" else (960, 800)
            world.image(camera, *size).save(out / (camera.replace("/", "-") + ".png"))
        (out / "setup.json").write_text(json.dumps(asdict(setup), indent=2) + "\n")
    finally:
        world.close()


def configure(args):
    """Apply the given options to a preset, or to the default preset that suits the arm."""
    overrides = {
        k: v for k, v in vars(args).items() if k in asdict(PRESETS["summit"]) and v is not None
    }
    if args.command == "demo":
        return replace(PRESETS["summit"], **overrides)
    base = PRESETS[args.preset or {"so101": "study", "iiwa": "iiwa"}.get(args.arm, "summit")]
    if args.command == "play":
        overrides.setdefault("layout", "random" if args.fen in (None, base.fen) else "centered")
        if overrides["layout"] != "centered":
            overrides.setdefault("seed", secrets.randbits(32))
    arm = args.arm or base.white
    return replace(base, white=arm, black=arm, **overrides)


def main():
    args = parser().parse_args()
    if args.command == "tournament":
        return tournament.run(args)
    if args.command == "ratings":
        pools = ratings.leaderboard(ratings.finished(args.directories))
        if not pools:
            raise SystemExit("No rated games found")
        return print(*map(ratings.table, pools), sep="\n\n")
    if args.command == "judge":
        report = judge.finalize(args.directory)
        save_usage(args.directory)
        return print(args.directory, report["score"], report["reason"])
    setup = configure(args)
    if args.command == "demo":
        limits = Limits(90, exploration_seconds=0)
    elif args.command != "render":
        limits = Limits(args.seconds, args.increment, args.max_plies, args.exploration_seconds)
    if args.command == "prompt":
        if limits.exploration_seconds:
            print(exploration_message(limits.exploration_seconds), end="\n\n")
        return print(*(prompt(setup, side, limits) for side in SIDES), sep="\n")
    out = args.out or Path("runs") / (time.strftime("%Y%m%d-%H%M%S") + "-" + args.command)
    if args.command == "render":
        render(setup, out)
        return print(out)
    if args.command == "demo":
        players = {side: Player("demo", side) for side in SIDES}
    else:
        players = {
            side: competitor(getattr(args, side + "_model"), getattr(args, side + "_effort"))
            for side in SIDES
        }
        tournament.preflight(players.items())
    tournament.play(setup, players, limits, out, args.engine, args.image)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, tournament.stop)
    main()
