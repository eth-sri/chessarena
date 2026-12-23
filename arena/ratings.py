"""Order-independent Bradley–Terry strengths on an Elo-like display scale."""

import json
from collections import Counter, defaultdict
from math import fsum, log
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit

from .rules import SIDES
from .usage import lines

SCALE = 400 / log(10)
POINTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def finished(roots):
    """Yield every finished game below these folders once, with its competitive turns."""
    seen = set()
    for path in sorted(p for root in roots for p in Path(root).rglob("report.json")):
        # Quota aborts and other private records are in hidden folders.
        if any(part.startswith(".") for part in path.parts if part not in (".", "..")):
            continue
        report = json.loads(path.read_text())
        if report["status"] == "finished" and report["game_id"] not in seen:
            seen.add(report["game_id"])
            yield dict(report, turns=turns(path.parent))


def turns(folder):
    """One row per turn on the game clock, with its robot commands, tokens and cost."""
    rows, commands = [], Counter()
    for event in lines(folder / "events.jsonl"):
        key = event["ply"], event.get("side")
        if event["event"] == "tool" and event["tool"] in ("move", "joints", "grip"):
            commands[key] += bool(event["reply"].get("accepted"))
        elif event["event"] in ("verdict", "timeout", "abandoned"):
            ply, side = key
            row = dict(ply=ply, side=side, uci=event.get("uci"), elapsed_s=event["elapsed_s"])
            rows.append(dict(row, robot_commands=commands[key]))
    if (folder / "usage.json").exists():
        usage = json.loads((folder / "usage.json").read_text())["turns"]
        rows = [measured | row for row, measured in zip(rows, usage, strict=True)]
    return rows


def eligible(report):
    players = report["players"]
    return (
        report["score"] in POINTS
        and report.get("rated", True)
        and players["white"] != players["black"]
        and not any(name.startswith("demo:") for name in players.values())
    )


def fit(scores):
    """Fit a connected pool. scores[i,j] counts wins plus half of each draw."""
    # The unpenalised MLE is finite iff the directed score graph is strongly
    # connected. Use a symmetric half-point on each side of played edges ONLY
    # while the MLE is separated. Never introduce edges between strangers.
    provisional = connected_components(csr_matrix(scores), connection="strong", return_labels=False) > 1
    i, j = np.nonzero(np.triu(scores + scores.T, 1))
    wins = scores[i, j] + (0.5 if provisional else 0)
    losses = scores[j, i] + (0.5 if provisional else 0)

    def objective(s):
        delta = s[i] - s[j]
        nll = wins @ np.logaddexp(0, -delta) + losses @ np.logaddexp(0, delta)
        gradient = (wins + losses) * expit(delta) - wins
        return nll, np.bincount(i, gradient, len(s)) - np.bincount(j, gradient, len(s))

    # Gradients sum to zero. Centre explicitly to remove the additive gauge.
    result = minimize(
        objective,
        np.zeros(len(scores)),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 5000},
    )
    if not result.success and np.max(abs(result.jac)) > 1e-5:
        raise ArithmeticError(result.message)
    return 1500 + (result.x - result.x.mean()) * SCALE, provisional


def average(turns, key):
    """Missing measurements do not imply zero."""
    values = [turn[key] for turn in turns if turn.get(key) is not None]
    return fsum(values) / len(values) if values else None


def leaderboard(reports):
    """Rate each group of players connected by games. Best player first, largest group first."""
    points, results, moves = Counter(), defaultdict(Counter), defaultdict(list)
    for report in filter(eligible, reports):
        white, black = (report["players"][side] for side in SIDES)
        score = POINTS[report["score"]]
        for a, b, v in [(white, black, score), (black, white, 1 - score)]:
            points[a, b] += v
            results[a][{1: "wins", 0.5: "draws", 0: "losses"}[v]] += 1
        for turn in report["turns"]:
            moves[report["players"][turn["side"]]].append(turn)
    names = sorted(results)
    index = {name: i for i, name in enumerate(names)}
    scores = np.zeros((len(names), len(names)))
    for (a, b), v in points.items():
        scores[index[a], index[b]] = v
    groups, labels = connected_components(csr_matrix(scores), directed=False)
    pools = []
    for label in range(groups):
        ids = np.where(labels == label)[0]
        ratings, provisional = fit(scores[np.ix_(ids, ids)])
        rows = []
        for i, rating in zip(ids, ratings):
            name, count, played = names[i], results[names[i]], moves[names[i]]
            legal = sum(bool(turn["uci"]) for turn in played)
            rows.append(
                dict(
                    model=name,
                    rating=round(float(rating), 2),
                    wins=count["wins"],
                    draws=count["draws"],
                    losses=count["losses"],
                    legal_moves_per_game=legal / count.total(),
                    legal_turn_rate=legal / len(played) if played else None,
                    seconds_per_turn=average(played, "elapsed_s"),
                    robot_commands_per_turn=average(played, "robot_commands"),
                    output_tokens_per_turn=average(played, "output_tokens"),
                    cost_usd_per_turn=average(played, "api_cost_usd"),
                )
            )
        rows.sort(key=lambda row: (-row["rating"], row["model"]))
        pools.append(dict(provisional=provisional, models=rows))
    return sorted(pools, key=lambda pool: -len(pool["models"]))


COLUMNS = {
    "Rating": ("rating", "{:.0f}"),
    "W": ("wins", "{}"),
    "D": ("draws", "{}"),
    "L": ("losses", "{}"),
    "Legal moves/game": ("legal_moves_per_game", "{:.1f}"),
    "Legal turns": ("legal_turn_rate", "{:.0%}"),
    "Min/turn": ("seconds_per_turn", "{:.1f}"),
    "Commands/turn": ("robot_commands_per_turn", "{:.0f}"),
    "Output tokens/turn": ("output_tokens_per_turn", "{:.0f}"),
    "USD/turn": ("cost_usd_per_turn", "{:.2f}"),
}


def table(pool):
    rows = [["Player", *COLUMNS]]
    for model in pool["models"]:
        cells = [model["model"]]
        for key, style in COLUMNS.values():
            value = model[key]
            if key == "seconds_per_turn" and value is not None:
                value /= 60
            cells.append("-" if value is None else style.format(value))
        rows.append(cells)
    widths = [max(map(len, column)) for column in zip(*rows)]
    text = "\n".join(
        "  ".join([row[0].ljust(widths[0]), *map(str.rjust, row[1:], widths[1:])]) for row in rows
    )
    if pool["provisional"]:
        # See fit(). Without these points a perfect score would have an infinite rating.
        text += "\nProvisional: includes half a point for each side of every pairing."
    return text
