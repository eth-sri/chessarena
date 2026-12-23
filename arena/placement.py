"""Starting offsets within the squares, drawn from four photographs of a hand-placed set."""

import json
import random
from functools import lru_cache

import chess
import numpy as np

from .mjcf import ASSETS

START_TYPES = {chess.square_name(s): p.piece_type for s, p in chess.Board().piece_map().items()}


@lru_cache(maxsize=1)
def observations():
    """Marked base centres and knight headings, in pixels of the photographed board."""
    return json.loads((ASSETS / "starting_positions.json").read_text())


def square_offset(name, xy):
    """Return file/rank offset in squares, using the local pixel axes of this cell."""
    square = chess.parse_square(name)
    f, r = chess.square_file(square), chess.square_rank(square)
    corners = np.asarray(observations()["grid_px"])[f : f + 2, r : r + 2]
    file = (corners[1] - corners[0]).mean(axis=0)
    rank = (corners[:, 1] - corners[:, 0]).mean(axis=0)
    return np.linalg.solve(np.column_stack([file, rank]), xy - corners.mean(axis=(0, 1)))


def fit_offset(fraction, pitch, radius):
    """Map a photo displacement in squares to metres on a different set.

    Small displacements scale with the grid. Smoothly limit the radial
    distance to half the spare room on one side of the base.
    """
    limit = (pitch / 2 - radius) / 2
    if not 0 < radius < pitch / 2:
        raise ValueError("The base must fit inside the square")
    delta = np.asarray(fraction, dtype=float) * pitch
    length = np.linalg.norm(delta)
    if not length:
        return delta
    return delta * (limit * np.tanh(length / limit) / length)


@lru_cache(maxsize=32)
def measured_poses(pitch, radius, piece):
    """Keep each observed base displacement and its heading together."""
    poses = []
    for sample in observations()["samples"]:
        for name, xy in (sample["bases_px"] | sample["back_rank_px"]).items():
            heading = sample["knight_axis_deg"].get(name)
            if START_TYPES[name] == piece:
                poses.append((fit_offset(square_offset(name, xy), pitch, radius), heading))
    return poses


def initial_offset(setup, square, color, radius, *, practice=False):
    """Use a separate, reproducible draw for practice without changing the scene seed."""
    if setup.layout == "centered":
        return 0.0, 0.0, 0.0
    # The photographs cover White's two ranks. Rotate the arrangement
    # by half a turn for Black, preserving equal conditions on both sides.
    name = chess.square_name(square if color else 63 - square)
    # The king and queen keep their files when changing colours.
    if not color and name in ("d1", "e1"):
        name = "e1" if name == "d1" else "d1"
    piece = START_TYPES[name]
    knight = piece == chess.KNIGHT
    back = piece not in (chess.PAWN, chess.KNIGHT)
    candidates = measured_poses(setup.pitch, radius, piece)
    if back:
        # A few marks repeat between resets. Preserve observed lengths and
        # reflect their file/rank components for the sparse back-rank samples.
        candidates = [
            (v * sign, None) for v, _ in candidates for sign in ((1, 1), (-1, 1), (1, -1), (-1, -1))
        ]
    delta, heading = random.Random(f"game:{setup.seed}:{name}").choice(candidates)
    if practice:
        # Several photographs repeat the same poses. Check actual separation
        # after scaling to this set, rather than just excluding a photo ID.
        alternatives = [
            (xy, angle)
            for xy, angle in candidates
            if np.linalg.norm(xy - delta) >= 0.001 and (not knight or angle != heading)
        ]
        if not alternatives and back:
            alternatives = [max(candidates, key=lambda pose: np.linalg.norm(pose[0] - delta))]
        if not alternatives:
            raise ValueError(f"No distinct practice pose for {name}")
        delta, heading = random.Random(f"practice:{setup.seed}:{name}").choice(alternatives)
    dx, dy = delta if color else -delta
    return dx, dy, np.deg2rad(heading or 0)
