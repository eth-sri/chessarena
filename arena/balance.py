"""Mass, balance and principal axes of the pieces, scaled from two measured sets."""

import json
import math
from functools import cache
from typing import NamedTuple

import numpy as np

from .mjcf import ASSETS

# Height (mm), base diameter (mm), white and black mass (g).
# https://www.chess.com/forum/view/chess-equipment/review-of-noj-dubrovnik-1950
NOJ = {
    "p": (47.7, 29.8, 8.15, 8.67),
    "r": (52.8, 34.3, 14.41, 14.96),
    "n": (63.6, 34.3, 15.49, 15.11),
    "b": (72.5, 34.3, 12.75, 13.48),
    "q": (78.5, 38.3, 17.58, 17.48),
    "k": (89.8, 37.8, 20.26, 22.03),
}
# https://shop.worldchess.com/collections/chess-pieces/products/official-world-chess-pieces-fide-approved
WORLD = {
    "p": (56, 30, 24, 23),
    "r": (61, 36, 43, 41),
    "n": (74, 33, 44, 46),
    "b": (77, 34, 37, 40),
    "q": (84, 37, 53, 52),
    "k": (95, 39, 54, 54),
}


def estimate_g(reference, kind, h_mm, d_mm):
    """Assume unchanged shape factor and effective density. Average both colours."""
    height, diameter, light, dark = reference[kind]
    return (light + dark) / 2 * h_mm / height * (d_mm / diameter) ** 2


@cache
def shapes():
    return json.loads((ASSETS / "piece_moments.json").read_text())


class Balance(NamedTuple):
    mass: float
    center: np.ndarray
    diagonal: np.ndarray
    quaternion: np.ndarray
    # Radius and vertical extent of the internal insert, in metres.
    insert: tuple[float, float, float] | None = None


def balance(setup, kind, h, r):
    """Principal inertia at the true mass centre, relative to the base frame."""
    # The cached moments describe the union of the piece's solid sections
    # for unit height. Both colours use the same material and scale.
    shape = shapes()[setup.pieces][kind]
    center = np.array(shape["center"]) * h
    cov = np.diag(shape["variance"])
    cov[1, 2] = cov[2, 1] = shape["cov_yz"]
    cov *= h**2
    bare = estimate_g(NOJ, kind, 1000 * h, 2000 * r) / 1000
    mass, insert = bare, None
    if setup.piece_weight == "weighted":
        mass = estimate_g(WORLD, kind, 1000 * h, 2000 * r) / 1000
        # Replace a cylinder of wood with steel. Its net contribution is
        # steel minus displaced wood, so we can keep the full wood solid.
        added = mass - bare
        density = bare / (shape["volume"] * h**3)
        radius, bottom = 0.67 * r, 0.015 * h
        depth = added / ((7850 - density) * math.pi * radius**2)
        insert = (radius, bottom, bottom + depth)
        delta = np.array([0, 0, bottom + depth / 2]) - center
        disk = np.diag([radius**2 / 4, radius**2 / 4, depth**2 / 12])
        fraction = added / mass
        cov = (1 - fraction) * cov + fraction * disk
        cov += fraction * (1 - fraction) * np.outer(delta, delta)
        center += fraction * delta

    inertia = mass * (np.eye(3) * np.trace(cov) - cov)
    # All sets have left/right symmetry. Only the yz product can tilt the
    # principal frame (knight head or bishop slot). Keep other axes stable.
    angle = 0.5 * math.atan2(2 * inertia[1, 2], inertia[1, 1] - inertia[2, 2])
    c, s = math.cos(angle), math.sin(angle)
    axes = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    diagonal = np.diag(axes.T @ inertia @ axes)
    quat = np.array([math.cos(angle / 2), math.sin(angle / 2), 0, 0])
    return Balance(mass, center, diagonal, quat, insert)
