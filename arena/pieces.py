"""Tournament piece designs, sizing and placement."""

from dataclasses import dataclass

import chess
import numpy as np

from .balance import balance
from .mjcf import add
from .piece_geometry import Turned
from .placement import initial_offset
from .rules import center


@dataclass(frozen=True)
class Pattern:
    light: str
    dark: str
    trim: str
    detail: str
    sides: int
    width: float
    heights: tuple  # p, r, n, b, q, k in square widths
    foot: tuple
    neck: float
    collar: float


# Procedural interpretations of five historical patterns. Dimensions scale with the square pitch.
DESIGNS = {
    # Timeless Staunton, https://www.digitalgametechnology.com/products/electronic-chess-pieces/timeless
    "walnut": Pattern(
        "ebc893",
        "482619",
        "a56f37",
        "271710",
        24,
        1,
        (0.88, 1.02, 1.21, 1.32, 1.47, 1.69),
        (
            (0, 0.975),
            (0.026, 1),
            (0.052, 0.977),
            (0.064, 0.927),
            (0.08, 0.978),
            (0.113, 0.965),
            (0.145, 0.892),
            (0.176, 0.794),
            (0.216, 0.747),
            (0.231, 0.754),
            (0.237, 0.681),
        ),
        0.43,
        0.73,
    ),
    # Dubrovnik 1950, https://noj.si/en/dubrovnik-chess-sets/dubrovnik-1950-official.html
    "jade": Pattern(
        "f0d8ad",
        "792a1e",
        "b7643e",
        "381c14",
        28,
        1.094,
        (0.82, 0.986, 1.135, 1.255, 1.39, 1.576),
        (
            # Keep the flat footprint. The steeper bevel leaves the centre
            # of mass outside either rim face when a piece tips onto it.
            (0, 0.92),
            (0.018, 0.955),
            (0.054, 1),
            (0.069, 0.994),
            (0.099, 0.931),
            (0.13, 0.819),
            (0.152, 0.721),
            (0.17, 0.716),
            (0.185, 0.792),
            (0.203, 0.756),
            (0.208, 0.658),
        ),
        0.38,
        0.71,
    ),
    # French Chavet, https://www.schaak-museum.nl/france/fra-staunton/
    "cobalt": Pattern(
        "ecd1a1",
        "231e1b",
        "af8d58",
        "170f08",
        22,
        1.016,
        (0.902, 1.04, 1.23, 1.319, 1.5, 1.676),
        (
            (0, 0.963),
            (0.017, 1),
            (0.058, 0.996),
            (0.068, 0.886),
            (0.078, 0.87),
            (0.085, 0.941),
            (0.11, 0.954),
            (0.137, 0.916),
            (0.17, 0.71),
            (0.185, 0.602),
            (0.203, 0.62),
            (0.21, 0.574),
        ),
        0.35,
        0.696,
    ),
    # Leuchars 1849, https://www.houseofstaunton.com/products/the-leuchars-series-vintage-luxury-chess-pieces-3-5-king
    "garnet": Pattern(
        "f6e0bb",
        "582116",
        "ac612a",
        "33160d",
        32,
        1.045,
        (0.918, 1.088, 1.29, 1.436, 1.6, 1.777),
        (
            (0, 0.98),
            (0.026, 1),
            (0.054, 0.981),
            (0.065, 0.883),
            (0.074, 0.881),
            (0.084, 0.945),
            (0.115, 0.962),
            (0.14, 0.932),
            (0.155, 0.802),
            (0.174, 0.765),
            (0.187, 0.776),
            (0.201, 0.727),
            (0.221, 0.665),
            (0.246, 0.619),
        ),
        0.39,
        0.754,
    ),
    # Riga Tal, https://sovietchesssets.com/2022/03/06/from-tallinn-to-tbilisi-the-evolution-of-the-tal-chess-pieces/
    "titanium": Pattern(
        "dfaa6c",
        "372322",
        "a77148",
        "1b130f",
        26,
        1.115,
        (0.849, 1.036, 1.198, 1.277, 1.485, 1.62),
        (
            (0, 0.971),
            (0.022, 1),
            (0.052, 1),
            (0.062, 0.941),
            (0.081, 0.941),
            (0.092, 0.991),
            (0.147, 0.991),
            (0.174, 0.962),
            (0.19, 0.907),
            (0.202, 0.774),
            (0.216, 0.635),
        ),
        0.396,
        0.697,
    ),
}


def dimensions(kind, setup):
    design = DESIGNS[setup.pieces]
    radii = (0.239, 0.276, 0.286, 0.275, 0.302, 0.315)
    unit = setup.pitch * setup.piece_scale
    i = "prnbqk".index(kind)
    return unit * design.heights[i], unit * radii[i] * design.width


def add_pieces(root, setup, *, practice=False, promotions=None):
    """Attach the pieces and return each starting square’s base radius in metres."""
    style = DESIGNS[setup.pieces]
    world, asset = root.find("worldbody"), root.find("asset")
    for name in ("light", "dark", "trim", "detail"):
        color = np.array(list(bytes.fromhex(getattr(style, name)))) / 255
        add(
            asset,
            "material",
            name="chess_" + name,
            rgba=[*color, 1],
            specular=0.58 if name == "trim" else 0.31,
            shininess=0.44,
        )
    radii = {}
    promoted = dict(promotions or {})
    for square, piece in sorted(chess.Board(setup.fen).piece_map().items()):
        name = chess.square_name(square)
        k = piece.symbol().lower()
        x, y = center(square, setup.pitch)
        # The starting square remains the stable body ID. Only the shape,
        # material details and mass properties follow the new identity.
        if name in promoted:
            k = promoted.pop(name)
            if piece.piece_type != chess.PAWN or k not in ("q", "r", "b", "n"):
                raise ValueError(f"Invalid pawn replacement at {name}")
        h, r = dimensions(k, setup)
        dx, dy, yaw = initial_offset(setup, square, piece.color, r, practice=practice)
        radii[name] = r
        b = add(
            world,
            "body",
            name="piece/" + name,
            pos=[x + dx, y + dy, 0.0001],
            euler=[0, 0, yaw if piece.color else np.pi + yaw],
        )
        add(b, "freejoint", name="piece/" + name)
        props = balance(setup, k, h, r)
        add(
            b,
            "inertial",
            pos=props.center,
            mass=props.mass,
            diaginertia=props.diagonal,
            quat=props.quaternion,
        )
        finish = "light" if piece.color else "dark"
        sculpt = Turned(asset, b, k, finish, h, r, style.sides, setup.simulator)
        sculpt.carve(setup.pieces, style)
        for geom in b.findall("geom"):
            geom.set("material", "chess_" + geom.get("material"))
    if promoted:
        raise ValueError("Unknown promoted pawn")
    return radii
