"""The only consumer of simulator truth. The players never get a reference to this object."""

from dataclasses import dataclass
from math import hypot, isfinite

import chess

SIDES = ("white", "black")
MAX_OVERHANG_MM = 2.0
MAX_OVERHANG_DIAMETER_FRACTION = 0.10
EDGE_EPSILON = 1e-7  # metres


def side_name(color):
    return "white" if color else "black"


def center(square, pitch):
    return ((chess.square_file(square) - 3.5) * pitch, (chess.square_rank(square) - 3.5) * pitch)


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    z: float
    radius: float
    tilt: float = 0.0  # degrees away from vertical
    speed: float = 0.0  # m/s
    spin: float = 0.0  # rad/s
    touching_arm: bool = False
    overlaps_board: bool = True  # physical projection of the entire piece, including fallen pieces

    def overhang(self, square, pitch):
        """Distance in metres beyond the most crossed edge of the assigned square."""
        cx, cy = center(square, pitch)
        return max(0.0, max(abs(self.x - cx), abs(self.y - cy)) + self.radius - pitch / 2)

    @property
    def allowance(self):
        return min(MAX_OVERHANG_MM / 1000, 2 * self.radius * MAX_OVERHANG_DIAMETER_FRACTION)

    @property
    def fallen(self):
        return self.tilt > 10

    def instability(self, *, captured):
        if self.touching_arm:
            return "contact"
        if not captured and not self.fallen and abs(self.z) > 0.001:
            return "height"
        if self.speed > (0.015 if captured else 0.005):
            return "speed"
        if self.spin > (0.5 if captured else 0.25):
            return "spin"
        return None

    def problem(self, square, pitch, *, initial=False, unstable=False):
        if not all(
            map(isfinite, (self.x, self.y, self.z, self.radius, self.tilt, self.speed, self.spin))
        ):
            raise RuntimeError("Invalid physical state")
        if square is None:
            if self.overlaps_board:
                return "captured_on_board"
        elif self.fallen:
            return "fallen_piece"
        elif self.overhang(square, pitch) > (0 if initial else self.allowance) + EDGE_EPSILON:
            return "outside_square"
        if unstable or self.instability(captured=square is None):
            return "capture_not_released" if square is None else "unsettled_piece"
        return None


@dataclass(frozen=True)
class Result:
    reason: str
    winner: str | None

    @property
    def score(self):
        if self.reason == "double_forfeit":
            return "0-0"
        return {"white": "1-0", "black": "0-1", None: "1/2-1/2"}[self.winner]


class Referee:
    def __init__(self, fen, pitch):
        self.board = chess.Board(fen)
        if not self.board.is_valid():
            raise ValueError("The starting FEN is not a valid position")
        self.pitch = pitch
        # Each body is permanently identified by its starting square. In particular
        # an exchanged pair of same-colour pawns cannot hide an illegal second move.
        self.ids = {sq: chess.square_name(sq) for sq in self.board.piece_map()}
        self.all_ids = set(self.ids.values())
        self.result = self.outcome()

    @property
    def side(self):
        return side_name(self.board.turn)

    def outcome(self):
        outcome = self.board.outcome(claim_draw=False)
        if outcome is not None:
            return Result(
                outcome.termination.name.lower(),
                None if outcome.winner is None else side_name(outcome.winner),
            )
        return None

    def lose(self, reason):
        if self.result is not None:
            raise RuntimeError("Game already over")
        self.result = Result(reason, side_name(not self.board.turn))

    def after(self, move):
        ids = self.ids.copy()
        src, dst = move.from_square, move.to_square
        if self.board.is_en_passant(move):
            del ids[dst - 8 if self.board.turn else dst + 8]
        if self.board.is_castling(move):
            rank = chess.square_rank(src)
            short = self.board.is_kingside_castling(move)
            ids[chess.square(5 if short else 3, rank)] = ids.pop(chess.square(7 if short else 0, rank))
        ids[dst] = ids.pop(src)
        return ids

    def stability_details(self, poses, squares, problems):
        pieces = {name: self.board.piece_type_at(sq) for sq, name in self.ids.items()}
        details = []
        for name in problems:
            square = squares.get(name)
            details.append(
                dict(
                    piece=chess.piece_name(pieces[name]) if name in pieces else "piece",
                    square=chess.square_name(square) if square is not None else None,
                    cause=poses[name].instability(captured=square is None) or "window",
                )
            )
        return details

    def submit(self, poses: dict[str, Pose], promotion="q", *, unstable=()):
        if self.result is not None:
            raise RuntimeError("Game already over")
        if poses.keys() != self.all_ids:
            raise RuntimeError("Incomplete simulator snapshot")
        if promotion not in ("q", "r", "b", "n"):
            raise ValueError("Invalid promotion")
        best = None
        placement = None
        for move in self.board.legal_moves:
            if move.promotion and chess.piece_symbol(move.promotion) != promotion:
                continue
            ids = self.after(move)
            squares = {name: sq for sq, name in ids.items()}
            problems = {
                name: issue
                for name, p in poses.items()
                if (
                    issue := p.problem(
                        squares.get(name),
                        self.pitch,
                        unstable=name in unstable,
                    )
                )
            }
            if not problems:
                x, y = center(move.to_square, self.pitch)
                pose = poses[ids[move.to_square]]
                report = dict(
                    uci=move.uci(),
                    san=self.board.san(move),
                    error_mm=1000 * hypot(pose.x - x, pose.y - y),
                    overhang_mm=1000 * pose.overhang(move.to_square, self.pitch),
                    allowance_mm=1000 * pose.allowance,
                    captured=sorted(set(self.ids.values()) - set(ids.values())),
                )
                self.ids = ids
                self.board.push(move)
                self.result = self.outcome()
                return report
            # Check the actual squares before attributing a loss to motion. A
            # wobbling piece on the wrong square cannot explain a legal move.
            if all(v in ("unsettled_piece", "capture_not_released") for v in problems.values()):
                details = self.stability_details(poses, squares, problems)
                self.lose("unsettled_piece")
                return dict(
                    violations_at_closest_legal_position=problems,
                    rejected_stability=dict(san=self.board.san(move), pieces=details),
                )
            if best is None or len(problems) < len(best):
                best = problems
            # Only identify a near miss if every other piece matches this legal
            # move and the remaining base centre is actually in the right square.
            if len(problems) != 1 or "outside_square" not in problems.values():
                continue
            name = next(iter(problems))
            square, pose = squares[name], poses[name]
            overhang = pose.overhang(square, self.pitch)
            if overhang >= pose.radius:
                continue
            best = problems
            previous = next(sq for sq, body in self.ids.items() if body == name)
            placement = dict(
                san=self.board.san(move),
                square=chess.square_name(square),
                piece=chess.piece_name(self.board.piece_type_at(previous)),
                overhang_mm=1000 * overhang,
                allowance_mm=1000 * pose.allowance,
            )
        # Captured casualties are exempt from the upright check, including en passant.
        fallen = any(poses[name].fallen and poses[name].overlaps_board for name in self.ids.values())
        self.lose("fallen_piece" if fallen else "illegal_move")
        report = {"violations_at_closest_legal_position": best}
        if placement:
            report["rejected_placement"] = placement
        return report
