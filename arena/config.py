"""Environments of the benchmark: engines, arms, rooms, chess sets, cameras and lighting."""

from dataclasses import dataclass

import chess


@dataclass(frozen=True)
class Simulator:
    """Solver steps per 2 ms arena tick. Some arms need finer steps to hold a piece."""

    substeps: int
    finer: dict
    requires_kit: bool = False


BACKENDS = {
    "mujoco": Simulator(2, {"franka": 4, "piper": 4}),
    "physx": Simulator(1, {"franka": 2, "iiwa": 2, "piper": 4}),
    "isaac": Simulator(2, {"iiwa": 4, "so101": 4, "ur5e": 4}, requires_kit=True),
}
SIMULATORS = tuple(BACKENDS)
STANDARD_SIMULATORS = tuple(key for key, backend in BACKENDS.items() if not backend.requires_kit)
TICK_SECONDS = 0.002

RENDERERS = ("mujoco", "studio", "ink")
LIGHTING = ("venue", "daylight", "sunset", "moonlight")
LIGHT_CYCLES = ("fixed", "afternoon", "clouds")
DEFAULT_LIGHT_CYCLE = "clouds"
LAYOUTS = ("centered", "random")
ARMS = ("franka", "so101", "ur5e", "aloha", "piper", "iiwa")
VENUES = {
    "alpine": "The Knight Lounge",
    "midnight": "Listening Room",
    "library": "The Reading Room",
    "garden": "Tea Pavilion",
    "orbit": "Orbital Station",
    "lakeside": "Sun Gallery",
    "concert": "Trophy Hall",
    "frost": "Nordic Studio",
    "neon": "Synthwave Club",
    "christmas": "Christmas Chalet",
}
ROOMS = tuple(VENUES)
SETS = ("walnut", "jade", "cobalt", "garnet", "titanium")
PIECE_SCALES = (0.85, 1.0, 1.15)
PIECE_WEIGHTS = ("unweighted", "weighted")
RIGS = ("overhead", "corner", "stereo")


@dataclass(frozen=True)
class Setup:
    room: str = "alpine"
    pieces: str = "walnut"
    square_mm: float = 46
    white: str = "franka"
    black: str = "franka"
    cameras: str = "overhead"
    seed: int = 7
    fen: str = chess.STARTING_FEN
    simulator: str = "mujoco"
    piece_scale: float = 1.0
    piece_weight: str = "weighted"
    renderer: str = "mujoco"
    lighting: str = "venue"
    light_cycle: str = DEFAULT_LIGHT_CYCLE
    layout: str = "centered"

    def __post_init__(self):
        if self.piece_weight not in PIECE_WEIGHTS:
            raise ValueError("Unknown piece weight")
        low, high = PIECE_SCALES[0], PIECE_SCALES[-1]
        if not low <= self.piece_scale <= high:
            raise ValueError(f"Piece scale must be between {low} and {high}")
        if self.simulator not in SIMULATORS:
            raise ValueError("Unknown simulator")
        if self.renderer not in RENDERERS or self.lighting not in LIGHTING:
            raise ValueError("Unknown renderer or lighting")
        if self.light_cycle not in LIGHT_CYCLES:
            raise ValueError("Unknown lighting cycle")
        if self.layout not in LAYOUTS:
            raise ValueError("Unknown starting layout")
        if self.layout != "centered" and self.fen != chess.STARTING_FEN:
            raise ValueError("Random layouts require the standard starting position")
        if self.room not in ROOMS or self.pieces not in SETS or self.cameras not in RIGS:
            raise ValueError("Unknown room, piece set or cameras")
        if self.white not in ARMS or self.black not in ARMS:
            raise ValueError("Unknown arm")
        if self.white != self.black:
            raise ValueError("Both seats must have the same embodiment")
        limit = {"so101": 32, "aloha": 50, "piper": 46}.get(self.white, 52)
        if not 28 <= self.square_mm <= limit or not 0 <= self.seed < 2**32:
            raise ValueError(f"Use 28–{limit} mm squares and an unsigned 32-bit seed")
        if not chess.Board(self.fen).is_valid():
            raise ValueError("Invalid FEN")

    @property
    def solver_steps(self):
        """Native steps per 2 ms arena tick."""
        backend = BACKENDS[self.simulator]
        return backend.finer.get(self.white, backend.substeps)

    @property
    def timestep(self):
        return TICK_SECONDS / self.solver_steps

    @property
    def shared_board(self):
        return self.cameras != "corner"

    @property
    def table_half_length(self):
        return 0.78 if self.white == "iiwa" else 0.69

    @property
    def pitch(self):
        return self.square_mm / 1000


PRESETS = {
    "summit": Setup(),
    "metro": Setup("midnight", "cobalt", 50, "ur5e", "ur5e", "corner"),
    "study": Setup("library", "jade", 30, "so101", "so101", "stereo"),
    "exchange": Setup("concert", "garnet", 40, "franka", "franka", "overhead"),
    "mini": Setup("garden", "jade", 32, "so101", "so101", "corner"),
    "orbital": Setup("orbit", "titanium", 48, "ur5e", "ur5e", "stereo"),
    "terrace": Setup("lakeside", "walnut", 42, "franka", "franka", "corner"),
    "winter": Setup("frost", "garnet", 31, "so101", "so101", "overhead"),
    "arcade": Setup("neon", "titanium", 44, "ur5e", "ur5e", "overhead"),
    "aloha": Setup("lakeside", "walnut", 46, "aloha", "aloha", "stereo"),
    "piper": Setup("midnight", "jade", 44, "piper", "piper", "corner"),
    "iiwa": Setup("concert", "walnut", 50, "iiwa", "iiwa", "stereo"),
    "christmas": Setup("christmas", "jade", 48, "ur5e", "ur5e", "overhead"),
}
