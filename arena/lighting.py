"""World-space lighting rigs shared by every camera and both players."""

import math
from dataclasses import dataclass

import numpy as np

AZIMUTH_DEG = 29


@dataclass(frozen=True)
class Rig:
    position: tuple
    key: tuple
    rim: tuple
    ambient: tuple
    room: tuple


RIGS = {
    "daylight": Rig(
        (-0.85, -0.45, 1.8),
        (0.63, 0.69, 0.76),
        (0.38, 0.34, 0.27),
        (0.46, 0.48, 0.52),
        (0.96, 1.01, 1.06),
    ),
    "sunset": Rig(
        (1.45, 0.85, 0.89),
        (1.23, 0.68, 0.30),
        (0.58, 0.23, 0.15),
        (0.35, 0.28, 0.33),
        (1.13, 0.81, 0.64),
    ),
    "moonlight": Rig(
        (-1.15, 0.86, 1.08),
        (0.49, 0.74, 1.05),
        (0.74, 0.27, 0.50),
        (0.21, 0.27, 0.415),
        (0.54, 0.66, 0.97),
    ),
}


def relight(model, setup):
    if setup.lighting == "venue":
        return
    rig = RIGS[setup.lighting]
    size = 0.55 if setup.white == "so101" else 1
    key = np.array(rig.position)
    rim = np.array([-key[0], -key[1], 0.98])
    for index, position, colour in [(1, key, rig.key), (0, rim, rig.rim)]:
        model.light_pos[index] = position * size
        model.light_dir[index] = -position / np.linalg.norm(position)
        model.light_diffuse[index] = colour
        model.light_specular[index] = np.array(colour) * 0.52
        model.light_cutoff[index] = 48
    head = model.vis.headlight
    head.ambient[:] = rig.ambient
    head.diffuse[:] = (0.20, 0.20, 0.21)
    head.specular[:] = (0.07, 0.07, 0.08)
    model.mat("baked").rgba[:3] *= rig.room


def daylight(cycle, seconds):
    """Art-directed afternoon. Both terms are continuous in elapsed game time."""
    if cycle == "fixed":
        return 0.0, 0.0
    if cycle not in ("afternoon", "clouds") or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid light cycle or game time")
    minutes = seconds / 60
    # Slow down as the sun approaches the horizon. Long matches stay readable.
    late = math.tanh(minutes / 110)
    cloud = 0.0
    if cycle == "clouds":
        # A shared weather track, with a smooth fade on both edges of each passing cloud.
        for peak, width, depth in (
            (6, 5, 0.7),
            (26, 9, 1),
            (45, 4, 0.5),
            (64, 11, 0.85),
            (81, 5, 0.55),
        ):
            u = (minutes % 90 - peak) / width
            if abs(u) < 1:
                cloud = depth * (1 + math.cos(u * math.pi)) / 2
                break
    return late, cloud


class Daylight:
    """Seek from the original rig on every update. No dependence on camera or frame rate."""

    def __init__(self, m, cycle):
        self.cycle = cycle
        self.origin = m.light_pos[1].copy()
        self.direction = m.light_dir[1].copy()
        self.diffuse = m.light_diffuse[1].copy()
        self.specular = m.light_specular[1].copy()
        self.sky = m.vis.headlight.ambient.copy()
        self.room = m.mat("baked").rgba[:3].copy()

    def apply(self, m, seconds):
        late, cloud = daylight(self.cycle, seconds)
        # Follow a fixed-radius arc, retaining the spot's aim at the board centre.
        x, y, z = -self.direction
        az = math.atan2(y, x) + math.radians(AZIMUTH_DEG) * late
        el = math.atan2(z, math.hypot(x, y)) * (1 - 0.30 * late)
        direction = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
        m.light_dir[1] = -direction if late else self.direction
        m.light_pos[1] = direction * np.linalg.norm(self.origin) if late else self.origin
        # The direct light warms faster than the skylight. A cloud softens direct
        # light and leaves the fixed indoor fill to illuminate the shaded side.
        sun = (1 + late * np.array([0.04, -0.22, -0.48])) * (1 - 0.46 * cloud)
        m.light_diffuse[1] = self.diffuse * sun
        m.light_specular[1] = self.specular * sun
        m.vis.headlight.ambient[:] = (
            self.sky * (1 - late * np.array([0.05, 0.13, 0.2])) * (1 - 0.04 * cloud)
        )
        m.mat("baked").rgba[:3] = (
            self.room * (1 - late * np.array([0.015, 0.10, 0.19])) * (1 - 0.08 * cloud)
        )


# Centre and four points on a small horizontal emitter. The fixed pattern
# avoids shimmer between calls and stays inside the eight OpenGL light slots.
_AREA_OFFSETS = np.array(
    [[0.037, 0.015, 0], [-0.015, 0.037, 0], [-0.037, -0.015, 0], [0.015, -0.037, 0]]
)


def soften_key(scene):
    """Split the key light in the transient MuJoCo render scene only."""
    key = next(light for light in scene.lights[: scene.nlight] if light.castshadow)
    samples = len(_AREA_OFFSETS) + 1
    key.diffuse[:] /= samples
    key.specular[:] /= samples
    # Keep the angular size of the source constant for the small SO-101 rig.
    for pos in key.pos + np.linalg.norm(key.pos) * _AREA_OFFSETS:
        light = scene.lights[scene.nlight]
        for attr in (
            "id",
            "type",
            "castshadow",
            "cutoff",
            "exponent",
            "attenuation",
            "diffuse",
            "specular",
        ):
            setattr(light, attr, getattr(key, attr))
        light.pos[:] = pos
        light.dir[:] = -pos / np.linalg.norm(pos)
        scene.nlight += 1
