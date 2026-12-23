"""Lightweight set dressing. No decoration participates in collisions."""

import gzip
import math

import numpy as np

from .arms import mount_distance
from .mjcf import ASSETS, VISUAL, add, visual


def star_inlay(assets, world, length):
    """Fine brass marquetry around the chalet table. One visual mesh for the whole rim."""
    vertices, faces = [], []

    def facet(corners):
        i = len(vertices)
        # A shallow ridge catches the key without changing the physical tabletop.
        vertices.append((*np.mean(corners, axis=0), 0.00008))
        vertices.extend((*point, 0) for point in corners)
        faces.extend((i, i + 1 + j, i + 1 + (j + 1) % len(corners)) for j in range(len(corners)))

    def star(center, radius):
        for j in range(8):
            a = j * math.pi / 4
            u = np.array([math.cos(a), math.sin(a)]) * radius
            v = np.array([-u[1], u[0]]) * 0.111
            facet(
                [
                    center + 0.076 * u,
                    center + 0.34 * u - v,
                    center + (0.76 if j % 2 else 1) * u,
                    center + 0.34 * u + v,
                ]
            )

    def sprig(origin, along, inward, winding):
        # Tapered leaves fan in from the double rule on each side of a corner.
        for j in range(5):
            a = origin + along * (0.082 + 0.019 * j)
            b = a + (0.037 - 0.004 * j) * (along + 0.74 * inward)
            mid = 0.6 * a + 0.4 * b
            wide = 0.0048 * (inward - along)
            facet([a, mid - wide, b, mid + wide][::winding])

    x, y = 0.535, length
    for side in (-1, 1):
        for end in (-1, 1):
            star(np.array([side * (x - 0.087), end * (y - 0.087)]), 0.042)
        for normal, depth, span in ((np.array([side, 0]), x, y), (np.array([0, side]), y, x)):
            tangent = np.array([-normal[1], normal[0]])
            center = normal * (depth - 0.039)
            star(center, 0.028)
            for direction in (-1, 1):
                along = tangent * direction
                star(center + 0.051 * along, 0.012)
                # Keep faces pointing upwards on the mirrored half of each edge.
                corner = (depth - 0.038) * normal + (span - 0.038) * along
                sprig(corner, -along, -normal, -direction)
                for margin, width, gap in ((0.021, 0.0027, 0.034), (0.034, 0.0018, 0.079)):
                    a = (depth - margin) * normal
                    b = (span - margin) * along
                    strip = [
                        a + along * gap,
                        a + b,
                        a + b - width * normal,
                        a + along * gap - width * normal,
                    ]
                    facet(strip[::direction])
    add(assets, "mesh", name="marquetry", vertex=vertices, face=faces, inertia="shell", maxhullvert=32)
    add(assets, "material", name="gilt", rgba=[0.84, 0.59, 0.28, 1], specular=0.35, shininess=0.4)
    add(
        world,
        "geom",
        name="inlay",
        type="mesh",
        mesh="marquetry",
        pos=[0, 0, -0.0089],
        material="gilt",
        **VISUAL,
    )


def furnish(root, setup, rng):
    w = root.find("worldbody")
    a = root.find("asset")
    room = setup.room
    night = room in ("midnight", "neon", "orbit")
    small = setup.white == "so101"
    garden = room == "garden"
    concert = room == "concert"
    books = room == "library"
    timber = (0.35, 0.17, 0.089)
    brass = (0.68, 0.45, 0.21)
    iron = (0.071, 0.104, 0.132)
    frame = timber if books or concert or garden or room == "christmas" else iron
    accent = (0.14, 0.87, 1.0) if night else (0.98, 0.65, 0.29)
    key = np.array(
        (0.52, 0.59, 0.72) if night or room == "frost" else (0.62, 0.528, 0.452)
    ) * rng.uniform(0.965, 1.035)
    # Coloured rims catch the wrist and shoulders without adding a shadow pass.
    rim = {
        "orbit": (0.12, 0.34, 0.68),
        "midnight": (0.33, 0.15, 0.64),
        "garden": (0.28, 0.36, 0.14),
        "alpine": (0.22, 0.29, 0.45),
        "frost": (0.16, 0.30, 0.44),
        "neon": (0.62, 0.09, 0.3),
        "christmas": (0.52, 0.29, 0.13),
    }.get(room, (0.52, 0.23, 0.088))
    ratio = 0.55 if small else 1
    add(
        w,
        "light",
        pos=np.array([-1.15, 0.6, 1.3]) * ratio,
        dir=[1.15, -0.6, -1.1],
        castshadow="false",
        diffuse=rim,
        specular=rim,
        cutoff=47,
        attenuation=[1, 0.12, 0],
    )
    add(
        w,
        "light",
        pos=np.array([0.58, -0.69, 1.52]) * ratio,
        dir=[-0.58, 0.69, -1.52],
        diffuse=key,
        specular=[0.24, 0.23, 0.22],
        cutoff=35,
        exponent=3,
        attenuation=[1, 0.12, 0],
    )
    add(
        w,
        "light",
        pos=np.array([-1, 0.42, 0.83]) * ratio,
        dir=[1, -0.42, -0.83],
        castshadow="false",
        diffuse=[0.27, 0.14, 0.26] if night else [0.17, 0.16, 0.14],
        specular=[0.28, 0.21, 0.15],
        cutoff=65,
    )
    materials = ASSETS / "materials"
    add(
        a,
        "texture",
        name="sky",
        type="skybox",
        builtin="gradient",
        rgb1=iron,
        rgb2=frame,
        width=128,
        height=128,
    )
    # A single non-colliding static mesh. The light map is UV mapped onto
    # the shelves, upholstery, pottery and individual leaves in world space.
    rooms = ASSETS / "rooms"
    scale = 0.59 if small else 1
    filename = "club.obj"
    add(a, "mesh", name="club", file=filename, scale=[scale] * 3, inertia="shell", maxhullvert=64)
    add(a, "texture", name="interior", type="2d", file=rooms / (room + ".png"))
    add(
        a,
        "material",
        name="baked",
        texture="interior",
        emission=0.74,
        specular=0,
        shininess=0,
        rgba=[0.73, 0.73, 0.73, 1],
    )
    add(
        w,
        "geom",
        name="lounge",
        type="mesh",
        mesh="club",
        material="baked",
        pos=[-0.19 if small else 0, 0.217 if small else 0.244, -0.082 if small else 0],
        **VISUAL,
    )
    for name in ["wood", "floor"]:
        add(
            a,
            "texture",
            name=name,
            type="2d",
            file=materials / ("walnut.png" if name == "wood" else name + ".png"),
        )
    desk = {
        "midnight": (0.29, 0.36, 0.47),
        "neon": (0.37, 0.32, 0.51),
        "concert": (0.58, 0.31, 0.23),
        "lakeside": (0.86, 0.69, 0.56),
        "frost": (0.99, 0.97, 0.95),
        "garden": (0.57, 0.38, 0.29),
        "library": (0.53, 0.38, 0.29),
        "christmas": (0.46, 0.28, 0.21),
    }.get(room, (0.64, 0.51, 0.4))
    if room == "orbit":
        desk = (0.31, 0.38, 0.46)
    add(
        a,
        "material",
        name="desk",
        texture="floor" if room == "orbit" else "wood",
        rgba=(*desk, 1),
        specular=0.11,
        shininess=0.26,
    )
    add(a, "material", name="case", texture="wood", rgba=(0.52, 0.28, 0.14, 1), specular=0.1)
    # Match the baked strip under the furniture where the unbaked playing
    # floor starts. Keep it in the live lighting pass to receive shadows.
    ground = w.find("geom[@name='floor']")
    stain = (0.42, 0.54, 0.8) if night else (0.72, 0.57, 0.50)
    ground.attrib.pop("rgba", None)
    add(
        a,
        "material",
        name="tiles",
        texture="wood",
        texrepeat=[1.2, 1.2],
        rgba=[*stain, 1],
        specular=0.12,
    )
    add(a, "material", name="strip", rgba=(*accent, 1), emission=0.84)
    ground.set("material", "tiles")

    def box(pos, size, color, **kw):
        visual(w, "box", pos, size, color, **kw)

    def cylinder(pos, r, h, color, **kw):
        visual(w, "cylinder", pos, [r, h], color, **kw)

    if small:
        # Floor beneath the scaled room. Its front edge stays behind the match table.
        rise = 0.765 * (1 - scale) - 0.082
        box([-0.905, 0.217, -0.765 + rise / 2], [0.362, 1.38, rise / 2], "tiles")

    # The leather inlay stays flush with the top so captured pieces can still
    # be laid anywhere outside the grid.
    felt = {
        "alpine": (0.063, 0.198, 0.18),
        "frost": (0.15, 0.22, 0.27),
        "garden": (0.265, 0.235, 0.164),
        "library": (0.087, 0.17, 0.148),
        "concert": (0.26, 0.065, 0.08),
        "lakeside": (0.1, 0.255, 0.27),
        "christmas": (0.26, 0.046, 0.057),
    }.get(room, (0.066, 0.093, 0.156))
    add(
        a,
        "material",
        name="felt",
        texture="floor",
        rgba=[*felt, 1],
        texrepeat=[1.65, 1.65],
        specular=0.04,
    )
    p = setup.pitch
    box([0, 0, -0.009], [6.79 * p, 4.52 * p, 0.000046], "felt")
    for side in [-1, 1]:
        for offset in [0, 0.075]:
            box(
                [side * (6.79 - offset) * p, 0, -0.00893],
                [0.00065, (4.52 - offset) * p, 0.000008],
                brass,
            )
            box(
                [0, side * (4.52 - offset) * p, -0.00893],
                [(6.79 - offset) * p, 0.00065, 0.000008],
                brass,
            )
    # Feet sit on metal mounting plates with flush heads.
    for sign in (-1, 1):
        y = sign * mount_distance(setup.white, setup.pitch)
        if setup.white == "franka":
            y += 0.028 * sign
        r = {
            "franka": 0.128,
            "ur5e": 0.097,
            "so101": 0.068,
            "aloha": 0.095,
            "piper": 0.085,
            "iiwa": 0.138,
        }[setup.white]
        cylinder([0, y, -0.0078], r, 0.0016, iron)
        cylinder([0, y, -0.0061], r * 0.965, 0.0005, brass if not night else "strip")
        cylinder([0, y, -0.0054], r * 0.94, 0.0007, iron)
        for k in range(8):
            t = math.tau * (k + 0.5) / 8
            cylinder(
                [r * 0.865 * math.sin(t), y + r * 0.865 * math.cos(t), -0.0044],
                0.0025,
                0.0006,
                (0.57, 0.52, 0.45),
            )
    length = setup.table_half_length
    if room == "christmas":
        star_inlay(a, w, length)
    box([0, 0, -0.037], [0.535, length, 0.028], "desk")
    box([0, 0, -0.071], [0.53, length - 0.005, 0.006], frame)
    box([0, 0, -0.078], [0.529, length - 0.006, 0.002], "strip" if night else brass)
    for s in [-1, 1]:
        for k in [-1, 1]:
            box([s * 0.48, k * (length - 0.066), -0.42], [0.028, 0.028, 0.34], frame)
            box([s * 0.48, k * (length - 0.066), -0.149], [0.031, 0.031, 0.007], brass)
        box([s * 0.49, 0, -0.125], [0.014, length - 0.043, 0.041], frame)
        box([0, s * (length - 0.065), -0.125], [0.49, 0.014, 0.041], frame)
        # Thin dividers mark the off-board capture areas.
        for off in [0.6, 2.41]:
            box(
                [s * (4 + off) * setup.pitch, 0, -0.00891],
                [0.00055, 4 * setup.pitch, 0.00004],
                "strip" if night else brass,
            )
        for k in [-1, 1]:
            box(
                [s * 5.505 * setup.pitch, k * 4 * setup.pitch, -0.00891],
                [0.91 * setup.pitch, 0.00055, 0.00004],
                "strip" if night else brass,
            )
    p = setup.pitch
    for sign in [-1, 1]:
        for n in [0, 1]:

            def border(offset, width, height, color, level):
                xyz = [sign * offset * p, 0, level]
                size = [width * p, 4.31 * p, height]
                box([*xyz[:2][:: 1 - 2 * n], level], [*size[:2][:: 1 - 2 * n], height], color)

            border(4.16, 0.155, 0.000075, "case" if not night else iron, -0.00006)
            for x in [4.04, 4.28]:
                border(x, 0.013, 0.00002, brass if not night else "strip", 0.00004)
            for i in range(8):
                xy = [sign * 4.16 * p, (i - 3.5) * p]
                cylinder([*xy[:: 1 - 2 * n], 0.00009], 0.028 * p, 0.00004, brass)

    return {filename: gzip.decompress((rooms / (room + ".obj.gz")).read_bytes())}
