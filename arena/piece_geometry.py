"""Visible chess meshes and their convex collision surfaces."""

from math import cos, pi, sin, tau

import numpy as np
from scipy.spatial import ConvexHull

from .mjcf import HIDDEN, VISUAL, add, orient
from .piece_contacts import ISAAC_HULL_LIMIT, isaac_mitre, isaac_sectors, sapien_band


def circle(n):
    for i in range(n):
        a = i * tau / n
        yield cos(a), sin(a), a


class Sculpt:
    """Convex sections of a lathe or prism, with local X/Y in base radii and Z in piece heights."""

    def __init__(self, asset, body, kind, finish, h, r, sides, simulator):
        self.asset, self.body, self.kind, self.finish = asset, body, kind, finish
        self.h, self.r, self.sides = h, r, sides
        self.scale = np.array([r, r, h])
        self.simulator = simulator
        self.count = 0

    def hull(self, vertices, mat=None, **attrs):
        key = f"{self.kind}_{self.count}"
        self.count += 1
        if self.asset.find(f"mesh[@name='{key}']") is None:
            add(self.asset, "mesh", name=key, vertex=np.asarray(vertices) * self.scale)
        add(self.body, "geom", type="mesh", material=mat or self.finish, mesh=key, **attrs)

    def box(self, z, rx, ry, rz, mat=None, x=0, y=0, rot=(0, 0, 0)):
        add(
            self.body,
            "geom",
            type="box",
            pos=np.array([x, y, z]) * self.scale,
            size=np.array([rx, ry, rz]) * self.scale,
            material=mat or self.finish,
            quat=orient(rot),
        )

    def oval(self, z, rx, ry, rz, mat=None, x=0, y=0):
        add(
            self.body,
            "geom",
            type="ellipsoid",
            pos=np.array([x, y, z]) * self.scale,
            size=np.array([rx, ry, rz]) * self.scale,
            material=mat or self.finish,
        )

    def bead(self, z, r, mat="trim", x=0, y=0):
        add(
            self.body,
            "geom",
            type="sphere",
            pos=np.array([x, y, z]) * self.scale,
            size=[r * self.r],
            material=mat or self.finish,
        )


def _band_faces(pair):
    """Outward side faces of a convex band between two parallel knight rings."""
    n = len(pair[0])
    points = pair.reshape(-1, 3)
    hull = ConvexHull(points)
    # Omit the two end caps. Adjacent bands share the same ring, so the
    # visible mesh only needs caps at the two ends of the complete loft.
    indices = hull.simplices
    side = (indices.min(axis=1) < n) & (indices.max(axis=1) >= n)
    faces = indices[side]
    a, b, c = points[faces].transpose(1, 0, 2)
    flipped = (np.cross(b - a, c - a) * hull.equations[side, :3]).sum(axis=1) < 0
    faces[flipped] = faces[flipped, ::-1]
    return faces


class Turned(Sculpt):
    """Render smooth, continuous skins over matching convex contact sections."""

    def loft(self, rings, mat=None):
        # A knight's rings change shape and centre. Even adjacent quads
        # can be non-planar, so use the actual hull faces for the skin.
        cuts = range(1, len(rings) - 1)
        self._surface(np.asarray(rings), cuts, mat, faceted=True)

    def _surface(self, rings, cuts, mat, *, faceted=False):
        for a, b in zip((0, *cuts), (*cuts, len(rings) - 1)):
            section = rings[a : b + 1]
            if self.simulator == "physx":
                self.hull(sapien_band(rings, a, b, self.scale, faceted), mat, **HIDDEN)
            elif self.simulator == "isaac" and section.size // 3 > ISAAC_HULL_LIMIT:
                for part in isaac_sectors(section):
                    self.hull(part, mat, **HIDDEN)
            else:
                self.hull(section.reshape(-1, 3), mat, **HIDDEN)
        key = f"{self.kind}_{self.count}_skin"
        if self.asset.find(f"mesh[@name='{key}']") is None:
            count, n = rings.shape[:2]
            i = np.arange(n)
            j = (i + 1) % n
            faces = []
            for row in range(count - 1):
                if faceted:
                    faces.append(_band_faces(rings[row : row + 2]) + row * n)
                    continue
                a, b = i + row * n, j + row * n
                faces.extend([np.column_stack((a, b, a + n)), np.column_stack((a + n, b, b + n))])
            for start, reverse in [(0, True), ((count - 1) * n, False)]:
                fan = np.column_stack((i[1:-1] * 0, i[1:-1], i[2:])) + start
                faces.append(fan[:, ::-1] if reverse else fan)
            add(
                self.asset,
                "mesh",
                name=key,
                vertex=rings * self.scale,
                face=np.vstack(faces),
                smoothnormal="true",
            )
        add(self.body, "geom", type="mesh", mesh=key, material=mat or self.finish, **VISUAL)

    def turn(self, profile, mat=None):
        # A solid of revolution is convex while dr/dz never increases.
        # Break at every increase or a hull will fill the recess.
        z, r = np.asarray(profile).T
        slopes = np.diff(r) / np.diff(z)
        cuts = np.flatnonzero(np.diff(slopes) > 0) + 1
        rings = [[(x * r, y * r, z) for x, y, _ in circle(self.sides)] for z, r in profile]
        self._surface(np.asarray(rings), cuts, mat)

    def carve(self, key, design):
        k = self.kind
        self.key = key
        self.other = "dark" if self.finish == "light" else "light"
        # Scale the turned foot separately on the squat pieces.
        foot = [(z * {"p": 1.31, "n": 1.19, "r": 1.08}.get(k, 1.0), r) for z, r in design.foot]
        z0, r0 = foot[-1]
        if k == "r":
            self.tower(foot)
            return
        if k == "n":
            seat = 0.377 if key == "titanium" else 0.421
            self.turn(
                foot
                + [
                    (z0 + 0.026, 0.60),
                    (seat - 0.073, 0.585),
                    (seat - 0.044, 0.747),
                    (seat - 0.018, 0.837),
                    (seat, 0.806),
                ],
            )
            self.knight(seat)
            return
        pawn = k == "p"
        top = 0.671 if pawn else 0.60 if k == "b" else 0.578 if k == "q" else 0.561
        neck = design.neck + (0.044 if pawn else 0)
        rim = design.collar + (0.033 if pawn else 0)
        shaft = [
            (z0 + (top - z0) * t, neck + (r0 - neck) * (1 - t) ** 2.65)
            for t in (0.16, 0.37, 0.63, 0.89, 1)
        ]
        shoulder = [
            (top + 0.017, neck + 0.056),
            (top + 0.043, rim - 0.046),
            (top + 0.058, rim),
            (top + 0.074, rim - 0.022),
            (top + 0.084, neck + 0.012),
        ]
        if not pawn:
            shoulder += [
                (top + 0.096, 0.496),
                (top + 0.107, rim - 0.081),
                (top + 0.12, rim - 0.097),
                (top + 0.132, 0.47),
            ]
            if key in ("garnet", "titanium", "walnut"):
                shoulder += [(top + 0.14, 0.52), (top + 0.15, 0.582), (top + 0.166, 0.512)]
        self.turn(foot + shaft + shoulder)
        base = shoulder[-1][0] - 0.004
        if pawn:
            r = {"walnut": 0.676, "jade": 0.626, "cobalt": 0.717, "garnet": 0.697, "titanium": 0.648}[
                key
            ]
            rz = r * self.r / self.h
            self.oval(1 - rz, r, r, rz)
        elif k == "b":
            self.mitre(base)
        elif k == "q":
            self.coronet(base)
        else:
            self.king(base)

    def tower(self, foot):
        thick = self.key in ("jade", "titanium")
        neck = 0.61 if thick else 0.511
        width = 0.853 if thick else 0.794
        shaft = [
            (0.331, neck + 0.055),
            (0.51, neck),
            (0.651, neck),
            (0.677, neck + 0.042),
            (0.7, width - 0.008),
            (0.722, width),
            (0.741, width - 0.069),
            (0.76, width - 0.08),
            (0.775, width + 0.019),
            (0.899, width + 0.035),
        ]
        self.turn(foot + shaft)
        count = {"walnut": 6, "jade": 5, "cobalt": 4, "garnet": 6, "titanium": 5}[self.key]
        for _, _, a in circle(count):
            # Annular merlons instead of boxes sticking out through the tower.
            self.hull(
                [
                    (r * cos(t), r * sin(t), z)
                    for z in (0.893, 1.0)
                    for r in (width - 0.239, width + 0.035)
                    for t in np.linspace(a - 1.99 / count, a + 1.99 / count, 5)
                ]
            )

    def king(self, base):
        bulb = self.key == "jade"
        tal = self.key == "titanium"
        end = 0.878 if bulb or tal else 0.831
        w = 0.631 if self.key == "garnet" else 0.68
        self.turn(
            [
                (base, 0.46),
                (base + 0.027, 0.485),
                (end - 0.047, w - 0.051),
                (end - 0.027, w),
                (end - 0.013, w - 0.02),
                (end, 0.32),
                (end + 0.007, 0.251),
            ]
        )
        if bulb:
            self.bead(0.936, 0.064 * self.h / self.r, None)
        elif tal:
            self.turn(
                [(0.867, 0.19), (0.91, 0.22), (0.946, 0.172), (0.993, 0.211), (1, 0.14)], mat=self.other
            )
        else:
            self.turn([(0.827, 0.24), (0.847, 0.219), (0.869, 0.141)])
            self.box(0.928, 0.115, 0.108, 0.072)
            self.box(0.932, 0.352, 0.109, 0.021)
            if self.key == "walnut":
                for x in (-0.264, 0.264):
                    self.oval(0.932, 0.118, 0.113, 0.028, x=x)
                self.oval(0.98, 0.141, 0.12, 0.02)
            if self.key == "cobalt":
                for x in (-0.284, 0.284):
                    self.bead(0.932, 0.127, None, x)

    def coronet(self, base):
        count = {"walnut": 8, "jade": 10, "cobalt": 6, "garnet": 9, "titanium": 7}[self.key]
        peak = 0.939 if self.key == "garnet" else 0.915
        radius = 0.719 if self.key in ("jade", "garnet") else 0.654
        profile = [(base, 0.442), (base + 0.034, 0.472), (0.837, radius - 0.083), (0.859, radius)]
        self.turn(profile)
        # Cut valleys between the points. Each tooth is a collision surface too.
        for _, _, angle in circle(count):
            verts = []
            for t in np.linspace(-1, 1, 5):
                a = angle + t * pi / count
                z = peak - (peak - 0.861) * abs(t) ** 0.88
                for h, r in (
                    (0.853, radius * 0.99),
                    (0.853, 0.342),
                    (z, radius + 0.018),
                    (z - 0.008, radius - 0.134),
                ):
                    verts.append((cos(a) * r, sin(a) * r, h))
            self.hull(verts)
        self.oval(0.874, 0.455, 0.455, 0.071)
        self.bead(0.956, 0.044 * self.h / self.r, self.other if self.key == "titanium" else None)

    def mitre(self, base):
        cap = self.key in ("jade", "titanium")
        if self.key == "jade":
            self.turn([(base, 0.364), (0.785, 0.453), (0.861, 0.485), (0.90, 0.35), (0.914, 0.185)])
        else:
            # Cut a real oblique slot using two clipped convex halves.
            self.turn([(base, 0.375), (0.796, 0.547), (0.826, 0.569)])
            profile = [(0.826, 0.569), (0.856, 0.556), (0.884, 0.494), (0.917, 0.342), (0.932, 0.226)]
            for sign in (-1, 1):
                verts = []
                for z, r in profile:
                    y = (z - 0.871) * 5.54 + 0.061 * sign
                    for x, b, _ in circle(36):
                        if (b * r - y) * sign >= 0:
                            verts.append((r * x, r * b, z))
                    if abs(y) < r:
                        verts.extend([(s * (r * r - y * y) ** 0.5, y, z) for s in (-1, 1)])
                if self.simulator == "isaac" and len(verts) > ISAAC_HULL_LIMIT:
                    self.hull(verts, **VISUAL)
                    for part in isaac_mitre(np.asarray(verts)):
                        self.hull(part, **HIDDEN)
                else:
                    self.hull(verts)
        rz = 0.051 if cap else 0.042
        self.oval(
            1 - rz, 0.248 if cap else 0.213, 0.248 if cap else 0.213, rz, self.other if cap else None
        )

    def knight(self, base):
        # Progressively narrower sections describe the chest, poll and mane.
        # Y points down the board. The muzzle is a second, tilted loft.
        lean = {"walnut": 0.019, "jade": 0.062, "cobalt": -0.028, "garnet": 0.112, "titanium": 0.192}[
            self.key
        ]
        # Muzzle height, cheek width and mane depth on the five patterns.
        muzzle, cheek, crest = {
            "walnut": (0.684, 1.0, 0.112),
            "jade": (0.646, 0.933, 0.184),
            "cobalt": (0.723, 0.96, 0.072),
            "garnet": (0.688, 1.045, 0.216),
            "titanium": (0.777, 1.131, 0.089),
        }[self.key]
        rows = [
            (base - 0.006, 0.519, -0.649, 0.633),
            (0.487, 0.486, -0.677, 0.611),
            (0.57, 0.454, -0.688, 0.41),
            (0.666, 0.377, -0.68, 0.188),
            (0.734, 0.344, -0.579, 0.16),
            (0.828, 0.323, -0.472, 0.181),
            (0.906, 0.265, -0.344, 0.132),
            (0.939, 0.177, -0.247, 0.052),
        ]
        neck = []
        for z, w, back, front in rows:
            mid = (back + front) / 2 - lean * np.sin((z - base) * pi * 1.84)
            neck.append([(w * x, mid + (front - back) * y / 2, z) for x, y, _ in circle(18)])
        self.loft(neck)
        mane = []
        for row, ring in zip(rows, neck):
            z = row[0]
            back = min(v[1] for v in ring)
            thickness = crest * (0.42 + 0.58 * np.sin((z - base) * pi * 1.75))
            # Narrow laurel ridge on the English pattern, deeper comb in Dubrovnik.
            mane.append([(0.137 * x, back + 0.024 + thickness * y, z) for x, y, _ in circle(12)])
        self.loft(mane)
        if self.key in ("jade", "garnet"):
            for j in range(9):
                z = 0.508 + 0.046 * j
                y = np.interp(z, [row[0] for row in rows], [min(v[1] for v in ring) for ring in mane])
                self.oval(z, 0.147, 0.086, 0.029, y=max(y + 0.036, -0.898))
        # Horizontal rings around the head. Their axes follow the nose.
        face = []
        for y, z, w, h in [
            (-0.217, 0.829, 0.263, 0.085),
            (0.048, 0.819, 0.354, 0.111),
            (0.242, 0.786, 0.305, 0.094),
            (0.453, (0.78 + muzzle) / 2, 0.228, 0.067),
            (0.658, muzzle + 0.017, 0.211, 0.067),
            (0.749, muzzle, 0.231, 0.066),
            (0.852, muzzle, 0.199, 0.042),
            (0.876, muzzle, 0.021, 0.018),
        ]:
            # The French horse has a planar cut across the brow and a square nose.
            exponent = 0.58 if self.key == "cobalt" else 1
            face.append(
                [
                    (
                        np.sign(x) * abs(x) ** exponent * w * cheek,
                        y,
                        z - np.sign(b) * abs(b) ** exponent * h,
                    )
                    for x, b, _ in circle(20)
                ]
            )
        self.loft(face)
        for sign in [-1, 1]:
            self.oval(0.798, 0.106, 0.228, 0.078, x=sign * 0.279 * cheek, y=0.018)
            self.oval(0.846, 0.034, 0.067, 0.012, "detail", x=sign * 0.305 * cheek, y=0.186)
            self.oval(muzzle + 0.019, 0.031, 0.056, 0.012, "detail", x=sign * 0.207 * cheek, y=0.762)
            self.hull(
                [
                    (sign * 0.164 + x, y, z)
                    for x in (-0.074, 0.074)
                    for y, z in [(-0.24, 0.887), (0.046, 0.89), (-0.149, 0.97), (-0.252, 1.0)]
                ]
            )
