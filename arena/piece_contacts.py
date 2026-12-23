"""Convex piece sections for native PhysX cooking, in the sculptor's local coordinates."""

import numpy as np
from scipy.spatial import ConvexHull

# SAPIEN can report opposing contacts on the coincident caps of two hulls.
# Put the caps inside the adjoining solid, short of its next ring.
CAP_DEPTH = 0.0005
EDGE_INSET = 0.000015
# Kit 6.2 can simplify a larger convex mesh even with a 255-vertex USD limit.
ISAAC_HULL_LIMIT = 64


def _loft_cap(band, end, neighbor, scale):
    """A knight's cross sections can change centre, shape and axial direction."""
    axis = np.ptp(end, axis=0).argmin()
    delta = neighbor - end
    distance = abs(delta[0, axis]) * scale[axis]
    cross = end + min(0.92, CAP_DEPTH / distance) * delta
    # Interpolation puts each point inside the neighbour. Shrink towards
    # the centre until it also stays behind every side plane of this band.
    planes = ConvexHull(band).equations
    planes = planes[abs(planes[:, axis]) < 0.999999]
    center = cross.mean(axis=0)
    clearance = -(planes[:, :3] @ center + planes[:, 3])
    if clearance.min() <= 0:
        return None
    extent = (cross - center) @ planes[:, :3].T
    fraction = np.minimum(1, (clearance / np.maximum(extent, 1e-12)).min(axis=1))
    return center + (cross - center) * fraction[:, None] * 0.995


def _turned_cap(rings, j, direction, scale):
    radius, _, height = scale
    profile = rings[j - 1 : j + 2, 0]
    slopes = np.diff(profile[:, 0]) * radius / (np.diff(profile[:, 2]) * height)
    if np.max(abs(slopes)) > 1:
        return None  # Preserve shelves, only taper joins within 45 degrees of vertical.
    r, _, z = rings[j, 0]
    outer_r, _, outer_z = rings[j + direction, 0]
    inner_r, _, inner_z = rings[j - direction, 0]
    dz = outer_z - z
    fraction = min(0.92, CAP_DEPTH / (height * abs(dz)))
    neighbor = r + fraction * (outer_r - r)
    tangent = r + fraction * dz * (r - inner_r) / (z - inner_z)
    new_r = min(neighbor, tangent) - EDGE_INSET / radius
    if new_r <= 0:
        return None
    cap = rings[j].copy()
    cap[:, :2] *= new_r / r
    cap[:, 2] = z + fraction * dz
    return cap


def sapien_band(rings, start, stop, scale, faceted):
    """Retain the original surface vertices and bury only the internal caps."""
    band = rings[start : stop + 1].reshape(-1, 3)
    parts = [band]
    for j, direction in ((start, -1), (stop, 1)):
        if not 0 <= j + direction < len(rings):
            continue
        if faceted:
            cap = _loft_cap(band, rings[j], rings[j + direction], scale)
        else:
            cap = _turned_cap(rings, j, direction, scale)
        if cap is not None:
            parts.append(cap)
    return np.concatenate(parts)


def isaac_sectors(rings):
    """Partition one convex turned section without changing its outer profile."""
    sides = rings.shape[1]
    if 2 * sides > ISAAC_HULL_LIMIT:
        raise ValueError("Piece ring exceeds Isaac convex section limits")
    if rings[0, 0, 2] == 0:
        # Keep a single board contact face and avoid a fan of radial seams
        # at the foot. If two half turns won't fit, use horizontal bands.
        if (sides // 2 + 1) * len(rings) > ISAAC_HULL_LIMIT:
            for a, b in zip(rings, rings[1:]):
                yield np.vstack((a, b))
            return
        # Keep the join on the straight wall below the first change of slope.
        mid = rings[:2].mean(axis=0)
        yield np.vstack((rings[0], mid))
        rings = np.concatenate((mid[None], rings[1:]))

    # Use whole radial edges. Sectors narrower than a half turn need two
    # points on the axis to close the interior at the top and bottom.
    span = min(sides // 2, (ISAAC_HULL_LIMIT - 2) // len(rings) - 1)
    if span < 1:
        raise ValueError("Piece profile exceeds Isaac convex section limits")
    count = (sides + span - 1) // span
    bounds = np.rint(np.linspace(0, sides, count + 1)).astype(int)
    for start, stop in zip(bounds, bounds[1:]):
        part = rings[:, np.arange(start, stop + 1) % sides].reshape(-1, 3)
        if 2 * (stop - start) < sides:
            part = np.vstack((part, rings[[0, -1]].mean(axis=1)))
        yield part


def isaac_mitre(points):
    """Bisect one convex lobe of a bishop along its plane of symmetry."""
    # By symmetry the YZ silhouette is the full section at x=0. Include
    # the intersections of edges crossing that plane, even inside the slot.
    outline = points[ConvexHull(points[:, 1:]).vertices]
    missing = outline[abs(outline[:, 0]) > 1e-10]
    missing[:, 0] = 0
    for side in (-1, 1):
        yield np.vstack((points[side * points[:, 0] >= -1e-10], missing))
