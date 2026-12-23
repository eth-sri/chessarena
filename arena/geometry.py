"""Build indexed triangles once from the same visible shapes used in the match."""

from functools import lru_cache

import mujoco as mj
import numpy as np


@lru_cache
def box():
    points, normals, faces = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            n = np.eye(3)[axis] * sign
            u = np.eye(3)[(axis + 1) % 3]
            v = np.cross(n, u)
            i = len(points)
            points.extend((n - u - v, n + u - v, n + u + v, n - u + v))
            normals.extend([n] * 4)
            faces.extend(((i, i + 1, i + 2), (i, i + 2, i + 3)))
    return np.array(points), np.array(normals), np.array(faces)


@lru_cache
def lathe(cylinder, sides):
    angle = np.arange(sides) * (2 * np.pi / sides)
    ring = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(sides)))
    z = np.array([0, 0, 1])
    if cylinder:
        vertices = np.vstack((ring - z, ring + z, ring - z, ring + z))
        normals = np.vstack((ring, ring, np.tile(-z, (sides, 1)), np.tile(z, (sides, 1))))
        bands = 1
    else:
        bands = sides // 2
        vertices = np.vstack(
            [ring * np.cos(t) + z * np.sin(t) for t in np.linspace(-np.pi / 2, np.pi / 2, bands + 1)]
        )
        normals = vertices
    faces = []
    for i in range(sides):
        for row in range(bands):
            a, b = row * sides + i, row * sides + (i + 1) % sides
            faces.extend(((a, b, a + sides), (b, b + sides, a + sides)))
        if cylinder and 0 < i < sides - 1:
            a, b = sides * 2, sides * 3
            faces.extend(((a, a + i + 1, a + i), (b, b + i, b + i + 1)))
    return vertices, normals, np.array(faces)


def triangles(m, j):
    kind, size = mj.mjtGeom(m.geom_type[j]), m.geom_size[j]
    if kind == mj.mjtGeom.mjGEOM_MESH:
        mesh = m.geom_dataid[j]
        first, count = m.mesh_faceadr[mesh], m.mesh_facenum[mesh]
        span = slice(first, first + count)
        vi, ni = m.mesh_face[span], m.mesh_facenormal[span]
        # Separate normal and UV indices can split a vertex at mesh seams.
        textured = m.mesh_texcoordadr[mesh] >= 0
        uv = m.mesh_facetexcoord[span] if textured else vi
        if np.array_equal(vi, ni) and np.array_equal(vi, uv):
            v = n = t = np.arange(m.mesh_vertnum[mesh])
            faces = vi
        else:
            keys, indices = np.unique(
                np.stack((vi, ni, uv), axis=-1).reshape(-1, 3), axis=0, return_inverse=True
            )
            v, n, t = keys.T
            faces = indices.reshape(-1, 3)
        points = m.mesh_vert[m.mesh_vertadr[mesh] + v]
        normals = m.mesh_normal[m.mesh_normaladr[mesh] + n]
        coords = m.mesh_texcoord[m.mesh_texcoordadr[mesh] + t] if textured else None
        return points, normals, coords, faces
    if kind in (mj.mjtGeom.mjGEOM_PLANE, mj.mjtGeom.mjGEOM_BOX):
        p, n, f = box()
        if kind == mj.mjtGeom.mjGEOM_PLANE:
            return p[-4:] * [size[0], size[1], 0], n[-4:], None, f[-2:] - 20
    elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
        p, n, f = lathe(True, 48 if size[0] > 0.025 else 20)
        size = size[[0, 0, 1]]
    elif kind in (mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_ELLIPSOID):
        p, n, f = lathe(False, 12 if size.max() < 0.003 else 22)
        if kind == mj.mjtGeom.mjGEOM_SPHERE:
            size = np.repeat(size[0], 3)
        n = n / size
        n /= np.linalg.norm(n, axis=1, keepdims=True)
    else:
        raise ValueError(f"Unsupported visible shape {mj.mjtGeom(kind)}")
    return p * size, n, None, f


def scene_buffers(m):
    """Pack one draw for moving geometry, followed by the stationary set and room."""
    vertices, faces, offset = [], [], 0
    moving = static = 0
    order = []
    for j in range(m.ngeom):
        if m.geom_rgba[j, 3]:
            order.append(j)
    # Only moving shapes cast onto the table. Keep the baked interior out of this pass.
    order.sort(key=lambda j: (m.geom_bodyid[j] == 0, m.geom(j).name == "lounge"))
    for j in order:
        p, n, uv, f = triangles(m, j)
        data = np.zeros((len(p), 9), np.float32)
        data[:, :3], data[:, 3:6], data[:, 8] = p, n, j
        if uv is not None:
            data[:, 6:8] = uv
        vertices.append(data)
        faces.append(f.astype(np.uint32) + offset)
        offset += len(p)
        if m.geom_bodyid[j]:
            moving += f.size
        else:
            static += f.size
    return np.vstack(vertices), np.vstack(faces), moving, moving + static
