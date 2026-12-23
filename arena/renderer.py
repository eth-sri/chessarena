"""Headless OpenGL rasterizer for the Studio and Ink renderers.

The simulation supplies geometry and poses. This module owns a separate GL
context and never calls the simulator's rendering or stepping functions.
"""

import ctypes
from pathlib import Path

import mujoco as mj
import numpy as np
from OpenGL import GL as gl
from OpenGL.GL.shaders import compileProgram, compileShader
from PIL import Image

from .geometry import scene_buffers

SHADERS = Path(__file__).with_name("shaders")
MAP = 3072
T = gl.GL_TEXTURE_2D
F = gl.GL_FRAMEBUFFER


def program(vertex, fragment, ink=False):
    def compile_file(name, stage):
        source = (SHADERS / name).read_text()
        defines = "#define INK\n" if ink else ""
        return compileShader("#version 330 core\n" + defines + source, stage)

    return compileProgram(
        compile_file(vertex, gl.GL_VERTEX_SHADER),
        compile_file(fragment, gl.GL_FRAGMENT_SHADER),
        validate=False,
    )


def texture(width, height, fmt, pixels=None, *, repeat=False):
    tex = gl.glGenTextures(1)
    gl.glBindTexture(T, tex)
    dtype = (
        gl.GL_FLOAT
        if fmt in (gl.GL_RGBA16F, gl.GL_RGBA32F, gl.GL_DEPTH_COMPONENT32F)
        else gl.GL_UNSIGNED_BYTE
    )
    channels = {gl.GL_DEPTH_COMPONENT32F: gl.GL_DEPTH_COMPONENT, gl.GL_RGB8: gl.GL_RGB}.get(
        fmt, gl.GL_RGBA
    )
    gl.glTexImage2D(T, 0, fmt, width, height, 0, channels, dtype, pixels)
    wrap = gl.GL_REPEAT if repeat else gl.GL_CLAMP_TO_EDGE
    gl.glTexParameteri(T, gl.GL_TEXTURE_WRAP_S, wrap)
    gl.glTexParameteri(T, gl.GL_TEXTURE_WRAP_T, wrap)
    gl.glTexParameteri(T, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
    gl.glTexParameteri(T, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
    if pixels is not None:
        gl.glGenerateMipmap(T)
        gl.glTexParameteri(T, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
    return tex


def target(*colors, depth=None):
    frame = gl.glGenFramebuffers(1)
    gl.glBindFramebuffer(F, frame)
    buffers = []
    for i, tex in enumerate(colors):
        attachment = gl.GL_COLOR_ATTACHMENT0 + i
        gl.glFramebufferTexture2D(F, attachment, T, tex, 0)
        buffers.append(attachment)
    if depth is not None:
        gl.glFramebufferTexture2D(F, gl.GL_DEPTH_ATTACHMENT, T, depth, 0)
    if buffers:
        gl.glDrawBuffers(len(buffers), buffers)
    else:
        gl.glDrawBuffer(gl.GL_NONE)
        gl.glReadBuffer(gl.GL_NONE)
    if gl.glCheckFramebufferStatus(F) != gl.GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError("Incomplete camera framebuffer")
    return frame


def view_projection(m, d, camera, aspect):
    """Use the authored perspective camera exactly, including the moving wrist."""
    i = m.camera(camera).id
    near, far = m.stat.extent * m.vis.map.znear, m.stat.extent * m.vis.map.zfar
    focal = 1 / np.tan(np.deg2rad(m.cam_fovy[i]) / 2)
    proj = np.diag([focal / aspect, focal, (near + far) / (near - far), 0.0])
    proj[2, 3] = 2 * near * far / (near - far)
    proj[3, 2] = -1
    view = np.eye(4)
    view[:3, :3] = d.cam_xmat[i].reshape(3, 3).T
    view[:3, 3] = -view[:3, :3] @ d.cam_xpos[i]
    return proj @ view, d.cam_xpos[i]


def light_projection(direction, radius):
    right = np.cross([0, 0, 1], direction)
    right /= np.linalg.norm(right)
    view = np.eye(4)
    view[:3, :3] = [right / radius, np.cross(direction, right) / radius, -direction / (radius * 2.5)]
    return view


def surface_table(m):
    """One row per shape. The last column describes the surface, never a chess ID."""
    # Match the material codes in scene.frag.
    finishes = {"baked": 1, "case": 2, "felt": 3, "tiles": 3, "strip": 4, "chess_trim": 5}
    table = np.zeros((m.ngeom, 5, 4), np.float32)
    table[:, 4, 1] = 0.24
    for i in range(m.nmat):
        finish = finishes.get(m.mat(i).name, 0)
        if m.mat(i).name == "desk":
            finish = 3 if m.texture("floor").id in m.mat_texid[i] else 2
        table[m.geom_matid == i, 4] = [finish, m.mat_specular[i], *m.mat_texrepeat[i]]
    return table


class Rasterizer:
    def __init__(self, model, setup):
        self.context = mj.GLContext(1440, 960)
        self.model = model
        self.sizes = {}
        self.transforms = surface_table(model)
        try:
            self.context.make_current()
            self.prepare(setup)
        except BaseException:
            self.close()
            raise

    def prepare(self, setup):
        m = self.model
        ink = setup.renderer == "ink"
        self.shadow = program("scene.vert", "shadow.frag")
        self.scene = program("scene.vert", "scene.frag", ink)
        self.finish = program("screen.vert", "finish.frag", ink)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)

        # A single indexed mesh and a small texture of local-to-world transforms.
        vertices, indices, self.casters, self.count = scene_buffers(m)
        gl.glBindVertexArray(gl.glGenVertexArrays(1))
        for binding, array in [(gl.GL_ARRAY_BUFFER, vertices), (gl.GL_ELEMENT_ARRAY_BUFFER, indices)]:
            gl.glBindBuffer(binding, gl.glGenBuffers(1))
            gl.glBufferData(binding, array.nbytes, array, gl.GL_STATIC_DRAW)
        for loc, width, offset in [(0, 3, 0), (1, 3, 3), (2, 2, 6), (3, 1, 8)]:
            gl.glEnableVertexAttribArray(loc)
            gl.glVertexAttribPointer(
                loc, width, gl.GL_FLOAT, False, vertices.strides[0], ctypes.c_void_p(offset * 4)
            )
        self.poses = texture(5, m.ngeom, gl.GL_RGBA32F)
        for unit, name in enumerate(("interior", "wood", "floor"), 1):
            i = m.texture(name).id
            w, h, start = int(m.tex_width[i]), int(m.tex_height[i]), int(m.tex_adr[i])
            gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
            texture(w, h, gl.GL_RGB8, m.tex_data[start : start + w * h * 3], repeat=unit != 1)
        gl.glActiveTexture(gl.GL_TEXTURE4)
        self.light_depth = texture(MAP, MAP, gl.GL_DEPTH_COMPONENT32F)
        gl.glTexParameteri(T, gl.GL_TEXTURE_COMPARE_MODE, gl.GL_COMPARE_REF_TO_TEXTURE)
        gl.glTexParameteri(T, gl.GL_TEXTURE_COMPARE_FUNC, gl.GL_LEQUAL)
        self.light_target = target(depth=self.light_depth)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        self.radius = 0.49 if setup.white == "so101" else 0.89
        self.update_lights()
        for unit, name in enumerate(("poses", "interior", "wood", "fabric", "shadows")):
            gl.glUniform1i(gl.glGetUniformLocation(self.scene, name), unit)
        gl.glUniform1i(gl.glGetUniformLocation(self.scene, "sunset"), setup.lighting == "sunset")
        gl.glUseProgram(self.finish)
        gl.glUniform1i(gl.glGetUniformLocation(self.finish, "colour"), 0)
        gl.glUniform1i(gl.glGetUniformLocation(self.finish, "surface"), 5)
        self.cam_location = gl.glGetUniformLocation(self.scene, "camera")
        self.matrix_location = gl.glGetUniformLocation(self.scene, "matrix")

    def update_lights(self):
        """Update both shadow passes as the key moves, reusing the scene and textures."""
        m = self.model
        self.context.make_current()
        direction = -m.light_dir[1]
        radius = self.radius
        shadow_matrix = light_projection(direction, radius)
        for shader in (self.scene, self.shadow):
            gl.glUseProgram(shader)
            name = "matrix" if shader == self.shadow else "lightMatrix"
            gl.glUniformMatrix4fv(gl.glGetUniformLocation(shader, name), 1, True, shadow_matrix)
        gl.glUseProgram(self.scene)
        for name, value in {
            "keyDir": direction,
            "key": m.light_diffuse[1],
            "rimDir": -m.light_dir[0],
            "rim": m.light_diffuse[0],
            "ambient": m.vis.headlight.ambient,
        }.items():
            gl.glUniform3fv(gl.glGetUniformLocation(self.scene, name), 1, value)
        gl.glUniform1f(gl.glGetUniformLocation(self.scene, "radius"), radius)

    def targets(self, w, h):
        if (w, h) not in self.sizes:
            # Resolve four subpixel samples in the final shading pass. Small
            # details such as fingertips and the inlaid trim need the coverage.
            colour = texture(2 * w, 2 * h, gl.GL_RGBA8)
            normal = texture(2 * w, 2 * h, gl.GL_RGBA16F)
            frame = target(colour, normal, depth=texture(2 * w, 2 * h, gl.GL_DEPTH_COMPONENT32F))
            output = target(texture(w, h, gl.GL_RGBA8))
            self.sizes[w, h] = frame, output, colour, normal
        return self.sizes[w, h]

    def image(self, d, camera, width, height):
        m = self.model
        matrix, eye = view_projection(m, d, camera, width / height)
        self.context.make_current()
        frame, output, colour, normal = self.targets(width, height)
        a = self.transforms
        a[:, :3, :3] = d.geom_xmat.reshape(-1, 3, 3)
        a[:, :3, 3] = d.geom_xpos
        a[:, 3] = m.geom_rgba
        mask = m.geom_matid >= 0
        a[mask, 3] = m.mat_rgba[m.geom_matid[mask]]
        gl.glBindTexture(T, self.poses)
        gl.glTexSubImage2D(T, 0, 0, 0, 5, m.ngeom, gl.GL_RGBA, gl.GL_FLOAT, a)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glViewport(0, 0, MAP, MAP)
        gl.glBindFramebuffer(F, self.light_target)
        gl.glUseProgram(self.shadow)
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
        gl.glDrawElements(gl.GL_TRIANGLES, self.casters, gl.GL_UNSIGNED_INT, None)

        gl.glEnable(gl.GL_CULL_FACE)
        gl.glBindFramebuffer(F, frame)
        gl.glUseProgram(self.scene)
        gl.glClearColor(0, 0, 0, 0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glViewport(0, 0, 2 * width, 2 * height)
        gl.glUniformMatrix4fv(self.matrix_location, 1, True, matrix)
        gl.glUniform3fv(self.cam_location, 1, eye)
        gl.glDrawElements(gl.GL_TRIANGLES, self.count, gl.GL_UNSIGNED_INT, None)

        gl.glBindFramebuffer(F, output)
        gl.glViewport(0, 0, width, height)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glUseProgram(self.finish)
        gl.glActiveTexture(gl.GL_TEXTURE5)
        gl.glBindTexture(T, normal)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(T, colour)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
        pixels = gl.glReadPixels(0, 0, width, height, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
        return Image.frombytes("RGB", (width, height), pixels, "raw", "RGB", 0, -1)

    def close(self):
        # No objects are shared with other contexts. Free the entire GL scene together.
        self.context.free()
