"""Materials, meshes and area lights of the arena for the RTX renderer."""

import numpy as np
from pxr import Gf, Sdf
from pxr import UsdGeom as G
from pxr import UsdLux as L
from pxr import UsdShade as S

from .usd_stage import body_path, matrix, mesh, pose, vec


def material(stage, path, s, root):
    mat = S.Material.Define(stage, path)
    sh = S.Shader.Define(stage, path + "/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    typ = Sdf.ValueTypeNames
    tex = s["texture"]
    rgb = np.clip(s["colour"], 0, 1) ** 2.2
    sh.CreateInput("roughness", typ.Float).Set(float(np.clip(0.63 - s["specular"] * 0.60, 0.24, 0.65)))
    col = sh.CreateInput("diffuseColor", typ.Color3f)
    if tex:
        sampler = S.Shader.Define(stage, path + "/Texture")
        sampler.CreateIdAttr("UsdUVTexture")
        sampler.CreateInput("file", typ.Asset).Set(Sdf.AssetPath(str(root / (tex + ".png"))))
        sampler.CreateInput("sourceColorSpace", typ.Token).Set("sRGB")
        for coord in "ST":
            sampler.CreateInput("wrap" + coord, typ.Token).Set(
                "clamp" if tex == "interior" else "repeat"
            )
        reader = S.Shader.Define(stage, path + "/Coords")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", typ.Token).Set("st")
        sampler.CreateInput("st", typ.Float2).ConnectToSource(reader.CreateOutput("result", typ.Float2))
        scale = rgb if tex != "interior" else np.ones(3)
        sampler.CreateInput("scale", typ.Float4).Set(Gf.Vec4f(*map(float, scale), 1.0))
        color = sampler.CreateOutput("rgb", typ.Float3)
        if tex == "interior":
            # The room atlas includes indirect illumination from the venue.
            col.Set((0, 0, 0))
            sh.CreateInput("emissiveColor", typ.Color3f).ConnectToSource(color)
            sh.CreateInput("roughness", typ.Float).Set(1.0)
        else:
            col.ConnectToSource(color)
    else:
        col.Set(vec(rgb))
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", typ.Token))
    return mat


def visuals(stage, desc, geo, root):
    materials = {}
    transforms = {}
    for s in desc["shapes"]:
        if not s["visible"]:
            continue
        i, b = s["id"], s["body"]
        body = desc["bodies"][b]
        path = body_path(body) if b else "/World/Set"
        if b not in transforms:
            x = G.Xform.Define(stage, path)
            op = x.AddTransformOp()
            op.Set(matrix(body["start"], body["rotation"]))
            transforms[b] = op
        obj = mesh(
            stage,
            path + "/Visual" + str(i),
            geo[f"p{i}"],
            geo[f"f{i}"],
            geo[f"n{i}"],
            geo[f"u{i}"] if s["texture"] else None,
        )
        pose(obj, s["pos"], s["quat"])
        key = (*s["colour"], s["specular"], s["texture"])
        if key not in materials:
            materials[key] = material(stage, "/World/Looks/M" + str(len(materials)), s, root)
        S.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(materials[key])
    # Scale the complete rig with the room so lights stay below the ceiling.
    scale = 0.59 if desc["setup"]["white"] == "so101" else 1.0
    for i, (direction, rgb) in enumerate(desc["lights"]):
        emitter = L.RectLight.Define(stage, "/World/Softbox" + str(i))
        normal = Gf.Vec3d(*direction)
        emitter.AddTranslateOp().Set((-normal * 1.38 + Gf.Vec3d(0, 0, 0.12)) * scale)
        emitter.AddOrientOp(G.XformOp.PrecisionDouble).Set(
            Gf.Rotation(Gf.Vec3d(0, 0, -1), normal).GetQuat()
        )
        emitter.CreateWidthAttr((0.86, 0.78, 0.67)[i] * scale)
        emitter.CreateHeightAttr((0.59, 0.65, 0.45)[i] * scale)
        emitter.CreateIntensityAttr((3200.0, 8600.0, 2650.0)[i])
        emitter.CreateColorAttr(vec(np.array(rgb) / max(rgb)))
    # Diffuse light returning from the open side of the room.
    bounce = L.RectLight.Define(stage, "/World/Fill")
    bounce.AddTranslateOp().Set(Gf.Vec3d(1.28, 0.05, 0.71) * scale)
    bounce.AddOrientOp(G.XformOp.PrecisionDouble).Set(
        Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(-1, 0, -0.48)).GetQuat()
    )
    bounce.CreateWidthAttr(1.12 * scale)
    bounce.CreateHeightAttr(0.85 * scale)
    bounce.CreateIntensityAttr(1450.0)
    bounce.CreateColorAttr((0.91, 0.96, 1.0))
    return transforms


def configure():
    import carb

    settings = carb.settings.get_settings()
    settings.set_bool("/app/hydraEngine/waitIdle", True)
    settings.set_int("/app/updateOrder/checkForHydraRenderComplete", 1000)
    settings.set_bool("/app/player/playSimulations", False)
    settings.set_bool("/rtx/post/motionblur/enabled", False)
    settings.set_bool("/app/viewport/grid/enabled", False)
    settings.set_bool("/app/viewport/outline/enabled", False)
    return settings
