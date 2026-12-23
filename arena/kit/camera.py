"""One synchronous RTX render product for all player camera observations."""

import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Sdf, Usd
from pxr import UsdGeom as G
from pxr import UsdLux as L

from .readback import capture_rgb, wait_for_rtx
from .rtx import configure, visuals
from .usd_stage import author, matrix, vec


class Camera:
    def __init__(self, root, desc, app):
        self.app = app
        self.context = omni.usd.get_context()
        wait_for_rtx(app, self.context)
        self.settings = configure()
        self.settings.set_int("/rtx/post/dlss/execMode", 2)  # Quality at player resolution
        # A visual-only stage. Updating the RTX timeline cannot run a physics tick.
        self.stage = stage = self.context.get_stage()
        # Author off the live stage to avoid a Hydra rebuild for every mesh
        # and material property. Publish the complete scene in one update.
        scene = Usd.Stage.CreateInMemory()
        with author(scene, desc, root, physics=False) as geo:
            ops = visuals(scene, desc, geo, root)
        self.scene = scene
        stage.GetRootLayer().subLayerPaths.append(scene.GetRootLayer().identifier)
        G.SetStageUpAxis(stage, G.Tokens.z)
        G.SetStageMetersPerUnit(stage, 1.0)
        self.ops = {
            i: G.Xformable(stage.GetPrimAtPath(op.GetAttr().GetPrim().GetPath())).GetOrderedXformOps()[
                0
            ]
            for i, op in ops.items()
        }
        self.camera = G.Camera.Define(stage, "/World/Cameras/player")
        self.pose = self.camera.AddTransformOp()
        self.camera.CreateHorizontalApertureAttr(24.0)
        self.camera.CreateClippingRangeAttr((0.0033, 19.8))
        self.camera.CreateFStopAttr(0.0)
        self.sun = L.RectLight.Get(stage, "/World/Softbox1")
        self.sun_pose = self.sun.GetOrderedXformOps()
        self.scale = 0.59 if desc["setup"]["white"] == "so101" else 1.0
        self.reference = max(desc["lights"][1][1])
        self.initial = self.sun.GetIntensityAttr().Get()
        self.renderer = None
        self.size = None
        rep.orchestrator.set_capture_on_play(False)

    def setup(self, width, height):
        self.close()
        self.size = (width, height)
        self.product = rep.create.render_product(str(self.camera.GetPath()), self.size)
        self.renderer = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.renderer.attach([self.product])
        for _ in range(12):
            self.app.update()

    def frame(self, width, height, focal, camera, poses, light):
        direction, rgb = light
        normal = Gf.Vec3d(*map(float, direction))
        with Sdf.ChangeBlock():
            for i, op in self.ops.items():
                if i:
                    op.Set(matrix(poses[i, :3], poses[i, 3:]))
            self.pose.Set(matrix(camera[:3], camera[3:]))
            self.camera.GetVerticalApertureAttr().Set(24 * height / width)
            self.camera.GetFocalLengthAttr().Set(24 * focal / width)
            self.sun_pose[0].Set((-normal * 1.38 + Gf.Vec3d(0, 0, 0.12)) * self.scale)
            self.sun_pose[1].Set(Gf.Rotation(Gf.Vec3d(0, 0, -1), normal).GetQuat())
            self.sun.GetColorAttr().Set(vec(rgb / max(rgb)))
            self.sun.GetIntensityAttr().Set(float(self.initial * max(rgb) / self.reference))
        if self.size != (width, height):
            self.setup(width, height)
        return capture_rgb(self.context, rep.orchestrator, self.renderer, width, height)

    def close(self):
        if self.renderer is not None:
            self.renderer.detach([self.product])
            self.product.destroy()
            self.renderer = None
            self.app.update()
