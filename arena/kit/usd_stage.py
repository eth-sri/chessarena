"""Translate an exported arena scene into USD primitives and native PhysX drives."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Vt
from pxr import PhysxSchema as PX
from pxr import UsdGeom as G
from pxr import UsdPhysics as P
from pxr import UsdShade as S
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

# Kit 6.2 accepts the CPU limit but can still simplify hulls to 64 vertices
# or fewer. arena.piece_contacts partitions the chess meshes before export.
HULL_VERTEX_LIMIT = 255


def rot(q):
    return Rotation.from_quat(q, scalar_first=True)


def quat(q):
    return Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:])))


def vec(p):
    return Gf.Vec3f(*map(float, p))


def pose(x, p, q):
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
    x.AddOrientOp().Set(quat(q))


def matrix(p, q):
    out = Gf.Matrix4d(1.0)
    out.SetRotate(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))
    return out.SetTranslateOnly(Gf.Vec3d(*map(float, p)))


def mesh(stage, path, v, f, n=None, uv=None):
    node = G.Mesh.Define(stage, path)
    node.CreateSubdivisionSchemeAttr("none")
    node.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, np.float32)))
    node.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, dtype=np.int32)))
    node.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(), np.int32)))
    node.CreateExtentAttr([vec(v.min(0)), vec(v.max(0))])
    if n is not None:
        node.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(n, np.float32)))
        node.SetNormalsInterpolation("vertex")
    if uv is not None:
        st = G.PrimvarsAPI(node).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
    return node


def body_path(b):
    return "/World/" + b["name"].replace("piece/", "pieces/p")


def author(stage, desc, root, physics=True):
    G.SetStageUpAxis(stage, G.Tokens.z)
    G.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(G.Xform.Define(stage, "/World").GetPrim())
    geo = np.load(Path(root) / "geometry.npz")
    if physics:
        dynamics(stage, desc, geo)
    return geo


def dynamics(stage, desc, geo):
    P.SetStageKilogramsPerUnit(stage, 1.0)
    scene = P.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr((0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    api = PX.PhysxSceneAPI.Apply(scene.GetPrim())
    api.CreateTimeStepsPerSecondAttr(round(1 / desc["dt"]))
    api.CreateEnableGPUDynamicsAttr(False)
    api.CreateBroadphaseTypeAttr("MBP")
    api.CreateSolverTypeAttr("TGS")
    iterations = 64
    # Keep persistent manifolds on the small jaw and piece sections.
    api.CreateCollisionSystemAttr("PCM")
    if api.GetCollisionSystemAttr().Get() != "PCM":
        raise RuntimeError("Isaac Sim did not select PCM contacts")
    bs = desc["bodies"]
    # Only the physical links become actors. The mount, visual frames and TCP have no inertia.
    for side in ("white", "black"):
        G.Xform.Define(stage, "/World/" + side)
    for b in bs:
        if not b["mass"]:
            continue
        x = G.Xform.Define(stage, body_path(b))
        pose(x, b["start"], b["rotation"])
        prim = x.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        PX.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        r = PX.PhysxRigidBodyAPI.Apply(prim)
        r.CreateDisableGravityAttr(False)
        r.CreateLinearDampingAttr(0.0)
        r.CreateAngularDampingAttr(0.0)
        r.CreateSleepThresholdAttr(1e-6 if b["name"].startswith("piece/") else 0.0)
        r.CreateSolverPositionIterationCountAttr(iterations)
        r.CreateSolverVelocityIterationCountAttr(4)
        m = P.MassAPI.Apply(prim)
        m.CreateMassAttr(b["mass"])
        m.CreateDiagonalInertiaAttr(vec(b["inertia"]))
        m.CreatePrincipalAxesAttr(quat(b["principal"]))
        m.CreateCenterOfMassAttr(vec(b["com"]))
        if not b["name"].startswith("piece/"):
            joint(stage, b, bs, iterations)
    for ia, ib in desc["exclusions"]:
        if bs[ia]["mass"] and bs[ib]["mass"]:
            api = P.FilteredPairsAPI.Apply(stage.GetPrimAtPath(body_path(bs[ia])))
            api.CreateFilteredPairsRel().AddTarget(body_path(bs[ib]))
    # The Robotiq four-bar has two closed loops on each arm. Close them with
    # regular ball joints outside the reduced-coordinate articulation tree.
    for i, (a, b, _, anchors) in enumerate(desc["constraints"]):
        if anchors is None:
            continue
        for side in ("white", "black"):
            link = P.SphericalJoint.Define(stage, f"/World/{side}/joints/closure{i}")
            link.CreateExcludeFromArticulationAttr(True)
            link.CreateBody0Rel().SetTargets([body_path(bs[a]).replace("/white/", f"/{side}/")])
            link.CreateBody1Rel().SetTargets([body_path(bs[b]).replace("/white/", f"/{side}/")])
            link.CreateLocalPos0Attr(vec(anchors[0]))
            link.CreateLocalPos1Attr(vec(anchors[1]))
    materials = {}
    for s in desc["shapes"]:
        if not s["collision"]:
            continue
        b = bs[s["body"]]
        assert b["id"] == 0 or b["mass"]
        path = (body_path(b) if b["id"] else "/World/table") + "/C" + str(s["id"])
        size = s["size"]
        kind = s["kind"]
        if kind == "box":
            c = G.Cube.Define(stage, path)
            c.CreateSizeAttr(2.0)
            c.AddScaleOp().Set(vec(size))
        elif kind == "sphere":
            c = G.Sphere.Define(stage, path)
            c.CreateRadiusAttr(size[0])
        elif kind in ("capsule", "cylinder"):
            cls = G.Capsule if kind == "capsule" else G.Cylinder
            c = cls.Define(stage, path)
            c.CreateAxisAttr("Z")
            c.CreateRadiusAttr(size[0])
            c.CreateHeightAttr(2 * size[1])
        elif kind == "plane":
            c = G.Plane.Define(stage, path)
            c.CreateAxisAttr("Z")
        else:
            if kind == "ellipsoid":
                t, p = np.mgrid[0 : np.pi : 11j, 0 : 2 * np.pi : 21j]
                points = (
                    np.stack(
                        [np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1
                    ).reshape(-1, 3)
                    * size
                )
            else:
                assert kind == "mesh"
                points = geo[f"c{s['id']}"]
            # Match the normalized convex cooking used by arena.physx.
            scale = float(np.ptp(points, axis=0).max())
            points = points / scale
            hull = ConvexHull(points)
            faces = hull.simplices.copy()
            a, d, e = points[faces].transpose(1, 0, 2)
            flip = (np.cross(d - a, e - a) * hull.equations[:, :3]).sum(1) < 0
            faces[flip] = faces[flip, ::-1]
            c = mesh(stage, path, points, faces)
            c.AddScaleOp().Set(vec([scale] * 3))
            P.MeshCollisionAPI.Apply(c.GetPrim()).CreateApproximationAttr("convexHull")
            # Request the limit explicitly rather than inherit the schema default of 64.
            hull_api = PX.PhysxConvexHullCollisionAPI.Apply(c.GetPrim())
            hull_api.CreateHullVertexLimitAttr(HULL_VERTEX_LIMIT)
        scales = c.GetOrderedXformOps()
        pose(c, s["pos"], s["quat"])
        if scales:
            c.SetXformOpOrder(c.GetOrderedXformOps()[1:] + scales)
        prim = c.GetPrim()
        c.CreateVisibilityAttr("invisible")
        P.CollisionAPI.Apply(prim)
        p = PX.PhysxCollisionAPI.Apply(prim)
        p.CreateContactOffsetAttr(0.00025)
        p.CreateRestOffsetAttr(0.0)
        mu = s["mu"]
        if mu not in materials:
            mat = S.Material.Define(stage, "/World/Materials/physics" + str(len(materials)))
            matapi = P.MaterialAPI.Apply(mat.GetPrim())
            matapi.CreateStaticFrictionAttr(mu)
            matapi.CreateDynamicFrictionAttr(mu)
            matapi.CreateRestitutionAttr(0.0)
            materials[mu] = mat
        S.MaterialBindingAPI.Apply(prim).Bind(materials[mu], materialPurpose="physics")


def joint(stage, b, bs, iterations):
    parent = bs[b["parent"]]
    axis = b.get("joint")
    name = axis["name"] if axis else "fix_" + b["name"].split("/")[-1]
    path = "/World/" + b["name"].split("/")[0] + "/joints/" + name
    joint_type = P.FixedJoint if not axis else P.PrismaticJoint if axis["slide"] else P.RevoluteJoint
    j = joint_type.Define(stage, path)
    prim = j.GetPrim()
    j.CreateBody1Rel().SetTargets([body_path(b)])
    if b["fixed_root"]:
        j.CreateLocalPos0Attr(vec(b["start"]))
        j.CreateLocalRot0Attr(quat(b["rotation"]))
        P.ArticulationRootAPI.Apply(prim)
        a = PX.PhysxArticulationAPI.Apply(prim)
        a.CreateEnabledSelfCollisionsAttr(True)
        a.CreateSolverPositionIterationCountAttr(iterations)
        a.CreateSolverVelocityIterationCountAttr(4)
        a.CreateSleepThresholdAttr(0.0)
        return
    p, q = b["pos"], rot(b["quat"])
    while not parent["mass"]:
        assert parent["id"]
        r = rot(parent["quat"])
        p, q = r.apply(p) + parent["pos"], r * q
        parent = bs[parent["parent"]]
    j.CreateBody0Rel().SetTargets([body_path(parent)])
    j.CreateLocalPos0Attr(vec(p))
    if not axis:
        j.CreateLocalRot0Attr(quat(q.as_quat(scalar_first=True)))
        return
    # Keep cardinal axes exact. Align both joint frames for signed or
    # oblique axes such as the Shadow thumb.
    v = axis["axis"]
    if max(v) == 1:
        j.CreateAxisAttr("XYZ"[np.argmax(v)])
    else:
        align, _ = Rotation.align_vectors(v, [1.0, 0.0, 0.0])
        j.CreateAxisAttr("X")
        q = q * align
        j.CreateLocalRot1Attr(quat(align.as_quat(scalar_first=True)))
    j.CreateLocalRot0Attr(quat(q.as_quat(scalar_first=True)))
    factor = 1 if axis["slide"] else 180 / np.pi
    j.CreateLowerLimitAttr(axis["limits"][0] * factor)
    j.CreateUpperLimitAttr(axis["limits"][1] * factor)
    PX.PhysxJointAPI.Apply(prim).CreateArmatureAttr(axis["armature"])
    type_ = "linear" if axis["slide"] else "angular"
    d = P.DriveAPI.Apply(prim, type_)
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(axis["stiffness"] / factor)
    d.CreateDampingAttr(axis["damping"] / factor)
    d.CreateTargetPositionAttr(axis["initial"] * factor)
    if axis["limit"]:
        d.CreateMaxForceAttr(axis["limit"])
    if hasattr(PX, "JointStateAPI"):
        PX.JointStateAPI.Apply(prim, type_).CreatePositionAttr(axis["initial"] * factor)
