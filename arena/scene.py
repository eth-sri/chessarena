"""Build one MJCF world. All chessmen are independent free bodies."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import cameras
from .arms import build_arm
from .decor import furnish
from .lighting import relight
from .mjcf import add, view, visual
from .motors import configure_arm
from .pieces import add_pieces
from .rules import SIDES

# Sliding coefficient and torsional/rolling lengths (m). These are arena
# assumptions shared by the standard sets, not measured material constants.
SCENE_FRICTION = (0.71, 0.001, 0.0001)

SQUARES = {
    "garnet": ((0.9, 0.76, 0.57), (0.45, 0.115, 0.10)),
    "titanium": ((0.80, 0.84, 0.855), (0.275, 0.32, 0.37)),
    "walnut": ((0.85, 0.674, 0.46), (0.377, 0.212, 0.132)),
    "jade": ((0.81, 0.786, 0.615), (0.13, 0.367, 0.31)),
    "cobalt": ((0.69, 0.802, 0.871), (0.213, 0.307, 0.464)),
}


def solver_options(root, setup):
    return add(
        root,
        "option",
        timestep=setup.timestep,
        integrator="implicitfast",
        cone="elliptic",
        iterations=45,
        # Elliptic cones and this ratio limit slow slip in a stationary grasp.
        impratio=10,
        gravity=[0, 0, -9.81],
    )


def configure_slides(model):
    """Resolve jaw stops and coupled slides within two native integration steps."""
    slides = model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE
    if slides.any():
        couplings = np.flatnonzero(model.eq_type == mujoco.mjtEq.mjEQ_JOINT)
        couplings = couplings[slides[model.eq_obj1id[couplings]]]
        stop = [2 * model.opt.timestep, 1]
        impedance = [0.99, 0.9999, 0.00025]
        model.jnt_solref[slides] = stop
        model.jnt_solimp[slides, :3] = impedance
        model.eq_solref[couplings] = stop
        model.eq_solimp[couplings, :3] = impedance


def build(setup, *, practice=False, promotions=None):
    root = ET.Element("mujoco", model="Two seats")
    add(root, "compiler", angle="radian", autolimits="true", inertiafromgeom="false", usethread="true")
    solver_options(root, setup)
    add(root, "statistic", extent=1.65, center=[0, 0, 0.15])
    render = add(root, "visual")
    add(render, "global", offwidth=1440, offheight=960)
    add(render, "quality", shadowsize=4096, offsamples=2, numslices=22, numstacks=14)
    add(render, "map", znear=0.002, zfar=12, shadowscale=0.88)
    add(
        render,
        "headlight",
        ambient=[0.38, 0.38, 0.39],
        diffuse=[0.27, 0.27, 0.27],
        specular=[0.17, 0.17, 0.17],
    )
    defaults = add(root, "default")
    add(
        defaults,
        "geom",
        friction=SCENE_FRICTION,
        solref=[0.006, 1],
        solimp=[0.96, 0.995, 0.0006],
        condim=4,
    )
    add(root, "asset")
    w = add(root, "worldbody")
    add(root, "contact")
    add(root, "actuator")
    p = setup.pitch
    edge = 4 * p
    add(
        w,
        "geom",
        name="table",
        type="box",
        pos=[0, 0, -0.037],
        size=[0.535, setup.table_half_length, 0.028],
        rgba=[0, 0, 0, 0],
    )
    add(
        w,
        "geom",
        name="board",
        type="box",
        pos=[0, 0, -0.0045],
        size=[edge + p * 0.32, edge + p * 0.32, 0.0045],
        rgba=[0.18, 0.113, 0.08, 1],
    )
    add(
        w,
        "geom",
        name="floor",
        type="plane",
        size=[4, 4, 0.01],
        pos=[0, 0, -0.765],
        rgba=[0.175, 0.166, 0.153, 1],
    )
    # A single physical slab avoids seams. Inlays are visual only.
    for f in range(8):
        for r in range(8):
            visual(
                w,
                "box",
                [(f - 3.5) * p, (r - 3.5) * p, -0.00045],
                [p / 2, p / 2, 0.0005],
                SQUARES[setup.pieces][(f + r + 1) % 2],
            )
    cameras.fixed(w, setup)
    if setup.white == setup.black == "so101":
        view(w, "overview", [0.765, -0.17, 0.421], [0, 0, 0.14], 39)
    elif setup.white == "iiwa":
        view(w, "overview", [1.65, -0.21, 0.87], [0, 0, 0.39], 42)
    elif setup.white in ("aloha", "piper"):
        view(w, "overview", [1.24, -0.186, 0.666], [0, 0, 0.222], 40)
    else:
        view(w, "overview", [1.49, -0.214, 0.747], [0, 0, 0.288], 41)
    chains = {side: build_arm(root, side, setup) for side in SIDES}
    if setup.simulator == "mujoco" and setup.white == "franka":
        # The standalone hand leaves the pad material unspecified. Mixing
        # MuJoCo's soft, 5 mm torsional-friction default with the small rigid
        # pieces can hold a collar against an opening finger. Use the scene's
        # contact scale for the CAD pad sections on both hands.
        surface = defaults.find("geom")
        for geom in w.iter("geom"):
            if geom.get("mesh", "").startswith("jaw/finger_1_section"):
                geom.attrib.update(surface.attrib)
    for side in SIDES:
        cameras.wrist(w, side, setup.white)
    for side, arm in chains.items():
        configure_arm(root, side, arm)
    radii = add_pieces(root, setup, practice=practice, promotions=promotions)
    files = furnish(root, setup, np.random.default_rng(setup.seed))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)
    if setup.simulator == "mujoco":
        pads = [
            model.site_bodyid[model.site(f"{side}/{tip}").id]
            for side in SIDES
            for tip in ("pad0", "pad1")
        ]
        if setup.white == "ur5e":
            # The high-priority 2F-85 silicone boxes otherwise override the
            # piece's 4D contact with a point contact free to spin. Retain
            # both original sliding coefficients, and use the scene's small
            # torsional length for the finite pad contact patch.
            boxes = np.isin(model.geom_bodyid, pads) & (model.geom_contype != 0)
            model.geom_condim[boxes] = 4
            model.geom_friction[boxes, 1] = SCENE_FRICTION[1]
        # Fingertips, chessmen and board are separate solids. The soft
        # contacts of the imported tools would admit several mm of overlap
        # when a light piece is pinned. Include the piece side too, so
        # the back of a finger and the linkage cannot pass through it.
        bodies = [model.body("piece/" + name).id for name in radii]
        rigid = np.isin(model.geom_bodyid, bodies + pads) & (model.geom_contype != 0)
        rigid[model.geom("board").id] = True
        # At least two steps per reference time constant. Keep the authored
        # contact dimension, priorities, friction coefficients and geometry.
        # A PiPER slide can cross an entire collar during a pinched
        # descent. Resolve the normal response in two of its 0.5 ms steps.
        model.geom_solref[rigid] = [0.001 if setup.white == "piper" else 0.002, 1]
        if setup.white == "franka":
            # Resolve the narrow finger sections in two native steps. Keep
            # the board and chessmen unchanged, including their free contacts.
            model.geom_solref[rigid & np.isin(model.geom_bodyid, pads), 0] = 2 * model.opt.timestep
        model.geom_solimp[rigid, :3] = [0.98, 0.999, 0.0005]
        model.geom_solmix[rigid] = 9
        configure_slides(model)
    relight(model, setup)
    return model, chains, radii
