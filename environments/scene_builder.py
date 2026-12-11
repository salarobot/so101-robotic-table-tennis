"""Builds the MuJoCo scene (official SO-101 + paddle + table + net + ball) with MjSpec.

The official SO-ARM101 MJCF (assets/robot/so101_new_calib.xml, from TheRobotStudio/SO-ARM100)
is loaded UNMODIFIED; everything else is added programmatically.
"""
import os
import numpy as np
import mujoco
from . import ball_physics as bp
from .lab_scene import add_lab_assets, add_lab

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROBOT_XML = os.path.join(ROOT, "assets", "robot", "so101_new_calib.xml")

PADDLE_RADIUS = 0.075
PADDLE_HALF_THICK = 0.006
PADDLE_OFFSET = 0.012     # metres beyond the gripper tip frame along the pointing direction


def _add_paddle(spec, prefix, paddle_solref):
    """Paddle disc + handle on the gripper body (blade normal = gripper pointing direction)."""
    grip = spec.body(prefix + "gripper")
    site_pos = np.array([-0.0079, -0.000218121, -0.0981274])      # official gripperframe
    paddle = grip.add_geom(name=prefix + "paddle", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                           size=[PADDLE_RADIUS, PADDLE_HALF_THICK, 0],
                           pos=site_pos + np.array([0, 0, -PADDLE_OFFSET]),
                           quat=[0, 1, 0, 0], material="rubber_red", mass=0.02,
                           friction=[0.9, 0.005, 0.0001], condim=3, group=1)
    paddle.solref = list(paddle_solref); paddle.solimp = [0.95, 0.99, 0.001, 0.5, 2]
    paddle.contype = 1; paddle.conaffinity = 1
    grip.add_geom(name=prefix + "paddle_handle", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.008, 0.03, 0],
                  fromto=[*(site_pos + [0, 0, 0.0]), *(site_pos + [0, 0, 0.08])],
                  material="wood_mat", contype=0, conaffinity=0, group=1)


def build_model(robot_x=0.95, robot_y=0.0, timestep=0.001, ball_solref=(0.03, 0.034),
                table_solref=(0.03, 0.034), paddle_solref=(0.03, 0.06), return_spec=False, two_robots=False):
    """Scene with one robot (at +x, facing -x) or, with two_robots=True, a second identical robot at -x facing +x
    (all of its named elements carry the prefix 'b_': b_shoulder_pan, b_paddle, ...)."""
    spec = mujoco.MjSpec.from_file(ROBOT_XML)
    spec.option.timestep = timestep
    spec.option.gravity = [0, 0, -bp.GRAVITY]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # --- robot(s): stand on the table ends, facing the net ---------------------------
    base = spec.body("base")
    base.pos = [robot_x, robot_y, bp.TABLE_TOP]
    base.quat = [0, 0, 0, 1]                      # 180 deg about z
    if two_robots:
        frame = spec.worldbody.add_frame(pos=[-robot_x, -robot_y, bp.TABLE_TOP])      # identity rotation: faces +x
        spec.attach(mujoco.MjSpec.from_file(ROBOT_XML), prefix="b_", frame=frame)
    # arm links are non-colliding (the paddles are the only robot parts that touch ball/table)
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            g.contype = 0; g.conaffinity = 0

    # paddles are added after the lab materials exist (below)
    w = spec.worldbody
    G = mujoco.mjtGeom
    vis = dict(contype=0, conaffinity=0)              # purely visual geoms: no physics effect
    add_lab_assets(spec)
    add_lab(spec)
    _add_paddle(spec, "", paddle_solref)
    if two_robots:
        _add_paddle(spec, "b_", paddle_solref)
    # --- table ---------------------------------------------------------------------
    tb = w.add_body(name="table", pos=[0, 0, bp.TABLE_TOP - bp.TABLE_THICK / 2])
    t = tb.add_geom(name="table_top", type=G.mjGEOM_BOX,
                    size=[bp.TABLE_LEN / 2, bp.TABLE_WID / 2, bp.TABLE_THICK / 2],
                    material="table_mat", friction=[0.35, 0.005, 0.0001], contype=1, conaffinity=1)
    t.solref = list(table_solref); t.solimp = [0.95, 0.99, 0.001, 0.5, 2]
    zl = bp.TABLE_THICK / 2 + 0.0007                  # court markings just above the surface
    L2, W2 = bp.TABLE_LEN / 2, bp.TABLE_WID / 2
    for nm, pos, size in (("line_end_a", [L2 - 0.01, 0, zl], [0.01, W2, 0.0004]), ("line_end_b", [-L2 + 0.01, 0, zl], [0.01, W2, 0.0004]),
                          ("line_side_a", [0, W2 - 0.01, zl], [L2, 0.01, 0.0004]), ("line_side_b", [0, -W2 + 0.01, zl], [L2, 0.01, 0.0004]),
                          ("line_center", [0, 0, zl], [L2, 0.0015, 0.0004])):
        tb.add_geom(name=nm, type=G.mjGEOM_BOX, pos=pos, size=size, rgba=[1, 1, 1, 1], **vis)
    tb.add_geom(name="apron", type=G.mjGEOM_BOX, pos=[0, 0, -0.05], size=[L2 - 0.12, W2 - 0.08, 0.04], rgba=[0.05, 0.12, 0.3, 1], **vis)
    leg_h = (bp.TABLE_TOP - bp.TABLE_THICK) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            tb.add_geom(type=G.mjGEOM_BOX, size=[0.035, 0.035, leg_h],
                        pos=[sx * (L2 - 0.2), sy * (W2 - 0.1), -bp.TABLE_THICK / 2 - leg_h],
                        material="metal_mat", **vis)
            tb.add_geom(type=G.mjGEOM_BOX, size=[0.06, 0.06, 0.008],
                        pos=[sx * (L2 - 0.2), sy * (W2 - 0.1), -bp.TABLE_TOP + bp.TABLE_THICK / 2 + 0.008],
                        rgba=[0.1, 0.1, 0.1, 1], **vis)
    # --- net with posts and tape ---------------------------------------------------
    net = w.add_body(name="net", pos=[0, 0, bp.TABLE_TOP + bp.NET_HEIGHT / 2])
    n = net.add_geom(name="net_geom", type=G.mjGEOM_BOX, size=[0.002, bp.NET_HALF_WID, bp.NET_HEIGHT / 2],
                     material="net_mat", friction=[0.8, 0.005, 0.0001], contype=1, conaffinity=1)
    n.solref = [0.004, 0.5]            # soft, strongly damped: net absorbs the ball
    net.add_geom(name="net_tape", type=G.mjGEOM_BOX, pos=[0, 0, bp.NET_HEIGHT / 2 - 0.006],
                 size=[0.003, bp.NET_HALF_WID, 0.006], rgba=[1, 1, 1, 1], **vis)
    for sy in (-1, 1):
        net.add_geom(type=G.mjGEOM_CYLINDER, pos=[0, sy * (bp.NET_HALF_WID + 0.006), 0.0],
                     size=[0.008, bp.NET_HEIGHT / 2 + 0.01, 0], rgba=[0.12, 0.12, 0.12, 1], **vis)
        net.add_geom(type=G.mjGEOM_BOX, pos=[0, sy * (bp.NET_HALF_WID + 0.03), -bp.NET_HEIGHT / 2 + 0.01],
                     size=[0.02, 0.03, 0.01], rgba=[0.12, 0.12, 0.12, 1], **vis)
    # --- robot clamp (visual) --------------------------------------------------------
    for i, sx in enumerate((1, -1) if two_robots else (1,)):
        w.add_geom(name="robot_clamp" if i == 0 else "robot_clamp_b", type=G.mjGEOM_BOX,
                   pos=[sx * robot_x, sx * robot_y, bp.TABLE_TOP + 0.004],
                   size=[0.07, 0.06, 0.004], rgba=[0.15, 0.15, 0.17, 1], **vis)
    # --- ball ------------------------------------------------------------------------
    ball = w.add_body(name="ball", pos=[-0.9, 0, bp.TABLE_TOP + 0.3])
    ball.add_freejoint(name="ball_free")
    b = ball.add_geom(name="ball_geom", type=G.mjGEOM_SPHERE, size=[bp.BALL_RADIUS, 0, 0],
                      mass=bp.BALL_MASS, material="ball_mat", friction=[0.35, 0.005, 0.0001],
                      condim=3, contype=1, conaffinity=1)
    b.solref = list(ball_solref); b.solimp = [0.95, 0.99, 0.001, 0.5, 2]
    # visual-only spin markers (zero density: ball mass/inertia unchanged)
    r = bp.BALL_RADIUS
    for nm, quat in (("ball_band_z", [1, 0, 0, 0]), ("ball_band_x", [0.7071, 0, 0.7071, 0]), ("ball_band_y", [0.7071, 0.7071, 0, 0])):
        ball.add_geom(name=nm, type=G.mjGEOM_CYLINDER, size=[r * 1.004, 0.0012, 0], quat=quat, material="ball_mark",
                      density=0, **vis)
    ball.add_geom(name="ball_dot", type=G.mjGEOM_SPHERE, size=[0.0052, 0, 0], pos=[r * 0.97, 0, 0], rgba=[1, 1, 1, 1], density=0, **vis)
    ball.add_site(name="ball_site", size=[0.002, 0, 0])

    model = spec.compile()
    return (model, spec) if return_spec else model


def export_scene_xml(path, two_robots=False):
    """Write the complete MJCF of the scene (robot + table + lab) for inspection, e.g. `python -m mujoco.viewer --mjcf <path>`."""
    _, spec = build_model(return_spec=True, two_robots=two_robots)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(spec.to_xml())
    return path
