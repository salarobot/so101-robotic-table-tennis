"""Ball physics helpers: constants, drag, trajectory predictor and ball launcher.

All numbers are SI units. World frame: x along table length (robot side = +x),
y across the table width, z up. Table top is at z = TABLE_TOP.
"""
import numpy as np

# ---- ITTF-standard dimensions -------------------------------------------------
BALL_RADIUS = 0.020          # 40 mm ball
BALL_MASS = 0.0027           # 2.7 g
TABLE_LEN = 2.74
TABLE_WID = 1.525
TABLE_TOP = 0.76             # playing surface height
TABLE_THICK = 0.03
NET_HEIGHT = 0.1525
NET_HALF_WID = 0.9125        # net 1.83 m wide incl. posts
GRAVITY = 9.81
# ---- approximations -----------------------------------------------------------
AIR_DRAG_K = 0.5 * 1.2 * 0.40 * np.pi * BALL_RADIUS ** 2   # 0.5*rho*Cd*A (Cd~0.4)
REST_TABLE = 0.90            # vertical restitution used by the *predictor* (sim value is tuned, see README)
FRIC_LOSS = 0.92             # horizontal speed kept after a table bounce (predictor only)


def apply_drag(data, ball_body_id, ball_qvel_adr):
    """Quadratic air drag as an external force on the ball (no spin / Magnus)."""
    v = data.qvel[ball_qvel_adr:ball_qvel_adr + 3]
    data.xfrc_applied[ball_body_id, :3] = -AIR_DRAG_K * np.linalg.norm(v) * v


def predict_intercept(pos, vel, plane_x, e=REST_TABLE, fric=FRIC_LOSS, max_bounces=2):
    """Closed-form ballistic prediction (gravity + table bounces, no drag).

    Returns (point[3], time_to_point, n_bounces, velocity_at_point[3]). The point is where the ball crosses the
    vertical plane x = plane_x. If the ball is already past the plane (or never reaches it)
    the current / last predicted point is returned.
    """
    x, y, z = map(float, pos); vx, vy, vz = map(float, vel)
    g = GRAVITY; zb = TABLE_TOP + BALL_RADIUS; t_acc = 0.0; nb = 0
    if x >= plane_x or vx <= 1e-3:
        return np.array([x, y, z]), 0.0, nb, np.array([vx, vy, vz])
    for _ in range(max_bounces + 1):
        tp = (plane_x - x) / vx
        disc = vz * vz + 2 * g * (z - zb)
        tb = (vz + disc ** 0.5) / g if (disc >= 0 and z >= zb - 1e-4) else float("inf")
        if tp <= tb:
            return (np.array([x + vx * tp, y + vy * tp, z + vz * tp - 0.5 * g * tp * tp]), t_acc + tp, nb,
                    np.array([vx, vy, vz - g * tp]))
        x += vx * tb; y += vy * tb; vz = -(vz - g * tb) * e; z = zb
        vx *= fric; vy *= fric; t_acc += tb; nb += 1
        if abs(x) > TABLE_LEN / 2 or abs(y) > TABLE_WID / 2:     # bounced off the table
            break
    return np.array([x, y, z]), t_acc, nb, np.array([vx, vy, vz])


def predict_path(pos, vel, T=1.4, dt=0.02, e=REST_TABLE, fric=FRIC_LOSS):
    """Sampled ballistic path (gravity + table bounces, no drag) for visualisation. Returns (N,3) array."""
    p = np.array(pos, float); v = np.array(vel, float); zb = TABLE_TOP + BALL_RADIUS
    out = [p.copy()]
    for _ in range(int(T / dt)):
        v[2] -= GRAVITY * dt; p = p + v * dt
        if p[2] < zb and v[2] < 0 and abs(p[0]) < TABLE_LEN / 2 and abs(p[1]) < TABLE_WID / 2:
            p[2] = zb; v[2] = -v[2] * e; v[:2] *= fric
        out.append(p.copy())
        if p[2] < TABLE_TOP - 0.02 and not (abs(p[0]) < TABLE_LEN / 2 and abs(p[1]) < TABLE_WID / 2):
            break                                  # fell off the table: stop drawing
    return np.array(out)


def predict_landing(pos, vel):
    """Ballistic landing of a ball (no drag, no spin) on the table-top plane.

    Returns (landing_xy[2], net_clearance) where net_clearance = height of the ball above the net top when
    it crosses x=0 (NaN if it never crosses x=0 before landing)."""
    x, y, z = map(float, pos); vx, vy, vz = map(float, vel); g = GRAVITY; zb = TABLE_TOP + BALL_RADIUS
    disc = vz * vz + 2 * g * (z - zb)
    if disc < 0:
        return np.array([x, y]), float("nan")
    tl = (vz + disc ** 0.5) / g
    clr = float("nan")
    if vx < -1e-6 and x > 0:
        tn = -x / vx
        if tn < tl:
            clr = z + vz * tn - 0.5 * g * tn * tn - (TABLE_TOP + NET_HEIGHT)
    return np.array([x + vx * tl, y + vy * tl]), clr


class Launcher:
    """Generates ball launch states (pos, vel) aimed to bounce on the robot's half.

    The ball starts above the opponent half, flies over the net and is aimed to bounce at
    (xb, yb) on the robot's half after flight time T. Randomisation ranges come from the
    stage config dict ``cfg`` (keys: bounce_x, bounce_y, flight_time, launch_z, launch_y,
    launch_x; each a [lo, hi] pair; a degenerate pair = deterministic).
    """

    def __init__(self, cfg, rng):
        self.cfg = cfg; self.rng = rng

    def _u(self, key):
        lo, hi = self.cfg[key]
        return lo if lo == hi else self.rng.uniform(lo, hi)

    def sample(self):
        x0 = self._u("launch_x"); y0 = self._u("launch_y"); h0 = self._u("launch_z")
        xb = self._u("bounce_x"); yb = self._u("bounce_y"); T = self._u("flight_time")
        # solve ballistic (drag ignored for launch design) to land at (xb,yb) after T
        vx = (xb - x0) / T; vy = (yb - y0) / T
        z0 = TABLE_TOP + h0; zb = TABLE_TOP + BALL_RADIUS
        vz = (zb - z0 + 0.5 * GRAVITY * T * T) / T
        return np.array([x0, y0, z0]), np.array([vx, vy, vz])
