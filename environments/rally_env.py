"""Two-robot rally environment: two SO-ARM101 arms, one at each end of the table, play against each other.

Both robots are driven by the SAME trained policy. Robot B (at -x) is a 180-degree rotation of robot A (at +x), so its
observation is built in its own frame (x,y negated) and the policy sees exactly what it saw in training.
A robot is controlled by the policy only while the ball is coming towards it (from the opponent's hit until its own hit);
otherwise a scripted controller moves it back to the ready pose.

Rules (simplified ITTF): a serve is fired by a launcher and must bounce once on the receiver's half; every return must be
hit after one bounce on the hitter's own half, clear the net and bounce on the other half. A fault ends the rally and
the other robot scores. Hitting before the bounce (volley), net, floor, double bounce, bounce on the own half are faults.
"""
import numpy as np
import mujoco
from . import ball_physics as bp
from .scene_builder import build_model
from .table_tennis_env import load_config

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
NAMES = ("A", "B")


class RallyEnv:
    def __init__(self, config=None, seed=None):
        self.cfg = config or load_config()
        self.ecfg = self.cfg["env"]; self.rcfg = self.cfg["rally"]
        self.launch_cfg = self.cfg["stages"][5]["launch"]
        self.model = build_model(robot_x=self.ecfg["robot_x"], two_robots=True)
        self.data = mujoco.MjData(self.model); m = self.model
        self.n_sub = int(round(1.0 / self.ecfg["control_hz"] / m.opt.timestep)); self.ctrl_dt = self.n_sub * m.opt.timestep
        self.max_dq = self.ecfg["max_joint_speed"] * self.ctrl_dt
        self.stage = "rally"; self.max_steps = self.rcfg["max_steps"]
        rx = self.ecfg["robot_x"]
        self.base_pos = np.array([rx, 0.0, bp.TABLE_TOP]); self.base_pos_b = np.array([-rx, 0.0, bp.TABLE_TOP])
        self.plane_x = rx - self.ecfg["hit_plane_dx"]                     # in each robot's own frame
        self.aim = np.array(self.rcfg["aim_point"], float); self.T_ret = self.rcfg["return_flight_time"]
        self.sign = (1.0, -1.0)
        self.local = np.array([[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0]])         # world -> robot frame (180 deg about z for B)
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.g_ball, self.g_table, self.g_net, self.g_floor = gid("ball_geom"), gid("table_top"), gid("net_geom"), gid("floor")
        self.g_paddle = (gid("paddle"), gid("b_paddle"))
        self.ball_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
        jb = m.joint("ball_free"); self.bq, self.bv = jb.qposadr[0], jb.dofadr[0]
        pre = ("", "b_")
        self.jq = [np.array([m.joint(pre[r] + n).qposadr[0] for n in ARM]) for r in (0, 1)]
        self.jv = [np.array([m.joint(pre[r] + n).dofadr[0] for n in ARM]) for r in (0, 1)]
        self.act = [np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, pre[r] + n) for n in ARM]) for r in (0, 1)]
        rng_ = np.array([m.joint(n).range for n in ARM])
        self.q_lo, self.q_hi = rng_[:, 0] + 0.03, rng_[:, 1] - 0.03
        self.q_mid, self.q_half = rng_.mean(1), (rng_[:, 1] - rng_[:, 0]) / 2
        self.home_q = np.array(self.ecfg["home_q"], float)
        self.rng = np.random.default_rng(seed)
        self.probe_on = False; self._prev_ct = set(); self.contact_events = []
        self.points = [0, 0]

    # ------------------------------------------------------------------ frames
    def L(self, v, r):
        return np.asarray(v) * self.local[r]

    def _ball(self):
        return self.data.qpos[self.bq:self.bq + 3].copy(), self.data.qvel[self.bv:self.bv + 3].copy()

    def _paddle(self, r):
        d = self.data; g = self.g_paddle[r]
        return d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3)[:, 2].copy()

    # ------------------------------------------------------------------ episode
    def reset(self, seed=None, server=None):
        """New rally. The launcher serves towards robot `receiver` (alternates with the episode number)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d); d.xfrc_applied[:] = 0
        self.target_q = []
        for r in (0, 1):
            q0 = self.home_q + self.rng.uniform(-1, 1, 4) * self.ecfg["home_noise"]
            d.qpos[self.jq[r]] = q0; self.target_q.append(q0.copy()); d.ctrl[self.act[r]] = q0
        mujoco.mj_forward(m, d)
        for _ in range(50):
            mujoco.mj_step(m, d)
        d.qvel[:] = 0
        self.steps = 0; self.hits = 0; self.rally = 0; self.over = False; self.outcome = None
        self.receiver = 1 if server == "A" else 0 if server == "B" else int(self.rng.integers(2))
        self.last_hitter = None; self.hit_done = [False, False]; self.recv_bounced = False
        self.landed = True; self.crossed = True       # serve: no landing requirement until a robot hits
        pos, vel = bp.Launcher(self.launch_cfg, self.rng).sample()
        sgn = self.local[self.receiver]                      # launch towards the receiver (mirror for B)
        self._set_ball(pos * sgn, vel * sgn)
        self.prev_table = False
        self._predict()
        return self.obs(self.receiver), {}

    def _set_ball(self, pos, vel):
        d = self.data
        d.qpos[self.bq:self.bq + 3] = pos; d.qpos[self.bq + 3:self.bq + 7] = [1, 0, 0, 0]
        d.qvel[self.bv:self.bv + 6] = np.r_[vel, 0, 0, 0]

    # ------------------------------------------------------------------ prediction / observation (robot frame)
    def _desired_return(self, p, v_in):
        T = self.T_ret; zb = bp.TABLE_TOP + bp.BALL_RADIUS
        vxy = (self.aim - p[:2]) / T
        vz = (zb - p[2] + 0.5 * bp.GRAVITY * T * T) / T
        v_out = np.array([vxy[0], vxy[1], vz]); n = v_out - v_in
        return v_out, n / (np.linalg.norm(n) + 1e-9)

    def _predict(self):
        """Interception point / desired paddle normal of the receiver, in ITS frame; world copy in self.icp."""
        r = self.receiver; bpos, bvel = self._ball()
        pl, vl = self.L(bpos, r), self.L(bvel, r)
        if not self.hit_done[r]:
            icp, self.t_icp, _, vin = bp.predict_intercept(pl, vl, self.plane_x)
            self.icp_l = icp; self.v_des, self.n_des = self._desired_return(icp, vin)
        else:
            self.icp_l, self.t_icp = pl.copy(), 0.0
        self.icp = self.L(self.icp_l, r)                       # the rotation is its own inverse
        self.pre_contact = not self.hit_done[r]

    @property
    def active(self):
        """Robots currently driven by the policy (only the receiver, until it has hit the ball)."""
        return [(not self.over) and r == self.receiver and not self.hit_done[r] for r in (0, 1)]

    def obs(self, r):
        d = self.data; q = d.qpos[self.jq[r]]; qd = d.qvel[self.jv[r]]
        bpos, bvel = self._ball(); p, n = self._paddle(r)
        bl, vl, pl, nl = self.L(bpos, r), self.L(bvel, r), self.L(p, r), self.L(n, r)
        base = self.base_pos
        if r == self.receiver:
            icp, t_icp, n_des = self.icp_l, self.t_icp, self.n_des
        else:
            icp, t_icp, n_des = bl, 0.0, np.zeros(3)
        contact = float(self.hit_done[r]); bounced = float(self.recv_bounced and r == self.receiver)
        o = np.concatenate([(q - self.q_mid) / self.q_half, qd / 5.0, (self.target_q[r] - self.q_mid) / self.q_half,
                            (bl - base) / [1.0, 0.8, 0.6], vl / 5.0, (pl - base) / 0.5, nl, (bl - pl) / 0.5,
                            (icp - pl) / 0.5, [min(t_icp, 1.5) / 1.5], n_des, [contact, bounced]])
        return o.astype(np.float32)

    # ------------------------------------------------------------------ stepping
    def step(self, actions):
        """actions: [a_A, a_B]; entries for robots that are not policy-controlled are ignored (scripted ready pose)."""
        m, d = self.model, self.data; act = self.active
        for r in (0, 1):
            if act[r] and actions[r] is not None:
                a = np.clip(np.asarray(actions[r], float), -1, 1)
                tq = self.target_q[r] + a * self.max_dq
            else:
                tq = self.target_q[r] + np.clip(self.home_q - self.target_q[r], -self.max_dq, self.max_dq)
            self.target_q[r] = np.clip(tq, self.q_lo, self.q_hi); d.ctrl[self.act[r]] = self.target_q[r]
        ev = dict(table=[], hit=[], net=False, floor=False)
        if self.probe_on:
            self._probe_begin()
        for _ in range(self.n_sub):
            bp.apply_drag(d, self.ball_body, self.bv)
            if self.probe_on:
                self._pf["drag"] += d.xfrc_applied[self.ball_body, :3] * m.opt.timestep / self.ctrl_dt
            mujoco.mj_step(m, d)
            self._scan(ev)
            if self._judge(ev):
                ev = dict(table=[], hit=[], net=False, floor=False)
        self.steps += 1
        self._advance_state()
        if not self.over and self.steps >= self.max_steps:
            self._end(None, "time limit (30 s)")
        self._predict()
        return self.over

    def _scan(self, ev):
        d = self.data; table_now = False
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = c.geom1, c.geom2
            if self.g_ball not in (g1, g2):
                continue
            other = g2 if g1 == self.g_ball else g1
            if self.probe_on:
                self._probe_contact(i, c, g1 == self.g_ball, other)
            if other in self.g_paddle:
                r = self.g_paddle.index(other)
                if r not in ev["hit"] and not self.hit_done[r]:
                    ev["hit"].append(r)
            elif other == self.g_table:
                table_now = True
                if not self.prev_table:
                    ev["table"].append(0 if self._ball()[0][0] > 0 else 1)       # side = owner of that half (A at +x)
            elif other == self.g_net:
                ev["net"] = True
            elif other == self.g_floor:
                ev["floor"] = True
        self.prev_table = table_now

    # ------------------------------------------------------------------ rules
    def _end(self, winner, reason):
        self.over = True
        self.outcome = dict(winner=None if winner is None else NAMES[winner], reason=reason, returns=self.rally, hits=self.hits)
        if winner is not None:
            self.points[winner] += 1

    def _judge(self, ev):
        """Apply the rules to the events of one substep. Returns True if something was consumed."""
        if self.over:
            return False
        recv = self.receiver; hitter = self.last_hitter; other = 1 - recv
        who_lost = lambda lose, why: self._end(1 - lose, why)
        did = False
        for r in ev["hit"]:
            did = True
            if r != recv:
                continue
            if not self.recv_bounced and not self.rcfg["allow_volley"]:
                who_lost(r, f"robot {NAMES[r]} hit the ball before it bounced (volley)"); return True
            self.hit_done[r] = True; self.hits += 1
            if hitter is not None:
                self.rally += 1
            elif True:
                self.rally += 1                                  # a returned serve counts as the first return
            self.last_hitter = r; self.receiver = 1 - r; self.recv_bounced = False
            self.landed = False; self.crossed = False; self.hit_done[1 - r] = False
            recv, hitter, other = self.receiver, r, r
        for side in ev["table"]:
            did = True
            if hitter is None:                                   # serve: must land on the receiver's half
                if side == recv and not self.recv_bounced:
                    self.recv_bounced = True
                elif side == recv:
                    who_lost(recv, f"robot {NAMES[recv]} let the serve bounce twice"); return True
                continue
            if side == recv:
                if not self.landed:
                    self.landed = True; self.recv_bounced = True
                    if not self.crossed:
                        self.crossed = True
                elif self.recv_bounced:
                    who_lost(recv, f"robot {NAMES[recv]} let the ball bounce twice"); return True
            else:
                if not self.landed:
                    who_lost(hitter, f"robot {NAMES[hitter]} played the ball onto its own half"); return True
        if ev["net"]:
            did = True
            if hitter is None:
                self._end(None, "serve hit the net (let)")
            else:
                who_lost(hitter, f"robot {NAMES[hitter]} hit the net"); 
            return True
        if ev["floor"]:
            did = True
            if hitter is None:
                self._end(None, "serve missed the table")
            elif self.landed:
                who_lost(recv, f"robot {NAMES[recv]} missed the ball")
            else:
                who_lost(hitter, f"robot {NAMES[hitter]} hit the ball off the table")
            return True
        return did

    def _advance_state(self):
        """Per-control-step checks that are not contact events (ball left the play area, passed a robot, ...)."""
        if self.over:
            return
        bpos, bvel = self._ball(); recv = self.receiver; hitter = self.last_hitter
        if bpos[2] < bp.TABLE_TOP - 0.05:
            if hitter is None:
                self._end(None, "serve missed the table")
            elif self.landed:
                self._end(hitter, f"robot {NAMES[recv]} missed the ball")
            else:
                self._end(1 - hitter, f"robot {NAMES[hitter]} hit the ball off the table")

    # ------------------------------------------------------------------ force probe (same as the single-robot env)
    def _probe_begin(self):
        z = lambda: np.zeros(3)
        self._pf = dict(drag=z(), normal=z(), friction=z(), paddle=z(), table=z(), net=z(), floor=z())
        self._pv0 = self._ball()[1]; self._now_ct = set()

    def _probe_contact(self, i, c, ball_is_geom1, other):
        f6 = np.zeros(6); mujoco.mj_contactForce(self.model, self.data, i, f6)
        R = np.asarray(c.frame).reshape(3, 3)
        sign = -1.0 if ball_is_geom1 else 1.0
        fn = sign * R[0] * f6[0]; ft = sign * (R[1] * f6[1] + R[2] * f6[2]); w = self.model.opt.timestep / self.ctrl_dt
        self._pf["normal"] += fn * w; self._pf["friction"] += ft * w
        key = "paddle" if other in self.g_paddle else {self.g_table: "table", self.g_net: "net", self.g_floor: "floor"}.get(other)
        if key:
            self._pf[key] += (fn + ft) * w; self._now_ct.add(key)
            if key not in self._prev_ct:
                self.contact_events.append(dict(type=key, pos=np.array(c.pos), t=float(self.data.time), force=float(np.linalg.norm(fn + ft))))

    def probe_state(self):
        d = self.data; pos, vel = self._ball(); mass = bp.BALL_MASS
        acc = (vel - self._pv0) / self.ctrl_dt; w_loc = d.qvel[self.bv + 3:self.bv + 6].copy()
        F = {k: v.copy() for k, v in self._pf.items()}
        F["gravity"] = np.array([0, 0, -mass * bp.GRAVITY]); F["sum"] = F["gravity"] + F["drag"] + F["normal"] + F["friction"]
        F["net"] = mass * acc
        self._prev_ct = self._now_ct
        I = 0.4 * mass * bp.BALL_RADIUS ** 2
        ke_t = 0.5 * mass * float(vel @ vel); ke_r = 0.5 * I * float(w_loc @ w_loc); pe = mass * bp.GRAVITY * (pos[2] - bp.TABLE_TOP)
        pads = [self._paddle(r) for r in (0, 1)]
        return dict(t=float(d.time), pos=pos, vel=vel, acc=acc, spin=w_loc, F=F, momentum=mass * vel, ke_t=ke_t, ke_r=ke_r, pe=pe,
                    energy=ke_t + ke_r + pe, speed=float(np.linalg.norm(vel)),
                    paddles=[p for p, _ in pads], paddle_normals=[n for _, n in pads],
                    qs=[d.qpos[self.jq[r]].copy() for r in (0, 1)], q_targets=[self.target_q[r].copy() for r in (0, 1)],
                    icp=self.icp.copy(), contact={k: (k in self._now_ct) for k in ("paddle", "table", "net", "floor")})
