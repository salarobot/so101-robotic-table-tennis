"""Gymnasium environment: SO-ARM101 + paddle returning a launched ping-pong ball (MuJoCo, CPU).

Action  (4,) in [-1,1]: normalised joint-velocity commands for shoulder_pan, shoulder_lift,
        elbow_flex, wrist_flex. They are integrated into joint *position targets* for the
        STS3215-style position servos of the official model; targets are clipped to joint limits and
        the rate is capped (max_joint_speed). wrist_roll and gripper are held at 0 (the blade is a
        disc, roll is irrelevant; the gripper holds the paddle).
Obs     (36,) normalised state vector, see _obs().
Stages  see config/ppo_config.yaml.  Stage 1 = reach a static ghost-ball target (same obs layout).
"""
import os
import numpy as np
import yaml
import mujoco
import gymnasium as gym
from gymnasium import spaces
from . import ball_physics as bp
from .scene_builder import build_model, ROOT
from .reward_function import RewardFunction

CFG_PATH = os.path.join(ROOT, "config", "ppo_config.yaml")


def load_config(path=CFG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


class TableTennisEnv(gym.Env):
    N_ARM = 4

    def __init__(self, stage=1, config=None, max_balls=1, seed=None):
        super().__init__()
        self.cfg = config or load_config()
        self.ecfg = self.cfg["env"]
        self.max_balls = max_balls
        self.model = build_model(robot_x=self.ecfg["robot_x"])
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.n_sub = int(round(1.0 / self.ecfg["control_hz"] / m.opt.timestep))
        self.ctrl_dt = self.n_sub * m.opt.timestep
        self.max_dq = self.ecfg["max_joint_speed"] * self.ctrl_dt
        self.base_pos = np.array([self.ecfg["robot_x"], 0.0, bp.TABLE_TOP])
        self.plane_x = self.ecfg["robot_x"] - self.ecfg["hit_plane_dx"]
        # ids
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.g_ball, self.g_paddle = gid("ball_geom"), gid("paddle")
        self.g_table, self.g_net, self.g_floor = gid("table_top"), gid("net_geom"), gid("floor")
        self.ball_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
        jb = m.joint("ball_free")
        self.bq, self.bv = jb.qposadr[0], jb.dofadr[0]
        names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
        self.jq = np.array([m.joint(n).qposadr[0] for n in names])
        self.jv = np.array([m.joint(n).dofadr[0] for n in names])
        rng_ = np.array([m.joint(n).range for n in names])
        self.q_lo, self.q_hi = rng_[:, 0] + 0.03, rng_[:, 1] - 0.03
        self.q_mid, self.q_half = rng_.mean(1), (rng_[:, 1] - rng_[:, 0]) / 2
        self.home_q = np.array(self.ecfg["home_q"], float)
        self.aim = np.array(self.ecfg["aim_point"], float)
        self._vel6 = np.zeros(6)
        self._prev_ct = set(); self.probe_on = False          # force / contact-event telemetry (used by the simulator GUI, off for training)
        self.contact_events = []
        self.set_stage(stage)
        self.rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(-np.inf, np.inf, (36,), np.float32)
        self.action_space = spaces.Box(-1, 1, (self.N_ARM,), np.float32)

    # ------------------------------------------------------------------ stages
    def set_stage(self, stage):
        self.stage = int(stage)
        sc = self.cfg["stages"][self.stage]
        self.scfg = sc
        # stage-specific overrides of the return target (stage 6 = rally play uses the rally aim point)
        self.aim = np.array(sc.get("aim_point", self.ecfg["aim_point"]), float)
        self.T_ret = float(sc.get("return_flight_time", self.ecfg["return_flight_time"]))
        self.playable_radius = float(sc.get("playable_radius", 9.9)); self.net_margin = float(sc.get("net_margin", 0.0))
        self.samples = None; self.sample_mix = float(sc.get("sample_mix", 0.0))
        if sc.get("launch_samples") and os.path.exists(os.path.join(ROOT, sc["launch_samples"])):
            z = np.load(os.path.join(ROOT, sc["launch_samples"])); self.samples = (z["pos"], z["vel"])
        self.static_target = sc["mode"] == "static_target"
        self.max_steps = sc["max_steps"]
        self.reward_fn = RewardFunction(sc["weights"])
        self.launch_cfg = sc.get("launch")

    # ------------------------------------------------------------------ helpers
    def _paddle(self):
        d = self.data
        return d.geom_xpos[self.g_paddle].copy(), d.geom_xmat[self.g_paddle].reshape(3, 3)[:, 2].copy()

    def _ball(self):
        return self.data.qpos[self.bq:self.bq + 3].copy(), self.data.qvel[self.bv:self.bv + 3].copy()

    def _set_ball(self, pos, vel):
        d = self.data
        d.qpos[self.bq:self.bq + 3] = pos; d.qpos[self.bq + 3:self.bq + 7] = [1, 0, 0, 0]
        d.qvel[self.bv:self.bv + 6] = np.r_[vel, 0, 0, 0]

    def _desired_return(self, p, v_in):
        """Desired outgoing velocity (to land at aim point) and the paddle normal producing it."""
        T = self.T_ret; zb = bp.TABLE_TOP + bp.BALL_RADIUS
        vxy = (self.aim - p[:2]) / T
        vz = (zb - p[2] + 0.5 * bp.GRAVITY * T * T) / T
        v_out = np.array([vxy[0], vxy[1], vz])
        n = v_out - v_in; n = n / (np.linalg.norm(n) + 1e-9)
        return v_out, n

    def _launch(self):
        self._ball_geom_collide(True)
        if self.samples is not None and self.rng.random() < self.sample_mix:
            i = int(self.rng.integers(len(self.samples[0])))        # a return ball that the other robot really played
            pos = self.samples[0][i] + self.rng.normal(0, 0.01, 3); vel = self.samples[1][i] + self.rng.normal(0, 0.05, 3)
        else:
            pos, vel = bp.Launcher(self.launch_cfg, self.rng).sample()
        self._set_ball(pos, vel)
        self.served += 1
        self.b = dict(contact=False, intercepted=False, bounced=False, crossed=False, landed=False,
                      resolved=False, steps=0, contact_step=-1)
        self.pre_contact = True

    def _ball_geom_collide(self, on):
        self.model.geom_contype[self.g_ball] = 1 if on else 0
        self.model.geom_conaffinity[self.g_ball] = 1 if on else 0

    def _fk_paddle_for(self, q):
        d2 = self._scratch
        d2.qpos[:] = self.data.qpos; d2.qpos[self.jq] = q
        mujoco.mj_kinematics(self.model, d2)
        return d2.geom_xpos[self.g_paddle].copy()

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        q0 = self.home_q + self.rng.uniform(-1, 1, 4) * self.ecfg["home_noise"]
        d.qpos[self.jq] = q0; self.target_q = q0.copy(); d.ctrl[:] = 0; d.ctrl[:4] = q0
        d.xfrc_applied[:] = 0
        mujoco.mj_forward(m, d)
        # settle servos
        for _ in range(50):
            mujoco.mj_step(m, d)
        d.qvel[:] = 0
        self.steps = 0; self.served = 0
        self.rally = 0; self.ep = dict(intercept=0, contact=0, ret=0, valid=0, reach=0, quality=0.0)
        self.prev_ball_contacts = dict(table=False)
        if not hasattr(self, "_scratch"):
            self._scratch = mujoco.MjData(m)
        if self.static_target:
            self._sample_static_target()
        else:
            self._launch()
        self._update_prediction()
        self.d_prev = self._dist_target()
        return self._obs(), {}

    def _sample_static_target(self):
        # reachable target = FK of a random joint configuration (guaranteed reachable)
        for _ in range(200):
            q = self.home_q + self.rng.uniform(-1, 1, 4) * np.array([0.7, 0.5, 0.5, 0.5])
            q = np.clip(q, self.q_lo, self.q_hi)
            p = self._fk_paddle_for(q)
            if p[2] > bp.TABLE_TOP + 0.05 and abs(p[0] - self.base_pos[0]) > 0.1:
                break
        self.target_pos = p
        self._ball_geom_collide(False)
        self._set_ball(p, np.zeros(3))
        self.b = dict(contact=False, intercepted=False, bounced=False, crossed=False, landed=False,
                      resolved=False, steps=0, contact_step=-1)
        self.pre_contact = True
        self.reach_count = 0

    def _update_prediction(self):
        bpos, bvel = self._ball()
        if self.static_target:
            self.icp, self.t_icp = self.target_pos.copy(), 0.0
            self.v_des, self.n_des = np.zeros(3), np.zeros(3)
            return
        if self.pre_contact:
            self.icp, self.t_icp, _, vin = bp.predict_intercept(bpos, bvel, self.plane_x)
            self.v_des, self.n_des = self._desired_return(self.icp, vin)
        else:
            self.icp, self.t_icp = bpos.copy(), 0.0

    def _dist_target(self):
        p, _ = self._paddle()
        return float(np.linalg.norm(p - self.icp))

    def _obs(self):
        d = self.data
        q = d.qpos[self.jq]; qd = d.qvel[self.jv]
        bpos, bvel = self._ball(); p, n = self._paddle()
        o = np.concatenate([
            (q - self.q_mid) / self.q_half, qd / 5.0, (self.target_q - self.q_mid) / self.q_half,
            (bpos - self.base_pos) / [1.0, 0.8, 0.6], bvel / 5.0,
            (p - self.base_pos) / 0.5, n, (bpos - p) / 0.5, (self.icp - p) / 0.5,
            [min(self.t_icp, 1.5) / 1.5], self.n_des, [float(self.b["contact"]), float(self.b["bounced"])]])
        return o.astype(np.float32)

    # ------------------------------------------------------------------ stepping
    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        m, d = self.model, self.data
        self.target_q = np.clip(self.target_q + a * self.max_dq, self.q_lo, self.q_hi)
        d.ctrl[:4] = self.target_q
        ev = dict(contact_new=False, bounce_robot=None, bounce_opp=None, net_hit=False, floor_hit=False)
        drag = self.ecfg["air_drag"] and not self.static_target
        if self.probe_on:
            self._probe_begin()
        for _ in range(self.n_sub):
            if drag:
                bp.apply_drag(d, self.ball_body, self.bv)
            if self.probe_on:
                self._pf["drag"] += d.xfrc_applied[self.ball_body, :3] * m.opt.timestep / self.ctrl_dt
            mujoco.mj_step(m, d)
            self._scan_contacts(ev)
            if self.static_target:
                self._set_ball(self.target_pos, np.zeros(3))
        self.steps += 1; self.b["steps"] += 1
        reward, comps, terminated, info = self._events_and_reward(ev, a)
        truncated = (not terminated) and self.steps >= self.max_steps
        if truncated and not self.static_target and not self.b["resolved"]:
            # ran out of time: treat as miss/invalid
            reward += self._resolve_timeout()
        if terminated or truncated:
            info["episode_metrics"] = self._episode_metrics()
        return self._obs(), reward, terminated, truncated, info

    def _scan_contacts(self, ev):
        d = self.data; ball_table_now = False
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = c.geom1, c.geom2
            if self.g_ball not in (g1, g2):
                continue
            other = g2 if g1 == self.g_ball else g1
            if self.probe_on:
                self._probe_contact(i, c, g1 == self.g_ball, other)
            if other == self.g_paddle:
                if not self.b["contact"]:
                    ev["contact_new"] = True; self.b["contact"] = True
                    self.b["contact_step"] = self.b["steps"]
                    mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, self.g_paddle, self._vel6, 0)
                    ev["paddle_vel"] = self._vel6[3:].copy()
            elif other == self.g_table:
                ball_table_now = True
                if not self.prev_ball_contacts["table"]:
                    bpos, _ = self._ball()
                    (ev.__setitem__("bounce_opp", bpos) if bpos[0] < 0 else ev.__setitem__("bounce_robot", bpos))
            elif other == self.g_net:
                ev["net_hit"] = True
            elif other == self.g_floor:
                ev["floor_hit"] = True
        self.prev_ball_contacts["table"] = ball_table_now

    # ------------------------------------------------------------------ force probe (for the simulator GUI)
    def _probe_begin(self):
        z = lambda: np.zeros(3)
        self._pf = dict(drag=z(), normal=z(), friction=z(), paddle=z(), table=z(), net=z(), floor=z())
        self._pv0 = self._ball()[1]
        self._now_ct = set()

    def _probe_contact(self, i, c, ball_is_geom1, other):
        """Accumulate time-averaged contact force ON the ball (world frame), split into normal / friction."""
        f6 = np.zeros(6); mujoco.mj_contactForce(self.model, self.data, i, f6)
        R = np.asarray(c.frame).reshape(3, 3)             # rows: normal, tangent1, tangent2 (world)
        sign = -1.0 if ball_is_geom1 else 1.0             # force is exerted on geom2 by geom1
        fn = sign * R[0] * f6[0]; ft = sign * (R[1] * f6[1] + R[2] * f6[2]); w = self.model.opt.timestep / self.ctrl_dt
        self._pf["normal"] += fn * w; self._pf["friction"] += ft * w
        key = {self.g_paddle: "paddle", self.g_table: "table", self.g_net: "net", self.g_floor: "floor"}.get(other)
        if key:
            self._pf[key] += (fn + ft) * w
            self._now_ct.add(key)
            if key not in self._prev_ct:
                self.contact_events.append(dict(type=key, pos=np.array(c.pos), t=float(self.data.time),
                                                force=float(np.linalg.norm(fn + ft))))

    def probe_state(self):
        """Telemetry for the last control step (call after step()). Returns dict of numpy/float values."""
        d = self.data
        pos, vel = self._ball(); mass = bp.BALL_MASS
        v0 = self._pv0; acc = (vel - v0) / self.ctrl_dt
        w_loc = d.qvel[self.bv + 3:self.bv + 6].copy()
        F = {k: v.copy() for k, v in self._pf.items()}
        F["gravity"] = np.array([0, 0, -mass * bp.GRAVITY])
        F["sum"] = F["gravity"] + F["drag"] + F["normal"] + F["friction"]
        F["net"] = mass * acc                              # m * a (what the integrator actually produced)
        self._prev_ct = self._now_ct
        I = 0.4 * mass * bp.BALL_RADIUS ** 2
        ke_t = 0.5 * mass * float(vel @ vel); ke_r = 0.5 * I * float(w_loc @ w_loc)
        pe = mass * bp.GRAVITY * (pos[2] - bp.TABLE_TOP)
        pp, pn = self._paddle()
        return dict(t=float(d.time), pos=pos, vel=vel, acc=acc, spin=w_loc, F=F, momentum=mass * vel,
                    ke_t=ke_t, ke_r=ke_r, pe=pe, energy=ke_t + ke_r + pe, speed=float(np.linalg.norm(vel)),
                    paddle=pp, paddle_normal=pn, q=d.qpos[self.jq].copy(), q_target=self.target_q.copy(),
                    icp=self.icp.copy(), contact={k: (k in self._now_ct) for k in ("paddle", "table", "net", "floor")})

    def _events_and_reward(self, ev, a):
        b = self.b; bpos, bvel = self._ball(); p, n = self._paddle()
        e = dict(action=a, near_limit=float(np.mean(np.abs((self.data.qpos[self.jq] - self.q_mid) / self.q_half) > 0.95)),
                 shaping_active=False)
        terminated = False; info = {}
        if self.static_target:
            d_now = float(np.linalg.norm(p - self.target_pos))
            e.update(shaping_active=True, d_prev=self.d_prev, d_now=d_now)
            self.reach_count = self.reach_count + 1 if d_now < 0.03 else 0
            if self.reach_count >= 3:
                e["reached"] = True; terminated = True; self.ep["reach"] = 1
            self.d_prev = d_now; self.icp = self.target_pos.copy(); self.t_icp = 0.0
            r, comps = self.reward_fn(e)
            return r, comps, terminated, info
        # ---- ball episode ----
        if ev["bounce_robot"] is not None and not b["contact"]:
            b["bounced"] = True
        if ev["contact_new"]:
            e["contact_new"] = True; e["contact_cos"] = 0.0
            self.ep["contact"] = 1; self.pre_contact = False
            e["swing"] = float(np.clip(ev["paddle_vel"] @ n / 1.5, 0.0, 1.0))   # paddle speed towards the ball
            self.b["q_wait"] = 2                      # evaluate outgoing ball 2 control steps later
        dpb = float(np.linalg.norm(bpos - p))
        if not b["intercepted"] and (ev["contact_new"] or (self.pre_contact and dpb < self.ecfg["intercept_radius"])):
            b["intercepted"] = True; e["intercept_new"] = True; self.ep["intercept"] = 1
        if self.pre_contact or ev["contact_new"]:
            self._update_prediction()
            d_now = self._dist_target()
            e.update(shaping_active=self.pre_contact, d_prev=self.d_prev, d_now=d_now)
            self.d_prev = d_now
        if b.get("q_wait", 0) > 0:
            b["q_wait"] -= 1
            if b["q_wait"] == 0:                      # quality = how close the predicted landing is to the aim point
                land, clr = bp.predict_landing(bpos, bvel)
                err = float(np.linalg.norm(land - self.aim)); ok = bvel[0] < 0
                clear = 1.0 if (not np.isnan(clr) and clr > self.net_margin) else 0.4
                e["quality_new"] = True; e["quality"] = float(ok) * clear * float(np.exp(-err ** 2 / (2 * 0.8 ** 2)))
                self.ep["quality"] = e["quality"]
        e["orient_active"] = bool(self.pre_contact and dpb < 0.25 and bvel[0] > 0)
        if e["orient_active"]:
            e["normal_cos"] = float(n @ self.n_des)
        # post-contact outcome tracking
        if b["contact"]:
            if not b["crossed"] and bpos[0] < 0 and bvel[0] < 0 and bpos[2] > bp.TABLE_TOP + bp.NET_HEIGHT:
                b["crossed"] = True; e["crossed_new"] = True; self.ep["ret"] = 1
            if ev["bounce_opp"] is not None and b["crossed"] and not b["landed"]:
                b["landed"] = True; e["landed_new"] = True; self.ep["valid"] = 1
                e["land_err"] = float(np.linalg.norm(ev["bounce_opp"][:2] - self.aim))
                if e["land_err"] > self.playable_radius:         # lands too far from the aim: the opponent could not reach it
                    e["unplayable"] = True; self.ep["valid"] = 0
        # resolution
        fail_pre = (not b["contact"]) and (bpos[0] > self.ecfg["robot_x"] + 0.05 or bpos[2] < bp.TABLE_TOP - 0.05
                                            or ev["floor_hit"] or (b["bounced"] and bvel[0] < 0.05 and bpos[2] < bp.TABLE_TOP + 0.04))
        fail_post = b["contact"] and (not b["landed"]) and (
            ev["net_hit"] or ev["floor_hit"] or bpos[2] < bp.TABLE_TOP - 0.05 or ev["bounce_robot"] is not None
            or (bpos[0] < -bp.TABLE_LEN / 2 - 0.05))
        if fail_pre and not b["resolved"]:
            e["missed"] = True; b["resolved"] = True; terminated = True
        elif fail_post and not b["resolved"]:
            e["invalid"] = not b["crossed"] or True; b["resolved"] = True; terminated = True
        elif b["landed"] and not b["resolved"]:
            b["resolved"] = True; self.rally += 1
            if self.served < self.max_balls:
                self._launch(); self._update_prediction(); self.d_prev = self._dist_target()
            else:
                terminated = True
        r, comps = self.reward_fn(e)
        return r, comps, terminated, info

    def _resolve_timeout(self):
        self.b["resolved"] = True
        w = self.reward_fn.w
        return -w.get("miss", 0) if not self.b["contact"] else -w.get("invalid", 0)

    def _episode_metrics(self):
        return dict(intercept=self.ep["intercept"], contact=self.ep["contact"], ret=self.ep["ret"],
                    valid=self.ep["valid"], reach=self.ep["reach"], quality=self.ep["quality"], rally=self.rally, steps=self.steps,
                    ctrl_dt=self.ctrl_dt)
