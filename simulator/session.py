"""SimSession: runs the trained policy in the MuJoCo environment and provides telemetry + 3D rendering with overlays.

Used by both the interactive Tk app and the headless video exporter (no GUI dependency in here).
"""
import os
from collections import deque
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
from environments.table_tennis_env import TableTennisEnv, ROOT
from environments import ball_physics as bp

COLORS = dict(gravity=(0.25, 0.45, 1.0, 1), drag=(0.7, 0.35, 0.95, 1), normal=(0.2, 0.85, 0.3, 1),
              friction=(1.0, 0.6, 0.1, 1), net=(1.0, 0.15, 0.15, 1), velocity=(0.1, 0.9, 0.95, 1),
              paddle=(0.95, 0.9, 0.2, 1))
FX_COLORS = dict(paddle=(1.0, 0.35, 0.1), table=(0.75, 0.9, 1.0), net=(1.0, 1.0, 1.0), floor=(0.8, 0.8, 0.8))
CAM_PRESETS = {  # name: (azimuth, elevation, distance, lookat)
    "Overview": (140, -18, 2.8, (0.3, 0.0, 0.9)),
    "Side": (90, -4, 3.0, (0.0, 0.0, 0.95)),
    "Top": (180, -89, 3.0, (0.0, 0.0, 0.8)),
    "Behind robot": (0, -14, 2.4, (-0.2, 0.0, 0.95)),
    "Close-up": (125, -14, 0.85, (0.55, 0.0, 1.0)),
}


def arrow_len(f, mg=bp.BALL_MASS * bp.GRAVITY):
    return 0.22 * (1 - np.exp(-f / (3 * mg)))


class SimSession:
    def __init__(self, model_path=None, stage=5, seed=0, policy="trained"):
        self.env = self._make_env(stage, seed)
        self.env.probe_on = True
        self.presets = CAM_PRESETS; self.title_word = "Episode"
        self.policy_name = policy
        path = model_path or os.path.join(ROOT, "checkpoints", self.default_checkpoint)
        self.model = PPO.load(path, device="cpu") if policy == "trained" else None
        self.m, self.d = self.env.model, self.env.data
        self.base_seed = seed; self.episode = -1
        self.cam = mujoco.MjvCamera(); self.set_camera("Overview"); self.follow = False
        self.show = dict(forces=True, velocity=True, trail=True, predict=True, contacts=True, intercept=True, hud=True)
        self._renderers = {}
        self.stats = dict(episodes=0, contact=0, returned=0, landed=0)
        self.cols = {}; self.rows = []
        self.next_episode()

    _n_robots = 1; banner_y = 52
    default_checkpoint = "final_model.zip"

    def _make_env(self, stage, seed):
        return TableTennisEnv(stage=stage, seed=seed)

    def _reset_env(self):
        self.obs, _ = self.env.reset(seed=self.base_seed + self.episode)

    def _advance(self):
        """Run the policy for one control step. Returns (reward, finished, info)."""
        a = self.model.predict(self.obs, deterministic=True)[0] if self.model else np.zeros(4)
        self.obs, r, te, tr, info = self.env.step(a)
        return r, te or tr, info

    def _decorate(self, P):
        vel6 = np.zeros(6); mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_GEOM, self.env.g_paddle, vel6, 0)
        P["paddle_vel"] = vel6[3:].copy()

    def _paddle_points(self, P):
        return [P["paddle"]]

    def _finish(self, info):
        m = info["episode_metrics"]
        self.result = "RETURNED & LANDED" if m["valid"] else "RETURNED OVER NET" if m["ret"] else "CONTACT, NO RETURN" if m["contact"] else "MISSED"
        self.stats["episodes"] += 1; self.stats["contact"] += m["contact"]; self.stats["returned"] += m["ret"]; self.stats["landed"] += m["valid"]
        self.episode_metrics = m

    def result_good(self):
        return self.result.startswith("RETURNED")

    def hud_extra(self):
        return ""

    # ------------------------------------------------------------------ episodes
    def restart(self):
        self.episode = -1; self.stats = dict(episodes=0, contact=0, returned=0, landed=0); self.next_episode()

    def next_episode(self, repeat=False):
        if not repeat:
            self.episode += 1
        self._reset_env()
        self.env.contact_events.clear(); self.env._prev_ct = set()
        self.done = False; self.result = None; self.t0 = float(self.d.time); self.k = 0
        self.rows = []; self.cols = {}
        self.trail = deque(maxlen=70); self.ptrails = [deque(maxlen=40) for _ in range(self._n_robots)]; self.fx = []; self.hold = {}
        self.last = None; self.ball_moves = False
        bpos, bvel = self.env._ball(); self.trail.append(bpos.copy())
        self._align_launcher(bpos, bvel)
        self.pred = bp.predict_path(bpos, bvel)
        self.frame_time = 0.0

    def reset_same(self):
        self.next_episode(repeat=True)

    def _align_launcher(self, pos, vel):
        dirv = vel / (np.linalg.norm(vel) + 1e-9); up = np.array([0, 0, 1.0])
        y = np.cross(up, dirv); y /= np.linalg.norm(y) + 1e-9; z = np.cross(dirv, y)
        mat = np.stack([dirv, y, z], axis=1).reshape(9)
        quat = np.zeros(4); mujoco.mju_mat2Quat(quat, mat)
        self.d.mocap_pos[0] = pos - dirv * 0.16; self.d.mocap_quat[0] = quat
        mujoco.mj_forward(self.m, self.d)

    # ------------------------------------------------------------------ stepping + telemetry
    def step(self):
        if self.done:
            return None
        r, finished, info = self._advance()
        P = self.env.probe_state(); self.k += 1
        self._decorate(P); P["reward"] = float(r); P["t_ep"] = P["t"] - self.t0
        self.last = P
        row = self._flatten(P); self.rows.append(row)
        for k, v in row.items():
            self.cols.setdefault(k, []).append(v)
        self.trail.append(P["pos"].copy())
        for tr, pp in zip(self.ptrails, self._paddle_points(P)):
            tr.append(pp.copy())
        self.pred = bp.predict_path(P["pos"], P["vel"])
        for e in self.env.contact_events:
            self.fx.append(dict(e, born=P["t"]))
            if e["type"] in ("paddle", "table", "net"):
                self.hold[e["type"]] = (e["pos"], P["t"])
        self.env.contact_events.clear()
        for key in ("normal", "friction", "paddle"):   # keep contact vectors visible for 0.12 s
            if np.linalg.norm(P["F"][key]) > 1e-4:
                self.hold["F_" + key] = (P["F"][key].copy(), P["t"])
        if finished:
            self.done = True; self._finish(info)
        return P

    def _flatten(self, P):
        F = P["F"]; row = dict(episode=self.episode, t=P["t_ep"], sim_time=P["t"])
        def v3(prefix, v):
            for ax, x in zip("xyz", v): row[f"{prefix}_{ax}"] = float(x)
        v3("ball_pos", P["pos"]); v3("ball_vel", P["vel"]); v3("ball_acc", P["acc"]); v3("ball_spin", P["spin"])
        row["ball_speed"] = P["speed"]; row["ball_acc_mag"] = float(np.linalg.norm(P["acc"]))
        for k, name in (("gravity", "F_gravity"), ("drag", "F_drag"), ("normal", "F_normal"), ("friction", "F_friction"),
                        ("paddle", "F_paddle"), ("table", "F_table"), ("sum", "F_sum"), ("net", "F_net_ma")):
            v3(name, F[k]); row[name + "_mag"] = float(np.linalg.norm(F[k]))
        row["F_residual"] = float(np.linalg.norm(F["sum"] - F["net"]))
        v3("momentum", P["momentum"]); row["momentum_mag"] = float(np.linalg.norm(P["momentum"]))
        row["ke_trans"] = P["ke_t"]; row["ke_rot"] = P["ke_r"]; row["pe"] = P["pe"]; row["energy_total"] = P["energy"]
        v3("paddle_pos", P["paddle"]); v3("paddle_vel", P["paddle_vel"]); v3("paddle_normal", P["paddle_normal"])
        row["paddle_speed"] = float(np.linalg.norm(P["paddle_vel"]))
        for i, (q, qt) in enumerate(zip(P["q"], P["q_target"])):
            row[f"joint{i + 1}_q"] = float(q); row[f"joint{i + 1}_target"] = float(qt)
        v3("predicted_intercept", P["icp"])
        for k, v in P["contact"].items(): row[f"contact_{k}"] = int(v)
        row["reward"] = P["reward"]
        return row

    # ------------------------------------------------------------------ camera
    def set_camera(self, name):
        az, el, dist, look = self.presets[name]
        self.cam.azimuth, self.cam.elevation, self.cam.distance = az, el, dist; self.cam.lookat[:] = look
        self.cam_name = name

    def mouse(self, action, dx, dy, w, h):
        act = {"rotate": mujoco.mjtMouse.mjMOUSE_ROTATE_V, "move": mujoco.mjtMouse.mjMOUSE_MOVE_V,
               "zoom": mujoco.mjtMouse.mjMOUSE_ZOOM}[action]
        mujoco.mjv_moveCamera(self.m, act, dx / h, dy / h, self.cam)
        self.cam.distance = float(np.clip(self.cam.distance, 0.25, 4.6))

    def _get_renderer(self, w, h):
        key = (w, h)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.m, h, w)
        return self._renderers[key]

    # ------------------------------------------------------------------ rendering
    def render(self, w, h):
        r = self._get_renderer(w, h)
        if self.follow and self.last is not None:
            self.cam.lookat[:] = 0.8 * self.cam.lookat + 0.2 * self.last["pos"]
        r.update_scene(self.d, camera=self.cam)
        self._overlay(r.scene)
        img = r.render()
        if self.show["hud"]:
            img = self._hud(img)
        return img

    @staticmethod
    def _add(scene, gtype, p1=None, p2=None, width=0.004, pos=None, size=None, rgba=(1, 1, 1, 1)):
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        eye = np.eye(3).reshape(9)
        if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            mujoco.mjv_initGeom(g, gtype, np.array([size, 0, 0]), np.asarray(pos, float), eye, np.array(rgba, np.float32))
        else:
            mujoco.mjv_initGeom(g, gtype, np.zeros(3), np.zeros(3), eye, np.array(rgba, np.float32))
            mujoco.mjv_connector(g, gtype, width, np.asarray(p1, float), np.asarray(p2, float))
        g.category = mujoco.mjtCatBit.mjCAT_DECOR; scene.ngeom += 1

    def _overlay(self, scene):
        P = self.last; sh = self.show; S = mujoco.mjtGeom
        bpos, bvel = self.env._ball()
        now = float(self.d.time)
        if sh["trail"] and len(self.trail) > 1:
            pts = list(self.trail); n = len(pts)
            for i in range(n - 1):
                f = (i + 1) / n
                self._add(scene, S.mjGEOM_CAPSULE, pts[i], pts[i + 1], 0.0035 * (0.4 + f), rgba=(1.0, 0.75 - 0.4 * (1 - f), 0.1, 0.25 + 0.7 * f))
            for tr, col in zip(self.ptrails, ((0.3, 1.0, 0.4), (0.4, 0.8, 1.0))):
                pp = list(tr)
                for i in range(len(pp) - 1):
                    f = (i + 1) / len(pp)
                    self._add(scene, S.mjGEOM_CAPSULE, pp[i], pp[i + 1], 0.003, rgba=(*col, 0.1 + 0.4 * f))
        if sh["predict"] and not self.done:
            for i in range(2, len(self.pred), 2):
                self._add(scene, S.mjGEOM_SPHERE, pos=self.pred[i], size=0.0045, rgba=(1.0, 1.0, 0.45, 0.8))
        if sh["intercept"] and self.env.pre_contact and not self.done:
            self._add(scene, S.mjGEOM_SPHERE, pos=self.env.icp, size=0.028, rgba=(0.2, 1.0, 0.4, 0.28))
        if sh["velocity"] and not self.done:
            sp = np.linalg.norm(bvel)
            if sp > 0.05:
                self._add(scene, S.mjGEOM_ARROW, bpos, bpos + bvel * 0.07, 0.004, rgba=COLORS["velocity"])
        if sh["forces"] and P is not None:
            F = P["F"]
            vecs = [("gravity", F["gravity"]), ("drag", F["drag"]), ("net", F["net"])]
            for key in ("normal", "friction", "paddle"):
                h = self.hold.get("F_" + key)
                if h is not None and now - h[1] < 0.12:
                    vecs.append((key, h[0]))
            for key, v in vecs:
                n = np.linalg.norm(v)
                if n < 1e-5:
                    continue
                L = arrow_len(n)
                self._add(scene, S.mjGEOM_ARROW, bpos, bpos + v / n * L, 0.0028 if key != "net" else 0.0035, rgba=COLORS[key])
        if sh["contacts"]:
            keep = []
            for e in self.fx:
                age = now - e["born"]
                if age > 0.35:
                    continue
                keep.append(e); f = age / 0.35; c = FX_COLORS.get(e["type"], (1, 1, 1))
                rad = 0.012 + 0.06 * f * (1.0 if e["type"] != "table" else 0.8)
                self._add(scene, S.mjGEOM_SPHERE, pos=e["pos"], size=rad, rgba=(*c, 0.55 * (1 - f)))
                self._add(scene, S.mjGEOM_SPHERE, pos=e["pos"], size=0.006 * (1 - f) + 0.002, rgba=(1, 1, 1, 0.95 * (1 - f)))
            self.fx = keep

    _font = None

    def _hud(self, img):
        im = Image.fromarray(img); dr = ImageDraw.Draw(im)
        if SimSession._font is None:
            try:
                SimSession._font = (ImageFont.load_default(size=15), ImageFont.load_default(size=12), ImageFont.load_default(size=20))
            except TypeError:
                f = ImageFont.load_default(); SimSession._font = (f, f, f)
        f1, f2, f3 = SimSession._font
        W, H = im.size; P = self.last
        t = 0.0 if P is None else P["t_ep"]
        txt = f"{self.title_word} {self.episode + 1}   t = {t:5.2f} s   view: {self.cam_name}{' (follow ball)' if self.follow else ''}"
        dr.rectangle([8, 8, 8 + dr.textlength(txt, font=f1) + 14, 34], fill=(0, 0, 0, 160)); dr.text((15, 12), txt, fill=(255, 255, 255), font=f1)
        if P is not None:
            sp = f"ball speed {P['speed']:.2f} m/s   spin {np.linalg.norm(P['spin']) / (2 * np.pi) * 60:.0f} rpm"
            dr.text((15, 38), sp, fill=(255, 235, 150), font=f2)
            ex = self.hud_extra()
            if ex:
                dr.text((15, 56), ex, fill=(180, 230, 255), font=f2)
        if self.done:
            ok = self.result_good()
            col = (40, 190, 80) if ok else (220, 70, 60)
            tw = dr.textlength(self.result, font=f3)
            by = self.banner_y; dr.rectangle([W / 2 - tw / 2 - 14, by, W / 2 + tw / 2 + 14, by + 38], fill=col); dr.text((W / 2 - tw / 2, by + 6), self.result, fill=(255, 255, 255), font=f3)
        # legend
        items = [("gravity", "gravity"), ("drag", "air drag"), ("normal", "normal"), ("friction", "friction"),
                 ("paddle", "paddle contact"), ("net", "net = m*a"), ("velocity", "velocity")]
        x = 12; y = H - 22
        for key, lab in items:
            c = tuple(int(255 * v) for v in COLORS[key][:3])
            dr.rectangle([x, y + 3, x + 12, y + 13], fill=c); dr.text((x + 16, y), lab, fill=(255, 255, 255), font=f2)
            x += 24 + dr.textlength(lab, font=f2)
        return np.asarray(im)
