"""RallySession: two SO-ARM101 robots playing against each other (same trained policy on both sides).

Same interface as SimSession (telemetry, overlays, camera, HUD), so the Tk dashboard, the plots, the recorder and the
video exporter work unchanged.
"""
import numpy as np
import mujoco
from environments.rally_env import RallyEnv, NAMES
from simulator.session import SimSession

PRESETS = {  # name: (azimuth, elevation, distance, lookat)
    "Overview": (140, -22, 2.9, (0.0, 0.0, 0.85)),
    "Side": (90, -4, 3.6, (0.0, 0.0, 0.95)),
    "Top": (180, -89, 3.4, (0.0, 0.0, 0.8)),
    "Behind robot A": (180, -14, 2.6, (-0.1, 0.0, 0.95)),
    "Behind robot B": (0, -14, 2.6, (0.1, 0.0, 0.95)),
    "Close-up A": (125, -14, 0.9, (0.5, 0.0, 1.0)),
    "Close-up B": (-55, -14, 0.9, (-0.5, 0.0, 1.0)),
}
PER_ROBOT = ("paddle_", "joint", "predicted_intercept")


class RallySession(SimSession):
    _n_robots = 2; banner_y = 84
    default_checkpoint = "rally_model.zip"

    def __init__(self, model_path=None, stage=None, seed=0, policy="trained"):
        super().__init__(model_path=model_path, stage=stage, seed=seed, policy=policy)
        self.presets = PRESETS; self.title_word = "Rally"; self.set_camera("Overview")
        self.stats.update(returns=0, longest=0)

    def _make_env(self, stage, seed):
        return RallyEnv(seed=seed)

    # ------------------------------------------------------------------ episode control
    def restart(self):
        super().restart(); self.stats.update(returns=0, longest=0); self.env.points = [0, 0]

    def _reset_env(self):
        server = ("A", "B")[self.episode % 2]                  # serves alternate between the two sides
        self.server = server; self.obs, _ = self.env.reset(seed=self.base_seed + self.episode, server=server)

    def _advance(self):
        e = self.env
        acts = [(self.model.predict(e.obs(r), deterministic=True)[0] if self.model else np.zeros(4)) if e.active[r] else None
                for r in (0, 1)]
        over = e.step(acts)
        if self.k >= 14:                                         # the launcher retracts once the ball has left it
            self.d.mocap_pos[0] = [0, 0, -3]
        return 0.0, over, dict(outcome=e.outcome)

    def _decorate(self, P):
        e = self.env; P["paddle_vels"] = []
        for r in (0, 1):
            v6 = np.zeros(6); mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_GEOM, e.g_paddle[r], v6, 0)
            P["paddle_vels"].append(v6[3:].copy())
        P["controlled"] = list(e.active)
        # robot A under the legacy names, robot B added with prefix b_ in _flatten
        P["paddle"], P["paddle_normal"], P["paddle_vel"] = P["paddles"][0], P["paddle_normals"][0], P["paddle_vels"][0]
        P["q"], P["q_target"] = P["qs"][0], P["q_targets"][0]

    def _paddle_points(self, P):
        return P["paddles"]

    def _flatten(self, P):
        rowA = super()._flatten(P)
        row = {k: v for k, v in rowA.items() if not k.startswith(PER_ROBOT)}
        for k, v in rowA.items():
            if k.startswith(PER_ROBOT):
                row["a_" + k] = v
        pv = dict(P, paddle=P["paddles"][1], paddle_normal=P["paddle_normals"][1], paddle_vel=P["paddle_vels"][1],
                  q=P["qs"][1], q_target=P["q_targets"][1])
        for k, v in super()._flatten(pv).items():
            if k.startswith(PER_ROBOT):
                row["b_" + k] = v
        # legacy alias used by the live plots (the paddle that is currently relevant is drawn separately)
        row["paddle_pos_x"], row["paddle_pos_y"], row["paddle_pos_z"] = rowA["paddle_pos_x"], rowA["paddle_pos_y"], rowA["paddle_pos_z"]
        row["b_paddle_pos_x"], row["b_paddle_pos_y"], row["b_paddle_pos_z"] = (row["b_paddle_pos_x"], row["b_paddle_pos_y"], row["b_paddle_pos_z"])
        row["receiver"] = NAMES[self.env.receiver]; row["hits"] = self.env.hits; row["controlled_A"] = int(P["controlled"][0])
        row["controlled_B"] = int(P["controlled"][1])
        return row

    def _finish(self, info):
        o = info["outcome"]; e = self.env
        who = "no point (let)" if o["winner"] is None else f"point for robot {o['winner']}"
        self.result = f"{o['returns']} returns - {who}"; self.reason = o["reason"]
        self.result_ok = o["returns"] >= 3
        self.episode_metrics = dict(returns=o["returns"], winner=o["winner"] or "", reason=o["reason"], hits=o["hits"])
        st = self.stats; st["episodes"] += 1; st["contact"] += int(o["hits"] > 0); st["returned"] += int(o["returns"] >= 2)
        st["landed"] += int(o["returns"] >= 3); st["returns"] += o["returns"]; st["longest"] = max(st["longest"], o["returns"])

    def result_good(self):
        return getattr(self, "result_ok", False)

    def hud_extra(self):
        e = self.env; r = f"   -> {self.reason}" if self.done else ""
        return f"serve: robot {self.server}   returns this rally: {e.rally}   score A {e.points[0]} : {e.points[1]} B   longest {self.stats['longest']}{r}"

    def summary_line(self):
        st = self.stats; n = max(st["episodes"], 1)
        return (f"session  rallies {st['episodes']}  mean returns {st['returns'] / n:.2f}  longest {st['longest']}  "
                f">=3 returns {st['landed']}/{n}  score A {self.env.points[0]}:{self.env.points[1]} B")
