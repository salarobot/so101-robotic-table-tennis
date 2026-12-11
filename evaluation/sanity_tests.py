"""Verification suite.  python evaluation/sanity_tests.py [--gui]

 1 physics        restitution, free fall, net blocks the ball
 2 robot          joint limits / tracking / paddle pose
 3 collision      ball-paddle contact + rebound
 4 launcher       serve geometry per stage
 5 forces         contact-force probe: resting ball N=mg, sum(F)=m*a over whole rallies, energy sanity
 6 tracking       2D plot data == 3D simulation state; ball projected into the rendered 3D image matches the 2D data
 7 plots          every live plot updates while the simulation runs
 8 recording      CSV/JSON export + MP4 export (synchronised 3D + 2D)
 9 rally          two-robot rally: symmetry, observation mirroring, rules, forces, session/plots/recording/video
10 gui (--gui)    drives the real Tk application (single and two-robot): play/pause/step/reset/restart/record/screenshot
"""
import os, sys, json, glob, shutil, tempfile
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environments import ball_physics as bp
from environments.scene_builder import build_model
from environments.table_tennis_env import TableTennisEnv, ROOT

OUT = {}


def test_physics():
    m = build_model(); d = mujoco.MjData(m)
    j = m.joint("ball_free"); a, va = j.qposadr[0], j.dofadr[0]; res = {}
    for h in (0.05, 0.15, 0.30):
        mujoco.mj_resetData(m, d); d.qpos[a:a + 3] = [-0.5, 0.3, bp.TABLE_TOP + bp.BALL_RADIUS + h]; d.qpos[a + 3] = 1
        vs = []
        for _ in range(900):
            mujoco.mj_step(m, d); vs.append(d.qvel[va + 2])
        vs = np.array(vs); i = np.argmax((vs[1:] > 0) & (vs[:-1] < 0)) + 1
        res[f"e_drop_{h}"] = float(vs[i:i + 30].max() / -vs[i - 3:i].min())
    mujoco.mj_resetData(m, d); d.qpos[a:a + 3] = [0.5, 0.5, 2.0]; d.qpos[a + 3] = 1
    for _ in range(200): mujoco.mj_step(m, d)
    res["freefall_vz_at_0.2s"] = float(d.qvel[va + 2]); res["expected"] = -9.81 * 0.2
    mujoco.mj_resetData(m, d); d.qpos[a:a + 3] = [-0.3, 0, bp.TABLE_TOP + 0.08]; d.qpos[a + 3] = 1; d.qvel[va] = 3.0
    for _ in range(800): mujoco.mj_step(m, d)
    res["net_blocks_ball"] = bool(d.qpos[a] < 0.0)
    res["ball_mass"] = float(m.body_mass[m.body("ball").id])
    OUT["physics"] = res; print("physics", res)
    assert all(abs(res[f"e_drop_{h}"] - 0.9) < 0.06 for h in (0.05, 0.15, 0.3)) and res["net_blocks_ball"] and abs(res["ball_mass"] - 0.0027) < 1e-9


def test_robot_movement():
    env = TableTennisEnv(stage=1, seed=0); env.reset(); d = env.data; res = {}
    for k, name in enumerate(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]):
        env.reset()
        for _ in range(125):
            a = np.zeros(4); a[k] = 1.0; env.step(a)
        res[name] = bool(env.q_lo[k] - 1e-6 <= d.qpos[env.jq[k]] <= env.q_hi[k] + 0.05)
    env.reset(); p0, n0 = env._paddle(); res["home_paddle_rel_base"] = (p0 - env.base_pos).round(3).tolist(); res["home_normal"] = n0.round(2).tolist()
    OUT["robot_movement"] = res; print("robot", res)
    assert all(v for v in res.values() if isinstance(v, bool))


def test_ball_collision():
    env = TableTennisEnv(stage=2, seed=0); env.reset(); env.model.opt.gravity[:] = 0
    p, n = env._paddle(); env._ball_geom_collide(True); env._set_ball(p + n * 0.3, -n * 2.0)
    contacted = False; vout = None
    for _ in range(30):
        env.step(np.zeros(4))
        if env.b["contact"]:
            contacted = True; vout = env._ball()[1]; break
    env.model.opt.gravity[:] = [0, 0, -bp.GRAVITY]
    res = dict(contact_detected=contacted, rebound_along_normal=None if vout is None else float(vout @ n))
    OUT["ball_collision"] = res; print("collision", res)
    assert contacted and res["rebound_along_normal"] > 0.5


def test_launcher():
    res = {}
    for s in (2, 3, 4, 5):
        env = TableTennisEnv(stage=s, seed=1); heights = []; clears = 0; N = 40
        for i in range(N):
            env.reset(); bpos, bvel = env._ball(); icp, t, nb, _ = bp.predict_intercept(bpos, bvel, env.plane_x)
            heights.append(icp[2] - bp.TABLE_TOP); tn = (0 - bpos[0]) / bvel[0]
            clears += (bpos[2] + bvel[2] * tn - 4.905 * tn * tn) > bp.TABLE_TOP + bp.NET_HEIGHT + 0.02
        res[f"stage{s}"] = dict(icp_height=[round(min(heights), 3), round(max(heights), 3)], net_clear=f"{clears}/{N}")
    OUT["launcher"] = res; print("launcher", res)
    assert all(v["net_clear"] == "40/40" for v in res.values())


def test_forces():
    env = TableTennisEnv(stage=2, seed=0); env.probe_on = True; env.reset(seed=0); env.ecfg["air_drag"] = False
    env._set_ball(np.array([0.2, 0.3, bp.TABLE_TOP + bp.BALL_RADIUS + 0.0005]), np.zeros(3))
    for _ in range(40): env.step(np.zeros(4))
    P = env.probe_state(); mg = bp.BALL_MASS * 9.81
    res = dict(resting_normal_over_mg=float(P["F"]["normal"][2] / mg))
    from simulator.session import SimSession
    s = SimSession(seed=0); resid = []; sums = []
    for ep in range(6):
        while not s.done:
            s.step(); resid.append(s.last["F"]["sum"] - s.last["F"]["net"]); sums.append(np.linalg.norm(s.last["F"]["net"]))
        s.next_episode()
    res["max_residual_N"] = float(np.max(np.linalg.norm(resid, axis=1))); res["max_net_force_N"] = float(max(sums))
    # energy: between contacts total mechanical energy only decreases (drag) -> check free-flight segment drift is small
    s.restart(); worst = 0.0
    for ep in range(4):
        prev = None
        while not s.done:
            s.step(); c = s.last["contact"]
            if any(c.values()): prev = None; continue          # contacts legitimately change the energy
            if prev is not None: worst = max(worst, s.last["energy"] - prev)   # free flight: only drag may remove energy
            prev = s.last["energy"]
        s.next_episode()
    res["max_energy_gain_in_free_flight_J"] = float(worst)
    OUT["forces"] = res; print("forces", res)
    assert abs(res["resting_normal_over_mg"] - 1) < 0.1 and res["max_residual_N"] < 1e-6 and res["max_energy_gain_in_free_flight_J"] < 2e-6


def test_tracking_matches_3d():
    from simulator.session import SimSession
    from simulator.plots import LivePlots, make_figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    s = SimSession(seed=1); fig = make_figure(760, 900); cv = FigureCanvasAgg(fig); lp = LivePlots(fig, s)
    for k in ("trail", "predict", "intercept", "velocity", "forces", "contacts", "hud"): s.show[k] = False
    bid = s.env.ball_body; errs = []; pix = []
    W, H = 800, 600
    for i in range(45):
        s.step(); lp.render(cv)
        mujoco.mj_kinematics(s.m, s.d); truth = s.d.xpos[bid].copy()   # MuJoCo body position (independent of the telemetry path)
        errs.append(np.linalg.norm(truth - np.array([s.cols[f"ball_pos_{a}"][-1] for a in "xyz"])))
        if i >= 14 and i % 5 == 4:                               # project into the rendered 3D image and look for the orange ball
            s.render(W, H); sc = s._get_renderer(W, H).scene; cam = sc.camera[0]; cpos = (np.array(sc.camera[0].pos) + np.array(sc.camera[1].pos)) / 2  # mono view = mid-point of the stereo pair
            fwd = np.array(cam.forward); up = np.array(cam.up); right = np.cross(fwd, up); ray = truth - cpos
            z = ray @ fwd; x = ray @ right / z; y = ray @ up / z
            half_h = cam.frustum_top / cam.frustum_near; half_w = half_h * W / H
            u = W / 2 + x / half_w * W / 2; v = H / 2 - y / half_h * H / 2
            r_ = s._get_renderer(W, H); r_.update_scene(s.d, camera=s.cam); r_.enable_segmentation_rendering(); seg = r_.render(); r_.disable_segmentation_rendering()
            ys, xs = np.nonzero((seg[:, :, 0] == s.env.g_ball) & (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM))   # exact pixels of the ball geom
            if len(xs):
                pix.append(float(np.hypot(xs.mean() - u, ys.mean() - v)))
    top = np.column_stack(lp.l_top.get_data()); side = np.column_stack(lp.l_side.get_data())
    c = s.cols
    res = dict(max_telemetry_vs_mujoco_m=float(max(errs)),
               plot_top_view_matches=bool(np.allclose(top, np.column_stack([c["ball_pos_x"], c["ball_pos_y"]]))),
               plot_side_view_matches=bool(np.allclose(side, np.column_stack([c["ball_pos_x"], c["ball_pos_z"]]))),
               image_samples=len(pix), max_projection_pixel_error=float(max(pix)) if pix else None)
    OUT["tracking"] = res; print("tracking", res)
    assert res["max_telemetry_vs_mujoco_m"] < 1e-9 and res["plot_top_view_matches"] and res["plot_side_view_matches"]
    assert len(pix) >= 4 and max(pix) < 2.5, "ball in the 3D image is not where the 2D tracking says it is"


def test_plots_update():
    from simulator.session import SimSession
    from simulator.plots import LivePlots, make_figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    s = SimSession(seed=2); fig = make_figure(760, 900); cv = FigureCanvasAgg(fig); lp = LivePlots(fig, s)
    for i in range(25): s.step(); lp.render(cv)
    n0 = {k: len(l.get_xdata()) for k, l in lp.lines.items()}
    for i in range(10): s.step(); lp.render(cv)
    n1 = {k: len(l.get_xdata()) for k, l in lp.lines.items()}
    grew = all(n1[k] == n0[k] + 10 for k in n0)
    nonempty = {k: bool(np.ptp(l.get_ydata()) > 0) for k, l in lp.lines.items() if k not in ("ball_pos_y",)}
    res = dict(n_series=len(n0), all_series_grow=grew, top_path_points=len(lp.l_top.get_xdata()), side_path_points=len(lp.l_side.get_xdata()),
               text_updated="Episode" in lp.text.get_text(), series_with_variation=sum(nonempty.values()))
    OUT["plots"] = res; print("plots", res)
    assert grew and res["text_updated"]


def test_recording_and_video():
    from simulator.session import SimSession
    from simulator.plots import LivePlots, make_figure
    from simulator.recorder import DataRecorder, VideoWriter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    tmp = tempfile.mkdtemp(); s = SimSession(seed=3); rec = DataRecorder(); rec.start(dict(test=True))
    fig = make_figure(760, 900); cv = FigureCanvasAgg(fig); lp = LivePlots(fig, s)
    vw = VideoWriter(os.path.join(tmp, "t.mp4"), fps=25); import time
    t0 = time.perf_counter()
    for _ in range(3000):
        s.step(); rec.add(s.rows[-1])
        if s.done: rec.add_episode(s.episode + 1, s.result, s.episode_metrics); break
    t_rec = time.perf_counter() - t0
    csv_path = rec.stop(tmp, "rec")
    import csv as _csv
    rows = list(_csv.DictReader(open(csv_path))); meta = json.load(open(csv_path.replace(".csv", ".json")))
    s.reset_same()
    for i in range(30):
        s.step(); lp.render(cv); vw.add(np.hstack([s.render(760, 900), np.asarray(cv.buffer_rgba())[:, :, :3]]))
    mp4 = vw.close()
    probe = os.popen(f"ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames -of csv=p=0 '{mp4}'").read().strip()
    res = dict(csv_rows=len(rows), csv_columns=len(rows[0]), json_columns=len(meta["columns"]), json_episodes=len(meta["episodes"]),
               record_overhead_note=f"{t_rec / max(len(rows), 1) * 1000:.2f} ms/step incl. sim", mp4_bytes=os.path.getsize(mp4), ffprobe=probe)
    OUT["recording"] = res; print("recording", res); shutil.rmtree(tmp)
    assert len(rows) > 20 and res["mp4_bytes"] > 10000 and probe.startswith("1520,900")


def test_gui():
    import time, tkinter as tk
    from simulator.app import App
    root = tk.Tk(); app = App(root, seed=0); res = {}
    def spin(sec):
        t = time.time()
        while time.time() - t < sec: root.update()
    spin(2.0); t1 = app.session.last["t_ep"] if app.session.last else 0; res["runs"] = t1 > 0.1
    app.toggle(); spin(0.3); a = app.session.k; spin(0.5); res["pause"] = (app.session.k == a); app.toggle()
    app.step_once(); k = app.session.k; app.step_once(); res["step"] = app.session.k == k + 1
    app.reset(); res["reset"] = app.session.k == 0; app.next_serve(); res["next"] = app.session.k == 0
    app.toggle(); spin(0.2); app.restart(); res["restart"] = app.session.episode == 0 and app.session.stats["episodes"] == 0
    app.speed_cb.set("1x"); app.speed = 1.0; app.cam_cb.set("Close-up"); app.session.set_camera("Close-up"); az0 = app.session.cam.azimuth
    app._press(type("E", (), dict(x=10, y=10)), "rotate"); app._drag(type("E", (), dict(x=60, y=30))); res["mouse_rotate"] = app.session.cam.azimuth != az0
    d0 = app.session.cam.distance; app.session.mouse("zoom", 0, -30, app.W, app.H3); res["mouse_zoom"] = app.session.cam.distance != d0
    app.session.set_camera("Overview"); app.playing = True
    app.toggle_data(); spin(3.0); rows0 = len(app.data_rec.rows); app.toggle_data(); res["data_rows"] = rows0
    files = sorted(glob.glob(os.path.join(ROOT, "outputs", "recordings", "*.csv"))); res["data_file"] = bool(files)
    app.toggle_video(); spin(2.0); app.toggle_video(); vids = sorted(glob.glob(os.path.join(ROOT, "outputs", "videos", "*.mp4"))); res["video_file"] = bool(vids)
    app.screenshot(); res["screenshot"] = bool(glob.glob(os.path.join(ROOT, "outputs", "screenshots", "*.png")))
    app.close()
    OUT["gui"] = res; print("gui", res)
    assert all(bool(v) for v in res.values())


def test_rally_two_robots():
    """Two-robot rally: symmetry, observation mirroring, rules, force bookkeeping with two paddles, session + recording."""
    from environments.rally_env import RallyEnv
    res = {}; env = RallyEnv(seed=0); env.reset(seed=1, server="A"); d = env.data
    # 1. geometry: robot B is robot A rotated by 180 degrees about the table centre
    pa, na = env._paddle(0); pb, nb = env._paddle(1)
    res["paddle_mirror_err_m"] = float(np.abs(pb - pa * [-1, -1, 1]).max()); res["normal_mirror_err"] = float(np.abs(nb - na * [-1, -1, 1]).max())
    assert res["paddle_mirror_err_m"] < 0.01 and res["normal_mirror_err"] < 0.05, res
    # 2. observation mirroring: robot B seeing the mirrored situation gets exactly the observation robot A gets
    q = env.home_q.copy()
    for r in (0, 1):
        d.qpos[env.jq[r]] = q; env.target_q[r] = q.copy(); d.ctrl[env.act[r]] = q
    mujoco.mj_forward(env.model, d); pos = np.array([0.3, 0.1, 0.95]); vel = np.array([1.2, -0.3, 0.4])
    env.hit_done = [False, False]; env.recv_bounced = False
    env.receiver = 0; env._set_ball(pos, vel); env._predict(); oA = env.obs(0)
    env.receiver = 1; env._set_ball(pos * [-1, -1, 1], vel * [-1, -1, 1]); env._predict(); oB = env.obs(1)
    res["obs_mirror_max_diff"] = float(np.abs(oA - oB).max()); assert res["obs_mirror_max_diff"] < 2e-3, res
    # 3. rules (synthetic contact events fed to the referee)
    def fresh(server="B"):   # server B -> the launcher serves towards robot A
        e = RallyEnv(seed=0); e.reset(seed=3, server=server); return e
    ev = lambda **k: {**dict(table=[], hit=[], net=False, floor=False), **k}
    e = fresh(); e._judge(ev(table=[0])); e._judge(ev(hit=[0]))
    res["rule_serve_return"] = (e.rally == 1 and e.receiver == 1 and not e.over); assert res["rule_serve_return"]
    e._judge(ev(table=[1])); e._judge(ev(hit=[1]))
    res["rule_rally_continues"] = (e.rally == 2 and e.receiver == 0 and not e.over); assert res["rule_rally_continues"]
    e = fresh(); e._judge(ev(hit=[0])); res["rule_volley_is_fault"] = (e.over and e.outcome["winner"] == "B"); assert res["rule_volley_is_fault"]
    e = fresh(); e._judge(ev(table=[0])); e._judge(ev(hit=[0])); e._judge(ev(net=True))
    res["rule_net_fault"] = (e.over and e.outcome["winner"] == "B"); assert res["rule_net_fault"]
    e = fresh(); e._judge(ev(table=[0])); e._judge(ev(hit=[0])); e._judge(ev(table=[0]))
    res["rule_own_half_fault"] = (e.over and e.outcome["winner"] == "B"); assert res["rule_own_half_fault"]
    e = fresh(); e._judge(ev(table=[0])); e._judge(ev(hit=[0])); e._judge(ev(table=[1])); e._judge(ev(floor=True))
    res["rule_miss_loses_point"] = (e.over and e.outcome["winner"] == "A" and e.points == [1, 0]); assert res["rule_miss_loses_point"]
    e = fresh(); e._judge(ev(table=[0])); e._judge(ev(table=[0]))
    res["rule_double_bounce"] = (e.over and e.outcome["winner"] == "B"); assert res["rule_double_bounce"]
    # 4. forces: Gravity+drag+normal+friction == m*a on every step of rallies, with both paddles
    from stable_baselines3 import PPO
    pol = PPO.load(os.path.join(ROOT, "checkpoints", "final_model.zip"), device="cpu")
    env = RallyEnv(seed=0); env.probe_on = True; resid = []; paddle_hits = set(); steps = 0
    for sd in range(6):
        env.reset(seed=100 + sd, server=("A", "B")[sd % 2]); env.contact_events.clear(); env._prev_ct = set()
        while not env.over:
            env.step([pol.predict(env.obs(r), deterministic=True)[0] if env.active[r] else None for r in (0, 1)])
            P = env.probe_state(); resid.append(float(np.linalg.norm(P["F"]["sum"] - P["F"]["net"]))); steps += 1
            if P["contact"]["paddle"]: paddle_hits.add(env.last_hitter)
            env.contact_events.clear()
    res["force_residual_max_N"] = max(resid); res["rally_steps"] = steps; res["both_paddles_hit_ball"] = sorted(int(x) for x in paddle_hits if x is not None)
    assert res["force_residual_max_N"] < 1e-9 and res["both_paddles_hit_ball"] == [0, 1], res
    # 5. dashboard session in rally mode: telemetry columns, plots, recording, video
    from simulator.rally_session import RallySession
    from simulator.plots import LivePlots, make_figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from simulator.recorder import DataRecorder, VideoWriter
    s = RallySession(seed=4); fig = make_figure(760, 900); cv = FigureCanvasAgg(fig); lp = LivePlots(fig, s); rec = DataRecorder()
    tmp = tempfile.mkdtemp(); rec.start(dict(test="rally")); vw = VideoWriter(os.path.join(tmp, "rally.mp4"), fps=25); n = 0
    while not s.done and n < 400:
        s.step(); rec.add(s.rows[-1]); n += 1
        if n % 8 == 0:
            lp.render(cv); vw.add(np.hstack([s.render(760, 900), np.asarray(cv.buffer_rgba())[:, :, :3]]))
    rec.add_episode(1, s.result, s.episode_metrics); csv = rec.stop(tmp, "rally_test"); mp4 = vw.close()
    cols = list(s.rows[-1]); res["columns"] = len(cols)
    need = ["a_paddle_pos_x", "b_paddle_pos_x", "a_joint1_q", "b_joint1_q", "b_predicted_intercept_x", "receiver", "hits", "F_gravity_z"]
    assert all(c in cols for c in need), [c for c in need if c not in cols]
    lp.update(); res["video_bytes"] = os.path.getsize(mp4); res["csv_bytes"] = os.path.getsize(csv)
    res["b_paddle_path_plotted"] = len(lp.l_top_pad2.get_xdata()) == n; res["result_text"] = s.result
    assert res["b_paddle_path_plotted"] and res["video_bytes"] > 10000, res
    shutil.rmtree(tmp); OUT["rally"] = res; print("rally", res)


def test_gui_rally():
    import time, tkinter as tk
    from simulator.app import App
    root = tk.Tk(); app = App(root, seed=0, rally=True); res = {}
    def spin(sec):
        t = time.time()
        while time.time() - t < sec: root.update()
    spin(2.0); res["runs"] = app.session.k > 3 and app.session.last["t_ep"] > 0.1
    app.session.set_camera("Close-up B"); app.next_serve(); app.session.set_camera("Overview")
    app.toggle_data(); spin(3.0); res["data_rows"] = len(app.data_rec.rows); app.toggle_data()
    app.toggle_video(); spin(1.5); app.toggle_video()
    app.screenshot(); app.close(); OUT["gui_rally"] = res; print("gui_rally", res)
    assert res["runs"] and res["data_rows"] > 20


if __name__ == "__main__":
    tests = [test_physics, test_robot_movement, test_ball_collision, test_launcher, test_forces, test_tracking_matches_3d, test_plots_update, test_recording_and_video, test_rally_two_robots]
    if "--gui" in sys.argv: tests += [test_gui, test_gui_rally]
    for f in tests:
        print(f"--- {f.__name__}"); f()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(OUT, open(os.path.join(ROOT, "results", "sanity_tests.json"), "w"), indent=1, default=float)
    print("ALL TESTS PASSED")
