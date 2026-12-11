"""Project entry point.   python main.py <command> [options]

  simulate        interactive dashboard, ONE robot: 3D lab (left) + live 2D plots (right)  [needs a display]
  simulate-rally  interactive dashboard, TWO robots playing against each other              [needs a display]
  demo-rally      regenerate the two-robot demonstration videos in media/videos             [headless OK]
  rally-eval      evaluate two-robot rallies -> results/rally_evaluation.json
  demo-videos     regenerate the demonstration videos in media/videos                 [headless OK]
  example-data    regenerate data/examples (CSV + JSON recording of three serves)
  example-rally-data  regenerate the two-robot example recording in data/examples
  test            verification suite  (add --gui to also drive the real Tk window)
  train           curriculum PPO training (options are passed to algorithms/train_ppo.py)
  eval            deterministic evaluation of checkpoints/final_model.zip + baselines -> results/final_evaluation.json
  plots           training graphs from logs/training -> results/*.png
  export-scene    write the full MJCF of the scene to outputs/scene.xml
"""
import os, sys, json, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)


def cmd_eval():
    import numpy as np
    from stable_baselines3 import PPO
    from evaluation.evaluate import run_eval, model_policy
    sys.path.insert(0, os.path.join(ROOT, "evaluation"))
    import oracle
    from environments.table_tennis_env import TableTennisEnv
    model = PPO.load(os.path.join(ROOT, "checkpoints", "final_model.zip"), device="cpu")
    N = 100; res = {}
    res["ppo_stage5_single_ball"] = run_eval(model_policy(model), 5, N)
    res["ppo_stage5_rally_5_balls"] = run_eval(model_policy(model), 5, 50, max_balls=5)
    for st in (1, 2, 3, 4):
        res[f"ppo_stage{st}"] = run_eval(model_policy(model), st, N)
    res["baseline_passive_stage5"] = run_eval(lambda o: np.zeros(4), 5, N)
    env = TableTennisEnv(stage=5, seed=1234)
    ms = [oracle.run_episode(env, swing_lead=0.15, back=0.04, over=2.5, seed=1234 + i) for i in range(N)]
    res["baseline_scripted_ik_oracle_stage5"] = {k: float(np.mean([m[k] for m in ms])) for k in ("intercept", "contact", "ret", "valid", "rally")}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "final_evaluation.json"), "w"), indent=1)
    keys = ("mean_reward", "contact_rate", "return_rate", "valid_return_rate", "mean_rally_length", "sim_steps_per_second")
    for k, v in res.items():
        print(k, {a: round(v[a], 2) for a in keys if a in v} if "mean_reward" in v else {a: round(b, 2) for a, b in v.items()})


def cmd_example_rally_data():
    os.environ.setdefault("MUJOCO_GL", "egl")
    from simulator.rally_session import RallySession
    from simulator.recorder import DataRecorder
    s = RallySession(seed=0); rec = DataRecorder()
    rec.start(dict(source="SO-ARM101 two-robot rally", policy="checkpoints/rally_model.zip (same policy on both robots)", ctrl_dt=s.env.ctrl_dt,
                   seed=0, note="rallies 1-3 (seeds 0,1,2); columns a_* / b_* belong to robot A / robot B"))
    for _ in range(3):
        while not s.done:
            s.step(); rec.add(s.rows[-1])
        rec.add_episode(s.episode + 1, s.result, s.episode_metrics); s.next_episode()
    print("saved", rec.stop(os.path.join(ROOT, "data", "examples"), "example_rally_three_rallies"))


def cmd_example_data():
    os.environ.setdefault("MUJOCO_GL", "egl")
    from simulator.session import SimSession
    from simulator.recorder import DataRecorder
    s = SimSession(seed=0); rec = DataRecorder()
    rec.start(dict(source="SO-ARM101 table tennis simulator", policy="trained PPO (checkpoints/final_model.zip)", stage=5,
                   ctrl_dt=s.env.ctrl_dt, seed=0, note="three consecutive serves, deterministic policy"))
    for _ in range(3):
        while not s.done:
            s.step(); rec.add(s.rows[-1])
        rec.add_episode(s.episode + 1, s.result, s.episode_metrics); s.next_episode()
    print("saved", rec.stop(os.path.join(ROOT, "data", "examples"), "example_three_serves"))


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    py = sys.executable; rest = sys.argv[2:]
    run = lambda *a: subprocess.run([py, *a], check=True, cwd=ROOT)
    if c == "simulate": run("-m", "simulator.app", *rest)
    elif c == "demo-videos":
        for name, eps, seed, view, follow, gif, secs in (("demo_dashboard", 6, 0, "Overview", False, "demo_dashboard.gif", 10),
                                                         ("demo_closeup_forces", 4, 10, "Close-up", True, "demo_closeup_forces.gif", 8),
                                                         ("demo_side_tracking", 3, 20, "Side", False, "demo_side_tracking.gif", 7)):
            args = ["-m", "simulator.export_video", "--name", name, "--episodes", str(eps), "--seed", str(seed), "--view", view]
            args += (["--follow"] if follow else []) + (["--gif", gif, "--gif-seconds", str(secs)] if gif else [])
            run(*args)
    elif c == "simulate-rally": run("-m", "simulator.app", "--rally", *rest)
    elif c == "demo-rally":
        # representative: consecutive seeds, nothing selected.  selected: the longest rallies found by scanning seeds 0-299.
        best = ["143", "118", "61", "264", "260", "242"]
        for name, extra, view, gif, secs in (("demo_rally_overview", ["--episodes", "6", "--seed", "0"], "Overview", "demo_rally_overview.gif", 10),
                                             ("demo_rally_selected_side", ["--episodes", "4", "--seeds", *best[:4]], "Side", "demo_rally_selected_side.gif", 10),
                                             ("demo_rally_selected_closeup", ["--episodes", "3", "--seeds", *best[:3]], "Close-up A", "demo_rally_selected_closeup.gif", 8)):
            run("-m", "simulator.export_video", "--rally", "--name", name, *extra, "--view", view, "--gif", gif, "--gif-seconds", str(secs))
    elif c == "rally-eval":
        run(os.path.join("evaluation", "rally_eval.py"), "--rallies", "400", "--seed", "900000", "--out", os.path.join("results", "rally_evaluation.json"), *rest)
    elif c == "example-data": cmd_example_data()
    elif c == "example-rally-data": cmd_example_rally_data()
    elif c == "test": run(os.path.join("evaluation", "sanity_tests.py"), *rest)
    elif c == "train": run(os.path.join("algorithms", "train_ppo.py"), *rest)
    elif c == "eval": cmd_eval()
    elif c == "plots": run(os.path.join("evaluation", "visualize_results.py"), *rest)
    elif c == "export-scene":
        from environments.scene_builder import export_scene_xml
        print("saved", export_scene_xml(os.path.join(ROOT, "outputs", "scene.xml")))
    else:
        print(__doc__)
