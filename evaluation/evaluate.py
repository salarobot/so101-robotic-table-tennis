"""Deterministic (no exploration noise) evaluation of a PPO checkpoint.

python evaluation/evaluate.py --model checkpoints/final.zip --stage 5 --episodes 100 [--max-balls 5]
"""
import os, sys, json, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environments.table_tennis_env import TableTennisEnv, ROOT


def run_eval(policy_fn, stage, n_episodes=50, max_balls=1, seed=1234, config=None):
    """policy_fn(obs)->action (deterministic). Returns dict of metrics."""
    env = TableTennisEnv(stage=stage, config=config, max_balls=max_balls, seed=seed)
    R, M, steps_total = [], [], 0; t0 = time.time()
    for ep in range(n_episodes):
        o, _ = env.reset(seed=seed + ep); done = False; r_sum = 0.0
        while not done:
            o, r, te, tr, info = env.step(policy_fn(o)); r_sum += r; steps_total += 1; done = te or tr
        R.append(r_sum); M.append(info["episode_metrics"])
    wall = time.time() - t0
    mean = lambda k: float(np.mean([m[k] for m in M]))
    return dict(stage=stage, episodes=n_episodes, max_balls=max_balls,
                mean_reward=float(np.mean(R)), std_reward=float(np.std(R)),
                reach_rate=mean("reach"), intercept_rate=mean("intercept"), contact_rate=mean("contact"),
                return_rate=mean("ret"), valid_return_rate=mean("valid"), mean_rally_length=mean("rally"),
                mean_episode_steps=mean("steps"), mean_episode_sim_seconds=mean("steps") * env.ctrl_dt,
                sim_steps_per_second=steps_total / wall)


def model_policy(model):
    return lambda o: model.predict(o, deterministic=True)[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--stage", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=100); ap.add_argument("--max-balls", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from stable_baselines3 import PPO
    model = PPO.load(a.model, device="cpu")
    res = run_eval(model_policy(model), a.stage, a.episodes, a.max_balls)
    print(json.dumps(res, indent=1))
    out = a.out or os.path.join(ROOT, "results", f"eval_{os.path.basename(a.model).replace('.zip','')}_stage{a.stage}_balls{a.max_balls}.json")
    json.dump(res, open(out, "w"), indent=1); print("saved", out)
