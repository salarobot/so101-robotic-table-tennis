"""Play two-robot rallies with a policy and record every return ball that landed legally on the other half.

python evaluation/collect_rally_samples.py --model checkpoints/final_model.zip --rallies 600 [--append]
Each sample = ball position / velocity one control step after the hit, in the frame of the robot that has to receive it.
They become the serves of curriculum stage 6 (see config/ppo_config.yaml), so the policy trains on the balls the other
robot really plays instead of a hand-made launcher distribution.
"""
import os, sys, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import multiprocessing as mp
from environments.table_tennis_env import ROOT

OUT = os.path.join(ROOT, "data", "rally_samples.npz")


def _work(args):
    model_path, seeds = args
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from environments.rally_env import RallyEnv
    pol = PPO.load(model_path, device="cpu"); env = RallyEnv(seed=0)
    pos, vel, stats = [], [], []
    for sd in seeds:
        env.reset(seed=sd, server=("A", "B")[sd % 2]); pending = None; nh = 0
        while not env.over:
            acts = [pol.predict(env.obs(r), deterministic=True)[0] if env.active[r] else None for r in (0, 1)]
            h0 = env.hits; env.step(acts)
            if pending is not None and pending[0] == "wait":                  # one control step after the hit
                b, v = env._ball(); pending = ("have", env.L(b, env.receiver), env.L(v, env.receiver), env.hits)
            if env.hits > h0:
                pending = ("wait",)
            if pending is not None and pending[0] == "have" and env.landed and env.hits == pending[3]:
                pos.append(pending[1]); vel.append(pending[2]); pending = None
        stats.append(env.outcome["returns"])
    return np.array(pos).reshape(-1, 3), np.array(vel).reshape(-1, 3), stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default=os.path.join(ROOT, "checkpoints", "rally_model.zip"))
    ap.add_argument("--rallies", type=int, default=600); ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--procs", type=int, default=6); ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    chunks = [(a.model, list(range(a.seed + i, a.seed + a.rallies, a.procs))) for i in range(a.procs)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(_work, chunks))
    pos = np.concatenate([r[0] for r in res]); vel = np.concatenate([r[1] for r in res]); st = np.concatenate([r[2] for r in res])
    if a.append and os.path.exists(OUT):
        z = np.load(OUT); pos = np.concatenate([z["pos"], pos]); vel = np.concatenate([z["vel"], vel])
    os.makedirs(os.path.dirname(OUT), exist_ok=True); np.savez(OUT, pos=pos, vel=vel)
    print(f"rallies {len(st)}  mean returns {st.mean():.2f}  P(>=3) {np.mean(st >= 3):.2f}  -> {len(pos)} samples saved to {OUT}")
    print("sample vy std %.2f  vx mean %.2f" % (vel[:, 1].std(), vel[:, 0].mean()))
