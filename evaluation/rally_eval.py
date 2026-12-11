"""Evaluate two-robot rallies (deterministic policy on both sides, no exploration noise).

python evaluation/rally_eval.py --model checkpoints/final_model.zip --rallies 200
A rally ends at the first fault; `returns` = number of legal paddle hits (the returned serve counts as the first).
"""
import os, sys, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import multiprocessing as mp
from environments.table_tennis_env import ROOT


def _work(args):
    model_path, seeds = args
    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from environments.rally_env import RallyEnv
    pol = PPO.load(model_path, device="cpu"); env = RallyEnv(seed=0); out = []
    for sd in seeds:
        env.reset(seed=sd, server=("A", "B")[sd % 2])
        while not env.over:
            env.step([pol.predict(env.obs(r), deterministic=True)[0] if env.active[r] else None for r in (0, 1)])
        out.append((env.outcome["returns"], env.outcome["reason"].split(" ", 2)[-1], env.steps * env.ctrl_dt))
    return out


def rally_eval(model_path, rallies=200, seed=777000, procs=6):
    seeds = list(range(seed, seed + rallies))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn")) as ex:
        res = [x for chunk in ex.map(_work, [(model_path, seeds[i::procs]) for i in range(procs)]) for x in chunk]
    r = np.array([x[0] for x in res]); reasons = {}
    for x in res: reasons[x[1]] = reasons.get(x[1], 0) + 1
    return dict(model=os.path.basename(model_path), rallies=rallies, mean_returns=float(r.mean()), median_returns=float(np.median(r)),
                longest=int(r.max()), p_at_least_2=float(np.mean(r >= 2)), p_at_least_3=float(np.mean(r >= 3)), p_at_least_5=float(np.mean(r >= 5)),
                histogram={int(k): int(v) for k, v in zip(*np.unique(r, return_counts=True))}, end_reasons=reasons,
                mean_rally_seconds=float(np.mean([x[2] for x in res])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default=os.path.join(ROOT, "checkpoints", "rally_model.zip"))
    ap.add_argument("--rallies", type=int, default=200); ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=777000); ap.add_argument("--compare", nargs="+", help="short table for several checkpoints")
    a = ap.parse_args()
    if a.compare:
        for m in a.compare:
            r = rally_eval(m, a.rallies, a.seed)
            print(f"{r['model']:<28s} mean returns {r['mean_returns']:.2f}  >=2: {r['p_at_least_2']:.2f}  >=3: {r['p_at_least_3']:.3f}  >=5: {r['p_at_least_5']:.3f}  longest {r['longest']}", flush=True)
        sys.exit(0)
    res = rally_eval(a.model, a.rallies, a.seed); print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
