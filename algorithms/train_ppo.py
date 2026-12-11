"""Curriculum PPO training (Stable-Baselines3, CPU, [64,64] MLP).

python algorithms/train_ppo.py [--budget 100000] [--max-budget 200000] [--stages 1 2 3 4 5]

Per stage: train `timesteps`, run a deterministic evaluation, and only advance if the stage metric
reached `promote_at` or improved by >= MIN_GAIN over the stage-start evaluation. If neither, the stage is
extended (up to 2 chunks, within the global budget); if still no measurable improvement the curriculum stops.
"""
import os, sys, time, csv, json, argparse
import psutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from environments.table_tennis_env import TableTennisEnv, load_config, ROOT
from evaluation.evaluate import run_eval, model_policy

MIN_GAIN = 0.05
CKPT = os.path.join(ROOT, "checkpoints"); LOGS = os.path.join(ROOT, "logs"); RES = os.path.join(ROOT, "results")
FIELDS = ["timesteps", "stage", "wall_s", "ep_reward", "ep_len", "reach", "intercept", "contact", "ret", "valid",
          "rally", "ep_sim_s", "sps", "rss_mb"]


class EpisodeLogger(BaseCallback):
    def __init__(self, stage, path, ckpt_every=10000):
        super().__init__(); self.stage = stage; self.path = path; self.t0 = time.time()
        self.ckpt_every = ckpt_every; self.proc = psutil.Process(); self.last_ckpt = 0
        self.last_t = time.time(); self.last_n = 0

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                m = info["episode_metrics"]; now = time.time()
                sps = (self.num_timesteps - self.last_n) / max(now - self.last_t, 1e-9)
                self.last_t, self.last_n = now, self.num_timesteps
                row = dict(timesteps=self.num_timesteps, stage=self.stage, wall_s=now - self.t0,
                           ep_reward=info["episode"]["r"], ep_len=info["episode"]["l"], reach=m["reach"],
                           intercept=m["intercept"], contact=m["contact"], ret=m["ret"], valid=m["valid"],
                           rally=m["rally"], ep_sim_s=m["steps"] * m["ctrl_dt"], sps=sps,
                           rss_mb=self.proc.memory_info().rss / 1e6)
                with open(self.path, "a", newline="") as f:
                    csv.DictWriter(f, FIELDS).writerow(row)
        if self.num_timesteps - self.last_ckpt >= self.ckpt_every:
            self.last_ckpt = self.num_timesteps
            self.model.save(os.path.join(CKPT, f"stage{self.stage}_step{self.num_timesteps}"))
        return True


def make_env(stage, cfg, seed, n_envs=1):
    fns = [(lambda i=i: Monitor(TableTennisEnv(stage=stage, config=cfg, seed=seed * 100 + i))) for i in range(n_envs)]
    if n_envs == 1:
        return DummyVecEnv(fns)
    from stable_baselines3.common.vec_env import SubprocVecEnv
    return SubprocVecEnv(fns)


def build_model(env, cfg):
    p = cfg["ppo"]
    return PPO(p["policy"], env, learning_rate=p["learning_rate"], n_steps=p["n_steps"], batch_size=p["batch_size"],
               n_epochs=p["n_epochs"], gamma=p["gamma"], gae_lambda=p["gae_lambda"], clip_range=p["clip_range"],
               ent_coef=p["ent_coef"], vf_coef=p["vf_coef"], max_grad_norm=p["max_grad_norm"],
               policy_kwargs=dict(net_arch=p["net_arch"]), device=p["device"], seed=p["seed"], verbose=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=None, help="total initial budget (splits evenly over stages)")
    ap.add_argument("--max-budget", type=int, default=200000)
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-envs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--min-chunks", type=int, default=1, help="train at least this many chunks per stage")
    ap.add_argument("--max-chunks", type=int, default=3)
    ap.add_argument("--init", default=None, help="start from this checkpoint (resume curriculum)")
    a = ap.parse_args()
    cfg = load_config()
    if a.batch_size: cfg['ppo']['batch_size'] = a.batch_size
    os.makedirs(CKPT, exist_ok=True); os.makedirs(LOGS, exist_ok=True); os.makedirs(RES, exist_ok=True)
    log_path = os.path.join(LOGS, f"train_log{a.tag}.csv")
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, FIELDS).writeheader()
    import torch
    torch.set_num_threads(1)
    print(f"GPU available: {torch.cuda.is_available()} (training on CPU by design)")
    t_start = time.time(); total = 0; model = None; summary = []
    if a.init:
        model = PPO.load(a.init, device='cpu')
    for stage in a.stages:
        sc = cfg["stages"][stage]
        chunk = sc["timesteps"] if a.budget is None else a.budget // len(a.stages)
        env = make_env(stage, cfg, seed=stage, n_envs=a.n_envs)
        if model is None:
            model = build_model(env, cfg)
        elif model.n_envs != a.n_envs:
            model.save(os.path.join(CKPT, "_tmp_resume")); model = PPO.load(os.path.join(CKPT, "_tmp_resume"), env=env, device="cpu")
        else:
            model.set_env(env)
        base = run_eval(model_policy(model), stage, a.eval_episodes)
        metric = sc["promote_metric"]; base_v = base[metric]
        print(f"\n=== STAGE {stage} ({sc['name']}) start {metric}={base_v:.2f} mean_reward={base['mean_reward']:.1f}", flush=True)
        cb = EpisodeLogger(stage, log_path); done_chunks = 0; promoted = False; ev = base; best = None
        while True:
            if total + chunk > a.max_budget:
                print("global budget exhausted"); break
            t0 = time.time()
            model.learn(chunk, callback=cb, reset_num_timesteps=False)
            total += chunk; done_chunks += 1
            ev = run_eval(model_policy(model), stage, a.eval_episodes)
            print(f"  stage {stage} +{chunk} (total {total}) {time.time()-t0:.0f}s: {metric}={ev[metric]:.2f} "
                  f"intercept={ev['intercept_rate']:.2f} contact={ev['contact_rate']:.2f} return={ev['return_rate']:.2f} "
                  f"valid={ev['valid_return_rate']:.2f} R={ev['mean_reward']:.1f}", flush=True)
            gain = ev[metric] - base_v
            score = (ev["return_rate"], ev["valid_return_rate"], ev["contact_rate"])
            if best is None or score > best:
                best = score; model.save(os.path.join(CKPT, f"stage{stage}_best{a.tag}"))
            if ev[metric] >= sc["promote_at"] or gain >= MIN_GAIN:
                promoted = True
                if done_chunks >= a.min_chunks:
                    break
            if done_chunks >= a.max_chunks:
                break
        model.save(os.path.join(CKPT, f"stage{stage}_final{a.tag}"))
        json.dump(dict(stage=stage, baseline=base, final=ev, promoted=promoted, timesteps_total=total),
                  open(os.path.join(RES, f"stage{stage}_eval{a.tag}.json"), "w"), indent=1)
        summary.append(dict(stage=stage, name=sc["name"], metric=metric, start=base_v, end=ev[metric], promoted=promoted))
        if not promoted:
            print(f"Stage {stage}: no measurable improvement -> stopping curriculum here."); break
    model.save(os.path.join(CKPT, f"final{a.tag}"))
    wall = time.time() - t_start
    json.dump(dict(total_timesteps=total, wall_seconds=wall, stages=summary), open(os.path.join(RES, f"training_summary{a.tag}.json"), "w"), indent=1)
    print(f"\nDONE total_timesteps={total} wall={wall:.0f}s  ({total/wall:.0f} steps/s incl. evals)")


if __name__ == "__main__":
    main()
