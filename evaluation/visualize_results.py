"""Training graphs from logs/training/*.csv  ->  results/*.png (reward, interception, return, performance).
python evaluation/visualize_results.py [--logs a.csv b.csv ...]
"""
import os, sys, argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environments.scene_builder import ROOT

def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]} if rows else {}

def smooth(y, w=30):
    if len(y) < 2: return y
    w = min(w, len(y)); k = np.ones(w) / w
    return np.convolve(np.pad(y, (w - 1, 0), mode="edge"), k, mode="valid")

def stage_bounds(d):
    b = []
    for s in np.unique(d["stage"]):
        t = d["timesteps"][d["stage"] == s]; b.append((int(s), t.min(), t.max()))
    return b

def shade(ax, d):
    for s, lo, hi in stage_bounds(d):
        ax.axvline(lo, color="gray", lw=0.6, ls="--"); ax.text(lo, ax.get_ylim()[1], f" S{s}", va="top", fontsize=8, color="gray")

def load_merged(names):
    """Concatenate logs in order; rows of an earlier log that overlap (in timesteps) with a later log are
    dropped (they belong to a discarded attempt, e.g. stage 4 with the first reward version)."""
    parts = [load(os.path.join(ROOT, "logs", "training", n)) for n in names]
    out = {k: [] for k in parts[0]}
    for i, p in enumerate(parts):
        keep = np.ones(len(p["timesteps"]), bool)
        if i + 1 < len(parts):
            keep = p["timesteps"] < parts[i + 1]["timesteps"].min()
        for k in out: out[k].append(p[k][keep])
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", default=["stages1-3.csv", "stage4.csv", "stage5a.csv", "stage5b.csv"])
    a = ap.parse_args()
    d = load_merged(a.logs); out = os.path.join(ROOT, "results"); os.makedirs(out, exist_ok=True)
    t = d["timesteps"]
    # 1. reward
    fig, ax = plt.subplots(figsize=(9, 4.5)); ax.plot(t, d["ep_reward"], alpha=0.2, color="C0"); ax.plot(t, smooth(d["ep_reward"], 250), color="C0", lw=2)
    ax.set_xlabel("timesteps"); ax.set_ylabel("episode reward"); ax.set_title("Training reward (reward weights change per curriculum stage)"); shade(ax, d); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "training_reward.png"), dpi=130); plt.close(fig)
    # 2. interception (+reach, contact)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, lab, c in (("reach", "paddle reached static target (stage 1)", "C4"), ("intercept", "ball intercepted", "C1"), ("contact", "paddle-ball contact", "C2")):
        ax.plot(t, smooth(d[k], 250), label=lab, color=c, lw=2)
    ax.set_ylim(-0.02, 1.02); ax.set_xlabel("timesteps"); ax.set_ylabel("success rate (moving avg, 250 episodes)"); ax.legend(loc="center right"); shade(ax, d)
    ax.set_title("Interception / contact success during training (stochastic policy)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "interception_success.png"), dpi=130); plt.close(fig)
    # 3. return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(t, smooth(d["ret"], 250), label="ball returned over net", color="C3", lw=2); ax.plot(t, smooth(d["valid"], 250), label="returned AND landed on opponent half", color="C5", lw=2)
    ax.set_ylim(-0.02, 1.02); ax.set_xlabel("timesteps"); ax.set_ylabel("success rate (moving avg, 250 episodes)"); ax.legend(); shade(ax, d)
    ax.set_title("Ball return success during training (stochastic policy)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "ball_return_success.png"), dpi=130); plt.close(fig)
    # 4. performance
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    axs[0].plot(t, smooth(d["sps"], 20)); axs[0].set_title("training throughput (env steps / s)"); axs[0].set_xlabel("timesteps")
    axs[1].plot(t, d["rss_mb"]); axs[1].set_title("process RAM (MB)"); axs[1].set_xlabel("timesteps")
    axs[2].plot(t, smooth(d["ep_sim_s"], 20)); axs[2].set_title("episode duration (simulated s)"); axs[2].set_xlabel("timesteps")
    for ax in axs: ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "training_performance.png"), dpi=130); plt.close(fig)
    print("saved graphs to", out)

if __name__ == "__main__":
    main()
