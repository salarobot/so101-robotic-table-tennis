"""Scripted (non-learning) baseline: IK to the predicted interception point + swing.
Shows the task is physically solvable with this arm and gives a reference for PPO.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from environments.table_tennis_env import TableTennisEnv


def pose_err(env, q, p_t, n_t, wn):
    p = env._fk_paddle_for(q)
    d2 = env._scratch
    n = d2.geom_xmat[env.g_paddle].reshape(3, 3)[:, 2]
    return np.r_[p - p_t, wn * (n - n_t)]


def ik(env, p_t, n_t, q0, wn=0.5, iters=40):
    q = q0.copy(); lam = 1e-3
    for _ in range(iters):
        e = pose_err(env, q, p_t, n_t, wn)
        J = np.zeros((6, 4))
        for k in range(4):
            dq = np.zeros(4); dq[k] = 1e-4
            J[:, k] = (pose_err(env, q + dq, p_t, n_t, wn) - e) / 1e-4
        step = -np.linalg.solve(J.T @ J + lam * np.eye(4), J.T @ e)
        q = np.clip(q + np.clip(step, -0.3, 0.3), env.q_lo, env.q_hi)
        if np.linalg.norm(e[:3]) < 2e-3 and np.linalg.norm(e[3:]) < 0.02:
            break
    return q


def ik_multi(env, p_t, n_t, seeds, wn=0.5):
    best = None
    for q0 in seeds:
        q = ik(env, p_t, n_t, np.array(q0, float), wn, iters=60)
        e = pose_err(env, q, p_t, n_t, 1.0)
        sc = 5 * np.linalg.norm(e[:3]) + np.linalg.norm(e[3:])
        if best is None or sc < best[0]:
            best = (sc, q)
    return best[1]


def run_episode(env, swing_lead=0.10, back=0.06, wn=0.5, over=1.0, seed=None):
    env.reset(seed=seed)
    seeds0 = [env.home_q, [0, 0, 1.0, -0.5], [0, -0.3, 1.3, -1.2], [0, 0.2, 1.1, -1.0]]
    q_hit = q_back = None
    for t in range(env.max_steps):
        if env.b["contact"] and q_hit is not None:
            tgt = env.target_q
        else:
            if env.t_icp > 0.0 or q_hit is None:       # plan until the ball reaches the plane
                icp, n_des = env.icp.copy(), env.n_des.copy()
                seeds = seeds0 if q_hit is None else [q_hit] + seeds0[:2]
                q_hit = ik_multi(env, icp, n_des, seeds, wn)
                q_back = ik_multi(env, icp - n_des * back, n_des, [q_hit] + seeds0[:1], wn)
            tgt = q_back if env.t_icp > swing_lead else np.clip(q_hit + over * (q_hit - q_back), env.q_lo, env.q_hi)
        a = np.clip((tgt - env.target_q) / env.max_dq, -1, 1)
        o, r, te, tr, info = env.step(a)
        if te or tr:
            return info["episode_metrics"]
    return env._episode_metrics()


if __name__ == "__main__":
    stage = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    env = TableTennisEnv(stage=stage, seed=0)
    ms = [run_episode(env, seed=i) for i in range(n)]
    for k in ("intercept", "contact", "ret", "valid"):
        print(k, np.mean([m[k] for m in ms]))
