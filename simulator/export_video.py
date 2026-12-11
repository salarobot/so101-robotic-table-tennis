"""Headless video export: 3D view (left) + synchronised live plots (right) -> MP4 (+ README GIF).

python -m simulator.export_video --name demo_dashboard --episodes 6 --slow 2
Each control step (20 ms of simulated time) is one frame at 25 fps, i.e. 0.5x slow motion by default.
"""
import os, argparse
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from environments.table_tennis_env import ROOT
from simulator.session import SimSession
from simulator.plots import LivePlots, make_figure
from simulator.recorder import VideoWriter, mp4_to_gif


def export(name, episodes=6, seed=0, view="Overview", follow=False, size=(760, 900), out_dir=None, fps=25,
           hold_frames=25, gif=None, gif_seconds=10, gif_width=900, stage=5, seed_list=None, rally=False):
    out_dir = out_dir or os.path.join(ROOT, "media", "videos"); os.makedirs(out_dir, exist_ok=True)
    if rally:
        from simulator.rally_session import RallySession
        s = RallySession(seed=seed)
    else:
        s = SimSession(seed=seed, stage=stage)
    s.set_camera(view); s.follow = follow
    fig = make_figure(*size); canvas = FigureCanvasAgg(fig); lp = LivePlots(fig, s)
    path = os.path.join(out_dir, name + ".mp4"); vw = VideoWriter(path, fps=fps)
    n_ep = 0; seeds = list(seed_list) if seed_list else None
    if seeds is not None:
        s.base_seed = 0; s.episode = seeds[0] - 1; s.next_episode(); s.base_seed = 0
    W, H = size
    while n_ep < episodes:
        frame3d = lambda: s.render(W, H)
        frame2d = lambda: (lp.render(canvas), np.asarray(canvas.buffer_rgba())[:, :, :3])[1]
        if not s.done:
            s.step()
        vw.add(np.hstack([frame3d(), frame2d()]))
        if s.done:
            for _ in range(hold_frames):
                vw.add(np.hstack([frame3d(), frame2d()]))
            n_ep += 1
            if n_ep < episodes:
                if seeds is not None:
                    s.episode = seeds[n_ep] - 1
                s.next_episode()
    mp4 = vw.close()
    if gif:
        mp4_to_gif(mp4, os.path.join(out_dir, gif), width=gif_width, fps=12, start=0, duration=gif_seconds)
    print("saved", mp4, f"({vw.n} frames, {os.path.getsize(mp4) / 1e6:.1f} MB)"); return mp4


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="demo_dashboard"); ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--view", default="Overview")
    ap.add_argument("--follow", action="store_true"); ap.add_argument("--rally", action="store_true"); ap.add_argument("--seeds", type=int, nargs="+", default=None, help="explicit list of episode seeds (default: consecutive from --seed)")
    ap.add_argument("--gif", default=None); ap.add_argument("--gif-seconds", type=float, default=10)
    a = ap.parse_args()
    export(a.name, a.episodes, a.seed, a.view, a.follow, gif=a.gif, gif_seconds=a.gif_seconds, rally=a.rally, seed_list=a.seeds)

