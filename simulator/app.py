"""Interactive simulator: 3D lab view (left) + live 2D plots (right).

python main.py simulate            # or: python -m simulator.app
Mouse on the 3D view: left-drag rotate, right-drag pan, wheel zoom.  Keys: Space play/pause, S step, R reset, N next serve.
"""
import os, time, argparse
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from environments.table_tennis_env import ROOT
from simulator.session import SimSession
from simulator.plots import LivePlots, make_figure
from simulator.recorder import DataRecorder, VideoWriter, OUT

SPEEDS = {"0.1x": 0.1, "0.25x": 0.25, "0.5x": 0.5, "1x": 1.0, "2x": 2.0}


class App:
    def __init__(self, root, stage=5, seed=0, policy="trained", rally=False):
        self.root = root; root.title("SO-ARM101 Table-Tennis Robotics Lab - PPO policy")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        self.W = int(min(800, (sw - 30) // 2)); self.Hfig = int(min(940, sh - 100)); self.H3 = self.Hfig - 118
        if rally:
            from simulator.rally_session import RallySession
            self.session = RallySession(seed=seed, policy=policy); root.title("SO-ARM101 two-robot table-tennis rally - PPO policy on both sides")
        else:
            self.session = SimSession(seed=seed, stage=stage, policy=policy)
        self.data_rec = DataRecorder(); self.video = None; self.video_frames = 0
        self.playing = True; self.auto = tk.BooleanVar(value=True); self.speed = 0.5
        self.budget = 0.0; self.last_wall = time.perf_counter(); self.last_plot = 0.0; self.end_wait = 0
        self._build(); self._bind()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.tick()

    # ------------------------------------------------------------------ UI
    def _build(self):
        r = self.root; r.configure(bg="#fafafa")
        left = tk.Frame(r, bg="#202225"); left.grid(row=0, column=0, sticky="n")
        right = tk.Frame(r, bg="#fafafa"); right.grid(row=0, column=1, sticky="n")
        self.view_lbl = tk.Label(left, bg="black", width=self.W, height=self.H3, bd=0); self.view_lbl.pack()
        bar = tk.Frame(left, bg="#202225"); bar.pack(fill="x", padx=6, pady=3)
        mk = lambda txt, cmd, w=7, parent=None: tk.Button(parent or bar, text=txt, command=cmd, width=w)
        self.btn_play = mk("Pause", self.toggle); self.btn_play.pack(side="left", padx=2)
        mk("Step", self.step_once, 5).pack(side="left", padx=2)
        mk("Reset", self.reset, 6).pack(side="left", padx=2)
        mk("Restart", self.restart, 7).pack(side="left", padx=2)
        mk("Next serve", self.next_serve, 10).pack(side="left", padx=2)
        tk.Label(bar, text="speed", fg="white", bg="#202225").pack(side="left", padx=(10, 2))
        self.speed_cb = ttk.Combobox(bar, values=list(SPEEDS), width=5, state="readonly"); self.speed_cb.set("0.5x"); self.speed_cb.pack(side="left")
        self.speed_cb.bind("<<ComboboxSelected>>", lambda e: setattr(self, "speed", SPEEDS[self.speed_cb.get()]))
        tk.Checkbutton(bar, text="auto-serve", variable=self.auto, fg="white", bg="#202225", selectcolor="#202225", activebackground="#202225").pack(side="left", padx=6)
        bar2 = tk.Frame(left, bg="#202225"); bar2.pack(fill="x", padx=6, pady=2)
        tk.Label(bar2, text="view", fg="white", bg="#202225").pack(side="left")
        self.cam_cb = ttk.Combobox(bar2, values=list(self.session.presets), width=14, state="readonly"); self.cam_cb.set("Overview"); self.cam_cb.pack(side="left", padx=3)
        self.cam_cb.bind("<<ComboboxSelected>>", lambda e: self.session.set_camera(self.cam_cb.get()))
        self.follow = tk.BooleanVar(value=False)
        tk.Checkbutton(bar2, text="follow ball", variable=self.follow, command=lambda: setattr(self.session, "follow", self.follow.get()), fg="white", bg="#202225", selectcolor="#202225", activebackground="#202225").pack(side="left", padx=4)
        self.flags = {}
        for key, lab in (("forces", "forces"), ("velocity", "velocity"), ("trail", "trail"), ("predict", "prediction"), ("contacts", "contact fx"), ("intercept", "target")):
            v = tk.BooleanVar(value=True); self.flags[key] = v
            tk.Checkbutton(bar2, text=lab, variable=v, command=lambda k=key, v=v: self.session.show.__setitem__(k, v.get()), fg="white", bg="#202225", selectcolor="#202225", activebackground="#202225").pack(side="left", padx=2)
        bar3 = tk.Frame(left, bg="#202225"); bar3.pack(fill="x", padx=6, pady=3)
        self.btn_data = mk("● Record data", self.toggle_data, 13, bar3); self.btn_data.pack(side="left", padx=2)
        self.btn_vid = mk("● Record video", self.toggle_video, 14, bar3); self.btn_vid.pack(side="left", padx=2)
        mk("Screenshot", self.screenshot, 10, bar3).pack(side="left", padx=2)
        self.status = tk.Label(bar3, text="", fg="#9fe39f", bg="#202225", anchor="w"); self.status.pack(side="left", padx=8)
        # plots
        self.fig = make_figure(self.W, self.Hfig)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right); self.canvas.get_tk_widget().pack()
        self.plots = LivePlots(self.fig, self.session)

    def _bind(self):
        l = self.view_lbl
        l.bind("<ButtonPress-1>", lambda e: self._press(e, "rotate")); l.bind("<ButtonPress-3>", lambda e: self._press(e, "move"))
        l.bind("<ButtonPress-2>", lambda e: self._press(e, "move"))
        for b in ("<B1-Motion>", "<B2-Motion>", "<B3-Motion>"):
            l.bind(b, self._drag)
        l.bind("<MouseWheel>", lambda e: self.session.mouse("zoom", 0, -e.delta / 120 * 25, self.W, self.H3))
        l.bind("<Button-4>", lambda e: self.session.mouse("zoom", 0, -25, self.W, self.H3))
        l.bind("<Button-5>", lambda e: self.session.mouse("zoom", 0, 25, self.W, self.H3))
        self.root.bind("<space>", lambda e: self.toggle()); self.root.bind("s", lambda e: self.step_once())
        self.root.bind("r", lambda e: self.reset()); self.root.bind("n", lambda e: self.next_serve())

    def _press(self, e, action):
        self._drag_action = action; self._last = (e.x, e.y)

    def _drag(self, e):
        dx, dy = e.x - self._last[0], e.y - self._last[1]; self._last = (e.x, e.y)
        self.session.mouse(self._drag_action, dx, dy, self.W, self.H3)

    # ------------------------------------------------------------------ controls
    def toggle(self):
        self.playing = not self.playing; self.btn_play.config(text="Pause" if self.playing else "Play")

    def step_once(self):
        self.playing = False; self.btn_play.config(text="Play"); self.advance()

    def reset(self):          # replay the same serve
        self._finish_episode_record(); self.session.reset_same(); self.end_wait = 0

    def next_serve(self):
        self.session.next_episode(); self.end_wait = 0

    def restart(self):        # back to serve 1, clear statistics
        self.session.restart(); self.end_wait = 0
        if self.data_rec.active:
            self.data_rec.rows.clear(); self.data_rec.episodes.clear()

    def toggle_data(self):
        if not self.data_rec.active:
            self.data_rec.start(dict(source="SO-ARM101 table tennis simulator", policy=self.session.policy_name, stage=self.session.env.stage,
                                     ctrl_dt=self.session.env.ctrl_dt, seed=self.session.base_seed))
            self.btn_data.config(text="■ Stop data", bg="#ff8a80")
        else:
            p = self.data_rec.stop(); self.btn_data.config(text="● Record data", bg=self.root.cget("bg"))
            self.flash(f"saved {os.path.relpath(p, ROOT)} (+.json)" if p else "nothing recorded")

    def toggle_video(self):
        if self.video is None:
            path = os.path.join(OUT, "videos", time.strftime("sim_%Y%m%d_%H%M%S.mp4"))
            self.video = VideoWriter(path, fps=25); self.video_frames = 0
            self.btn_vid.config(text="■ Stop video", bg="#ff8a80"); self.flash("recording video (one frame per 20 ms step, 0.5x slow motion; GUI runs slower)")
        else:
            p = self.video.close(); self.video = None; self.btn_vid.config(text="● Record video", bg=self.root.cget("bg"))
            self.flash(f"saved {os.path.relpath(p, ROOT)}" if p else "no frames")

    def screenshot(self):
        d = os.path.join(OUT, "screenshots"); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, time.strftime("shot_%Y%m%d_%H%M%S.png"))
        Image.fromarray(self._composite()).save(p); self.flash(f"saved {os.path.relpath(p, ROOT)}")

    def flash(self, msg):
        self.status.config(text=msg); self.root.after(6000, lambda: self.status.config(text=""))

    def close(self):
        if self.video is not None: self.toggle_video()
        if self.data_rec.active: self.toggle_data()
        self.root.destroy()

    # ------------------------------------------------------------------ simulation loop
    def advance(self):
        s = self.session
        if s.done:
            return
        P = s.step()
        if P is not None:
            self.data_rec.add(s.rows[-1])
        if s.done:
            self._finish_episode_record()

    def _finish_episode_record(self):
        s = self.session
        if s.done and self.data_rec.active:
            self.data_rec.add_episode(s.episode + 1, s.result, s.episode_metrics)

    def _composite(self):
        img3 = self.session.render(self.W, self.H3)
        self.plots.render(self.canvas)
        plot = np.asarray(self.canvas.buffer_rgba())[:, :, :3]
        h = max(img3.shape[0], plot.shape[0])
        pad = lambda a: np.pad(a, ((0, h - a.shape[0]), (0, 0), (0, 0)))
        return np.hstack([pad(img3), pad(plot)])

    def tick(self):
        now = time.perf_counter(); dt = min(now - self.last_wall, 0.1); self.last_wall = now
        s = self.session
        if self.video is not None and self.playing:
            # video mode: advance exactly one control step per frame so the video is sample-accurate
            if not s.done:
                self.advance()
            else:
                self.end_wait += 1
            frame = self._composite(); self.video.add(frame); self.video_frames += 1
            self.status.config(text=f"REC video: {self.video_frames} frames")
            if s.done and self.end_wait > 25:
                self.end_wait = 0
                if self.auto.get(): s.next_episode()
                else: self.playing = False; self.btn_play.config(text="Play")
        elif self.playing:
            if not s.done:
                self.budget += dt * self.speed; n = 0
                while self.budget >= s.env.ctrl_dt and n < 6 and not s.done:
                    self.advance(); self.budget -= s.env.ctrl_dt; n += 1
                if n >= 6: self.budget = 0
            else:
                self.end_wait += 1
                if self.end_wait > 60:
                    self.end_wait = 0
                    if self.auto.get(): s.next_episode()
        img = Image.fromarray(s.render(self.W, self.H3))
        self._photo = ImageTk.PhotoImage(img); self.view_lbl.config(image=self._photo)
        if self.video is None and now - self.last_plot > 0.09:
            self.plots.render(self.canvas); self.last_plot = now
        self.root.after(5, self.tick)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", default="trained", choices=["trained", "passive"])
    ap.add_argument("--rally", action="store_true", help="two robots play against each other")
    a = ap.parse_args()
    root = tk.Tk(); App(root, a.stage, a.seed, a.policy, a.rally); root.mainloop()


if __name__ == "__main__":
    main()
