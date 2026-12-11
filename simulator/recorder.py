"""Data recording (CSV + JSON) and video recording (ffmpeg MP4, GIF fallback)."""
import os, csv, json, time, shutil, subprocess
import numpy as np
from PIL import Image
from environments.table_tennis_env import ROOT

OUT = os.path.join(ROOT, "outputs")
UNITS = {"t": "s", "sim_time": "s", "ball_pos": "m", "ball_vel": "m/s", "ball_acc": "m/s^2", "ball_spin": "rad/s (body frame)",
         "ball_speed": "m/s", "F_": "N (impulse-averaged over one 20 ms control step)", "momentum": "kg m/s",
         "ke_": "J", "pe": "J (relative to table top)", "energy_total": "J", "paddle_pos": "m", "paddle_vel": "m/s",
         "joint": "rad", "predicted_intercept": "m"}


class DataRecorder:
    """Appends telemetry rows in memory (O(1) per step, no I/O while recording); writes CSV+JSON on stop()."""

    def __init__(self):
        self.rows = []; self.active = False; self.episodes = []; self.meta = {}

    def start(self, meta=None):
        self.rows = []; self.episodes = []; self.active = True; self.t_start = time.time(); self.meta = meta or {}

    def add(self, row):
        if self.active:
            self.rows.append(row)

    def add_episode(self, ep, result, metrics):
        if self.active:
            self.episodes.append(dict(episode=ep, result=result, **{k: (v if isinstance(v, str) else float(v)) for k, v in metrics.items()}))

    def stop(self, directory=None, name=None):
        self.active = False
        if not self.rows:
            return None
        directory = directory or os.path.join(OUT, "recordings"); os.makedirs(directory, exist_ok=True)
        name = name or time.strftime("recording_%Y%m%d_%H%M%S")
        cols = list(self.rows[0].keys())
        csv_path = os.path.join(directory, name + ".csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(self.rows)
        units = {c: next((u for k, u in UNITS.items() if c.startswith(k)), "") for c in cols}
        meta = dict(self.meta, rows=len(self.rows), columns=cols, units=units, episodes=self.episodes,
                    notes="Forces are the average over one control step (20 substeps of 1 ms). F_net_ma = m*a from the velocity change; "
                          "F_sum = gravity+drag+normal+friction; F_residual = |F_sum - F_net_ma| (consistency check, ~1e-16).")
        with open(os.path.join(directory, name + ".json"), "w") as f:
            json.dump(meta, f, indent=1)
        return csv_path


class VideoWriter:
    """Writes frames to MP4 through the system ffmpeg (libx264). Falls back to an animated GIF if ffmpeg is missing."""

    def __init__(self, path, fps=25, size=None):
        self.path = path; self.fps = fps; self.frames = []; self.proc = None; self.n = 0; self.size = size
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.use_ffmpeg = shutil.which("ffmpeg") is not None and path.endswith(".mp4")

    def add(self, frame):
        h, w = frame.shape[:2]; frame = frame[: h - h % 2, : w - w % 2]
        if self.use_ffmpeg:
            if self.proc is None:
                h, w = frame.shape[:2]
                self.proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                                              "-r", str(self.fps), "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                                              "-preset", "veryfast", "-movflags", "+faststart", self.path], stdin=subprocess.PIPE)
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self.frames.append(Image.fromarray(frame).convert("P", palette=Image.ADAPTIVE))
        self.n += 1

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close(); self.proc.wait()
        elif self.frames:
            path = self.path.replace(".mp4", ".gif")
            self.frames[0].save(path, save_all=True, append_images=self.frames[1:], duration=int(1000 / self.fps), loop=0); self.path = path
        return self.path if self.n else None


def mp4_to_gif(mp4, gif, width=720, fps=12, start=None, duration=None):
    """Palette-optimised GIF from an MP4 (README inline preview)."""
    pre = (["-ss", str(start)] if start is not None else []) + (["-t", str(duration)] if duration else [])
    vf = f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *pre, "-i", mp4, "-vf", vf, "-loop", "0", gif], check=True)
