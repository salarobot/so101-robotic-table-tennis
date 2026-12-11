"""Live 2D plots (right panel). One matplotlib Figure, updated from SimSession telemetry."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from environments import ball_physics as bp

C = dict(x="#1f77b4", y="#2ca02c", z="#d62728", mag="#222222", grav="#4073ff", drag="#b35af2", normal="#22c55e",
         fric="#ff9a1a", paddle="#e6c800", net="#ff2b2b", ke="#e8590c", pe="#1c7ed6", tot="#111111")
TMAX = 1.6


def make_figure(w_px, h_px, dpi=100):
    fig = Figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, facecolor="#fafafa")
    return fig


class LivePlots:
    def __init__(self, fig, session):
        self.fig = fig; self.s = session
        gs = fig.add_gridspec(5, 2, height_ratios=[1.25, 1, 1, 1, 1.15], left=0.085, right=0.985, top=0.965, bottom=0.015,
                              hspace=0.62, wspace=0.28)
        self.ax_top = fig.add_subplot(gs[0, 0]); self.ax_side = fig.add_subplot(gs[0, 1])
        self.ax_pos = fig.add_subplot(gs[1, 0]); self.ax_vel = fig.add_subplot(gs[1, 1])
        self.ax_acc = fig.add_subplot(gs[2, 0]); self.ax_force = fig.add_subplot(gs[2, 1])
        self.ax_en = fig.add_subplot(gs[3, 0]); self.ax_mom = fig.add_subplot(gs[3, 1])
        self.ax_txt = fig.add_subplot(gs[4, :]); self.ax_txt.axis("off")
        L2, W2 = bp.TABLE_LEN / 2, bp.TABLE_WID / 2
        # --- top view (X-Y) ----------------------------------------------------------------
        a = self.ax_top; a.set_title("2D ball tracking - top view (X-Y)", fontsize=9, fontweight="bold")
        a.add_patch(Rectangle((-L2, -W2), 2 * L2, 2 * W2, fc="#1e4d9b", ec="white", lw=1.2, alpha=0.9, zorder=0))
        a.plot([0, 0], [-bp.NET_HALF_WID, bp.NET_HALF_WID], color="white", lw=2, zorder=1); a.text(0.02, W2 + 0.04, "net", fontsize=7)
        a.plot([-L2, L2], [0, 0], color="white", lw=0.5, alpha=0.5, zorder=1)
        self.two = hasattr(self.s.env, "base_pos_b")
        a.plot([self.s.env.base_pos[0]], [0], "s", color="#e6c800", ms=7, zorder=2); a.text(self.s.env.base_pos[0] - 0.15, -0.2, "robot A" if self.two else "robot", fontsize=7, color="white")
        if self.two:
            a.plot([self.s.env.base_pos_b[0]], [0], "s", color="#4fc3f7", ms=7, zorder=2); a.text(self.s.env.base_pos_b[0] - 0.05, -0.2, "robot B", fontsize=7, color="white")
        a.set_xlim(-L2 - 0.1, L2 + 0.1); a.set_ylim(-W2 - 0.15, W2 + 0.2); a.set_aspect("equal"); a.set_xlabel("x [m]  (robot A at +x, robot B at -x)" if self.two else "x [m]  (robot side = +x)", fontsize=7); a.set_ylabel("y [m]", fontsize=7)
        self.l_top, = a.plot([], [], "-", color="#ffb347", lw=1.8, zorder=3, label="ball path")
        self.l_top_pred, = a.plot([], [], ":", color="#fff176", lw=1.2, zorder=3, label="predicted")
        self.l_top_pad, = a.plot([], [], "-", color="#7CFC00", lw=1, alpha=0.8, zorder=3, label="paddle")
        self.l_top_pad2, = a.plot([], [], "-", color="#4fc3f7", lw=1, alpha=0.8, zorder=3)
        self.m_top, = a.plot([], [], "o", color="#ff6f00", mec="white", ms=6, zorder=5)
        self.m_top_icp, = a.plot([], [], "x", color="#00e676", ms=7, mew=2, zorder=4, label="intercept pt")
        a.legend(fontsize=5.5, loc="upper left", ncol=4, framealpha=0.6, handlelength=1.2, columnspacing=0.8)
        # --- side view (X-Z) ---------------------------------------------------------------
        a = self.ax_side; a.set_title("2D ball tracking - side view (X-Z)", fontsize=9, fontweight="bold")
        a.add_patch(Rectangle((-L2, bp.TABLE_TOP - bp.TABLE_THICK), 2 * L2, bp.TABLE_THICK, fc="#1e4d9b", ec="white", zorder=0))
        a.add_patch(Rectangle((-0.004, bp.TABLE_TOP), 0.008, bp.NET_HEIGHT, fc="#dddddd", ec="white", zorder=1))
        a.axvline(self.s.env.base_pos[0], color="#e6c800", lw=3, alpha=0.5, ymax=0.5)
        if self.two: a.axvline(self.s.env.base_pos_b[0], color="#4fc3f7", lw=3, alpha=0.5, ymax=0.5)
        a.set_xlim(-L2 - 0.1, L2 + 0.1); a.set_ylim(bp.TABLE_TOP - 0.06, bp.TABLE_TOP + 0.75); a.set_xlabel("x [m]", fontsize=7); a.set_ylabel("z [m]", fontsize=7)
        self.l_side, = a.plot([], [], "-", color="#ff8c00", lw=1.8, zorder=3); self.l_side_pred, = a.plot([], [], ":", color="#b8a800", lw=1.2, zorder=3)
        self.l_side_pad, = a.plot([], [], "-", color="#2e9e00", lw=1, alpha=0.8, zorder=3)
        self.l_side_pad2, = a.plot([], [], "-", color="#0288d1", lw=1, alpha=0.8, zorder=3)
        self.m_side, = a.plot([], [], "o", color="#ff6f00", mec="black", ms=6, zorder=5)
        self.m_side_icp, = a.plot([], [], "x", color="#00a152", ms=7, mew=2, zorder=4)
        # --- time series -----------------------------------------------------------------
        def ts(ax, title, ylabel):
            ax.set_title(title, fontsize=9, fontweight="bold"); ax.set_ylabel(ylabel, fontsize=7); ax.set_xlim(0, TMAX)
            ax.tick_params(labelsize=7); ax.grid(alpha=0.3); ax.set_xlabel("time [s]", fontsize=7, labelpad=0)
        ts(self.ax_pos, "Position vs time", "m"); ts(self.ax_vel, "Velocity vs time", "m/s"); ts(self.ax_acc, "Acceleration vs time (avg over 20 ms)", "m/s²")
        ts(self.ax_force, "Forces on ball vs time (|F|, symlog)", "N"); ts(self.ax_en, "Energy vs time", "mJ"); ts(self.ax_mom, "Momentum vs time", "g·m/s")
        self.ax_force.set_yscale("symlog", linthresh=0.02)
        self.lines = {}
        def add(ax, key, col, label, **kw):
            self.lines[key], = ax.plot([], [], color=col, label=label, lw=kw.pop("lw", 1.5), **kw)
        for k, c in zip("xyz", (C["x"], C["y"], C["z"])): add(self.ax_pos, f"ball_pos_{k}", c, k)
        for k, c in zip("xyz", (C["x"], C["y"], C["z"])): add(self.ax_vel, f"ball_vel_{k}", c, "v" + k)
        add(self.ax_vel, "ball_speed", C["mag"], "|v|", ls="--")
        for k, c in zip("xyz", (C["x"], C["y"], C["z"])): add(self.ax_acc, f"ball_acc_{k}", c, "a" + k)
        add(self.ax_acc, "ball_acc_mag", C["mag"], "|a|", ls="--")
        for k, c, lab in (("F_gravity_mag", C["grav"], "gravity"), ("F_drag_mag", C["drag"], "air drag"), ("F_normal_mag", C["normal"], "normal"),
                          ("F_friction_mag", C["fric"], "friction"), ("F_paddle_mag", C["paddle"], "paddle contact"), ("F_net_ma_mag", C["net"], "net = m·a")):
            add(self.ax_force, k, c, lab)
        add(self.ax_en, "ke_trans", C["ke"], "KE trans"); add(self.ax_en, "ke_rot", "#aa6600", "KE rot"); add(self.ax_en, "pe", C["pe"], "PE (rel. table)")
        add(self.ax_en, "energy_total", C["tot"], "total", ls="--")
        for k, c in zip("xyz", (C["x"], C["y"], C["z"])): add(self.ax_mom, f"momentum_{k}", c, "p" + k)
        add(self.ax_mom, "momentum_mag", C["mag"], "|p|", ls="--")
        for ax in (self.ax_pos, self.ax_vel, self.ax_acc, self.ax_en, self.ax_mom): ax.legend(fontsize=6, loc="upper right", ncol=4, framealpha=0.7)
        self.ax_force.legend(fontsize=6, loc="upper right", ncol=3, framealpha=0.7)
        self.ax_force.set_ylim(0, 20)
        self.vspans = []
        self.text = self.ax_txt.text(0.0, 1.0, "", va="top", ha="left", family="monospace", fontsize=7.6, transform=self.ax_txt.transAxes)
        self._series_axes = (self.ax_pos, self.ax_vel, self.ax_acc, self.ax_force, self.ax_en, self.ax_mom)
        self._dyn = list(self.lines.values()) + [self.l_top, self.l_side, self.l_top_pad, self.l_side_pad, self.l_top_pad2, self.l_side_pad2, self.l_top_pred,
                                                 self.l_side_pred, self.m_top, self.m_side, self.m_top_icp, self.m_side_icp, self.text]
        for art in self._dyn:
            art.set_animated(True)               # excluded from the cached background, redrawn by blitting
        self._bg = None; self._dirty = True; self._shown_ep = -1
        self.reset_limits()
        self.update()

    # ---- axis limits: grow-only inside an episode so the cached background stays valid ----
    def reset_limits(self):
        for ax, lim in ((self.ax_pos, (-0.5, 1.4)), (self.ax_vel, (-3, 3)), (self.ax_acc, (-20, 20)), (self.ax_force, (0, 1.0)),
                        (self.ax_en, (0, 14)), (self.ax_mom, (-6, 6))):
            ax.set_ylim(*lim)
        for ax in self._series_axes:
            ax.set_xlim(0, TMAX)
        self._dirty = True

    def _grow(self, ax, lo, hi, pad=0.15, floor=None):
        a, b = ax.get_ylim(); span = max(hi - lo, 1e-6)
        if lo < a or hi > b:
            nlo = min(a, lo - pad * span); nlo = floor if floor is not None else nlo
            ax.set_ylim(nlo, max(b, hi + pad * span)); self._dirty = True

    def update(self):
        s = self.s; c = s.cols; P = s.last
        if s.episode != self._shown_ep:
            self._shown_ep = s.episode; self.reset_limits()
            for sp in self.vspans: sp.remove()
            self.vspans = []
        if not c:
            for l in self._dyn[:-1]:
                l.set_data([], [])
            self.text.set_text(f"Episode {s.episode + 1}: ready - press Play")
            return
        t = np.asarray(c["t"])
        for k, l in self.lines.items():
            if k in ("ke_trans", "ke_rot", "pe", "energy_total") or k.startswith("momentum"):
                l.set_data(t, np.asarray(c[k]) * 1e3)
            else:
                l.set_data(t, c[k])
        bx, by, bz = np.asarray(c["ball_pos_x"]), np.asarray(c["ball_pos_y"]), np.asarray(c["ball_pos_z"])
        px, py, pz = np.asarray(c["paddle_pos_x"]), np.asarray(c["paddle_pos_y"]), np.asarray(c["paddle_pos_z"])
        self.l_top.set_data(bx, by); self.l_side.set_data(bx, bz); self.l_top_pad.set_data(px, py); self.l_side_pad.set_data(px, pz)
        if self.two:
            qx, qy, qz = (np.asarray(c["b_paddle_pos_" + k]) for k in "xyz")
            self.l_top_pad2.set_data(qx, qy); self.l_side_pad2.set_data(qx, qz)
        self.m_top.set_data([bx[-1]], [by[-1]]); self.m_side.set_data([bx[-1]], [bz[-1]])
        if not s.done:
            self.l_top_pred.set_data(s.pred[:, 0], s.pred[:, 1]); self.l_side_pred.set_data(s.pred[:, 0], s.pred[:, 2])
        else:
            self.l_top_pred.set_data([], []); self.l_side_pred.set_data([], [])
        if s.env.pre_contact:
            self.m_top_icp.set_data([s.env.icp[0]], [s.env.icp[1]]); self.m_side_icp.set_data([s.env.icp[0]], [s.env.icp[2]])
        if t[-1] + 0.05 > self.ax_pos.get_xlim()[1]:
            for ax in self._series_axes: ax.set_xlim(0, t[-1] + 0.4)
            self._dirty = True
        g = lambda *keys, k=1.0: (k * min(float(np.min(c[x])) for x in keys), k * max(float(np.max(c[x])) for x in keys))
        self._grow(self.ax_pos, *g("ball_pos_x", "ball_pos_y", "ball_pos_z"))
        self._grow(self.ax_vel, *g("ball_vel_x", "ball_vel_y", "ball_vel_z", "ball_speed"))
        self._grow(self.ax_acc, *g("ball_acc_x", "ball_acc_y", "ball_acc_z", "ball_acc_mag"))
        lo, hi = g("energy_total", "ke_trans", "pe", k=1e3); self._grow(self.ax_en, min(lo, 0), hi)
        lo, hi = g("momentum_x", "momentum_y", "momentum_z", "momentum_mag", k=1e3); self._grow(self.ax_mom, lo, hi)
        self._grow(self.ax_force, 0, max(1.0, max(max(c[k]) for k in ("F_normal_mag", "F_paddle_mag", "F_net_ma_mag"))) * 1.2, floor=0)
        # contact markers: vertical lines at contact onsets
        have = len(self.vspans) // len(self._series_axes)
        onsets = []
        for key, col in (("contact_table", "#4aa3ff"), ("contact_paddle", "#e6c800"), ("contact_net", "#999999")):
            for i in np.where(np.diff(np.r_[0, np.asarray(c[key])]) > 0)[0]:
                onsets.append((t[i], col))
        for tt, col in onsets[have:]:
            for ax in self._series_axes:
                ln = ax.axvline(tt, color=col, lw=0.9, alpha=0.75); ln.set_animated(True); self.vspans.append(ln)
        self._text(P)

    def render(self, canvas):
        """Update artists and draw. Full redraw only when limits changed; otherwise blit just the data artists."""
        self.update()
        fig = self.fig
        if self._bg is None or self._dirty:
            canvas.draw(); self._bg = canvas.copy_from_bbox(fig.bbox); self._dirty = False
        canvas.restore_region(self._bg)
        for ax_art in self._dyn + self.vspans:
            ax_art.axes.draw_artist(ax_art) if ax_art is not self.text else self.ax_txt.draw_artist(ax_art)
        if hasattr(canvas, "blit"):
            canvas.blit(fig.bbox)

    def _text(self, P):
        s = self.s; F = P["F"]; st = s.stats
        n = max(st["episodes"], 1)
        spin = np.linalg.norm(P["spin"]) / (2 * np.pi) * 60
        fl = " ".join(k.upper() for k, v in P["contact"].items() if v) or "-"
        lines = [
            f"{s.title_word} {s.episode + 1:<3d} t={P['t_ep']:5.2f}s  contact now: {fl:<8s}  result: {s.result or 'running'}" + (f" ({s.reason})" if s.done and hasattr(s, "reason") else ""),
            f"ball pos  [{P['pos'][0]:+.3f} {P['pos'][1]:+.3f} {P['pos'][2]:+.3f}] m    vel [{P['vel'][0]:+.2f} {P['vel'][1]:+.2f} {P['vel'][2]:+.2f}] m/s   |v|={P['speed']:.2f}  spin={spin:.0f} rpm",
            f"accel     [{P['acc'][0]:+7.1f} {P['acc'][1]:+7.1f} {P['acc'][2]:+7.1f}] m/s²   momentum |p|={np.linalg.norm(P['momentum']) * 1e3:.2f} g·m/s",
            f"forces[N] gravity {np.linalg.norm(F['gravity']):.4f} | drag {np.linalg.norm(F['drag']):.4f} | normal {np.linalg.norm(F['normal']):.3f} | friction {np.linalg.norm(F['friction']):.3f} | paddle {np.linalg.norm(F['paddle']):.3f}",
            f"net force m·a = {np.linalg.norm(F['net']):.4f} N   Σ(gravity+drag+normal+friction) = {np.linalg.norm(F['sum']):.4f} N   residual {np.linalg.norm(F['sum'] - F['net']):.1e} N",
            f"energy[mJ] KEtrans {P['ke_t'] * 1e3:.2f}  KErot {P['ke_r'] * 1e3:.4f}  PE {P['pe'] * 1e3:.2f}  total {P['energy'] * 1e3:.2f}",
            (f"paddle A [{P['paddles'][0][0]:+.2f} {P['paddles'][0][1]:+.2f} {P['paddles'][0][2]:+.2f}] {'PLAYING' if P['controlled'][0] else 'ready'}  "
             f"paddle B [{P['paddles'][1][0]:+.2f} {P['paddles'][1][1]:+.2f} {P['paddles'][1][2]:+.2f}] {'PLAYING' if P['controlled'][1] else 'ready'}")
            if self.two else
            f"paddle    [{P['paddle'][0]:+.3f} {P['paddle'][1]:+.3f} {P['paddle'][2]:+.3f}] m  speed {np.linalg.norm(P['paddle_vel']):.2f} m/s   joints q={np.round(P['q'], 2).tolist()}",
            s.summary_line() if hasattr(s, "summary_line") else f"session   episodes {st['episodes']}  contact {st['contact']}/{n} ({100 * st['contact'] / n:.0f}%)  returned {st['returned']}/{n} ({100 * st['returned'] / n:.0f}%)  landed {st['landed']}/{n} ({100 * st['landed'] / n:.0f}%)",
        ]
        self.text.set_text("\n".join(lines))
