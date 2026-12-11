"""Shaped reward for the table-tennis task.  Every component is documented below.

Components (each multiplied by a per-stage weight from config/ppo_config.yaml, section `stages`):

  approach     POTENTIAL-BASED shaping: w * (d_prev - d_now), d = |paddle - predicted interception
               point| (clipped per step). Being potential-based, hovering near the target yields
               no reward, only *getting closer* does -> cannot be farmed.   [A. approach]
  proximity    small bonus w*exp(-(d/0.08)^2) while the ball is still incoming (helps fine
               positioning; bounded and small so that standing still is not a strategy).
  reach        (stage 1 only) one-off bonus when the paddle reaches the static target.
  intercept    one-off bonus the first time the ball centre comes within 6 cm of the paddle
               centre (ball is on the blade).                               [B. interception]
  contact      one-off bonus at the first physical paddle-ball contact (read from MuJoCo contact
               list, not from distance).                                    [C. contact]
  swing        one-off at first contact: w * clip(paddle velocity along its normal / 1.5 m/s, 0, 1).
               Only paid on real contact; rewards hitting *through* the ball instead of blocking.
  quality      one-off bonus 2 control steps after first contact (ball has left the paddle):
               w * exp(-|ballistic landing - aim|^2 / (2*0.8^2)), x0.4 if the predicted flight does not
               clear the net, 0 if the ball moves away from the opponent. Needs real contact. [part of D/E]
  orient       dense: w * max(0,cos(paddle normal, desired normal)) * closeness-to-ball gate
               while the ball is within 0.25 m of the paddle & incoming.     [part of D]
  return       one-off bonus when, after paddle contact, the ball crosses the net plane above the
               net height travelling towards the opponent.                   [D. return]
  landing      one-off bonus when the returned ball bounces on the opponent half of the table (stage 6: only if the
               landing is within `playable_radius` of the aim point, i.e. the opponent robot can still reach it).
  accuracy     one-off bonus w*exp(-|landing - aim|^2/(2*0.3^2)) at landing.  [E. accuracy]
  miss         penalty if the ball is resolved without any paddle contact.    [F. failure]
  invalid      penalty if after contact the ball hits the net / own half / floor without a valid
               landing.                                                       [F. failure]
  action       -w*|a|^2, smoothness / energy.
  limit        -w * (fraction of joints within 5% of their limit), safety.
"""
import numpy as np


class RewardFunction:
    def __init__(self, weights):
        self.w = dict(weights)

    def __call__(self, ev):
        w = self.w; c = {}
        # A. approach shaping (only while ball not yet contacted)
        if ev.get("shaping_active", False):
            c["approach"] = w.get("approach", 0) * float(np.clip(ev["d_prev"] - ev["d_now"], -0.05, 0.05))
            c["proximity"] = w.get("proximity", 0) * float(np.exp(-(ev["d_now"] / 0.08) ** 2))
        if ev.get("reached", False):
            c["reach"] = w.get("reach", 0)
        if ev.get("intercept_new", False):
            c["intercept"] = w.get("intercept", 0)
        if ev.get("contact_new", False):
            c["contact"] = w.get("contact", 0)
            c["swing"] = w.get("swing", 0) * ev.get("swing", 0.0)
        if ev.get("quality_new", False):
            c["quality"] = w.get("quality", 0) * ev["quality"]
        if ev.get("orient_active", False):
            c["orient"] = w.get("orient", 0) * max(0.0, ev["normal_cos"])
        if ev.get("crossed_new", False):
            c["return"] = w.get("return", 0)
        if ev.get("landed_new", False):
            c["landing"] = w.get("landing", 0) * (0.0 if ev.get("unplayable", False) else 1.0)
            c["accuracy"] = w.get("accuracy", 0) * float(np.exp(-ev["land_err"] ** 2 / (2 * 0.3 ** 2)))
        if ev.get("missed", False):
            c["miss"] = -w.get("miss", 0)
        if ev.get("invalid", False):
            c["invalid"] = -w.get("invalid", 0)
        c["action"] = -w.get("action", 0) * float(np.sum(np.square(ev["action"])))
        c["limit"] = -w.get("limit", 0) * float(ev["near_limit"])
        return float(sum(c.values())), c
