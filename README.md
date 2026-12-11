# SO-ARM101 Table-Tennis Robotics Lab - single robot and two-robot rally

> The project contains both the **single-robot** simulation and a **two-robot rally** mode (`python main.py simulate-rally`).

A MuJoCo simulation of **SO-ARM101** robot arms playing table tennis in a robotics laboratory. The arms are controlled by a small PPO policy
(Stable-Baselines3, `[64,64]` MLP, trained on CPU). The project ships an **interactive dashboard** - live 3D simulation on the left,
synchronised 2D plots on the right - with force vectors, ball tracking, data recording and video export, for one robot or for two.

## Two-robot rally

Robot A stands at the +x end of the table, robot B at the -x end, both on the official SO-101 model (second copy attached with the prefix `b_`).
**One and the same trained policy plays both sides.** Robot B is robot A rotated by 180 degrees about the table centre, so its observation is
built in its own frame (x and y negated) and the policy sees exactly what it was trained on (verified: mirrored situations give identical observations).

<p align="center"><img src="media/videos/demo_rally_overview.gif" width="900" alt="Two robots rallying, dashboard with live plots"></p>

*Representative rallies: consecutive seeds 0-5, nothing selected (0.5x slow motion).*

* **Serve:** a launcher (it retracts after the release) serves towards one robot; serves alternate between the two sides.
* **Control:** a robot is driven by the policy only while the ball is coming towards it (from the opponent's hit until its own hit);
  otherwise a scripted controller returns it to the ready pose. The dashboard shows which paddle is `PLAYING`.
* **Rules (simplified ITTF)** - every fault ends the rally and gives the point to the other robot: hitting the ball before it bounced on your half (volley),
  the ball hitting the net, playing it onto your own half, hitting it off the table, letting it bounce twice, missing it. A serve that hits the net or misses the table is a *let* (no point).
  *returns* = number of legal paddle hits in the rally; the returned serve counts as the first.
* **Fine-tuning ("stage 6").** The original single-robot policy was never trained on balls coming from another robot (they are faster and
  wider than the launcher's serves). It was fine-tuned in 4 rounds: play rallies, record every legal return ball (`evaluation/collect_rally_samples.py`),
  train on a mix of 60 % recorded return balls and 40 % launcher serves with a stricter reward (return must land within 0.55 m of the aim point and clear the net by 6 cm), repeat.
  Rounds 1-2 used a net margin of 0 and an invalid-return penalty of 3; rounds 3-4 (and the shipped model, round 3) use the stricter values above. About 2.6 M environment steps in total, ~5 min per round on 6 CPU cores.

### Measured result (honest numbers)

400 fresh rallies (seeds 900000-900399), deterministic policy on both robots, `results/rally_evaluation.json`:

| | single-robot policy used on both sides | **rally model** (`checkpoints/rally_model.zip`) |
|---|---|---|
| mean returns per rally | 1.20 | **1.50** |
| rallies with >= 2 returns | 19 % | **40 %** |
| rallies with >= 3 returns | 0.7 % | **9 %** |
| rallies with >= 5 returns | 0 % | 0 % |
| longest rally | 4 | 4 |

**The robots do play together, but not reliably over long rallies.** A typical rally is 1-2 returns; about one rally in eleven reaches 3 returns and the longest seen is 4.
How rallies end (rally model): net 25 %, own half 23 %, bounced twice 22 %, off the table 16 %, missed 15 %. The limit is the accuracy of the small policy's returns:
every return is a legal, playable ball only about half of the time, and more fine-tuning rounds plateaued (iterations 2-4 are within noise of each other, `results/rally/iterations.json`).
The checkpoint was chosen among the four rounds on the same fresh 400 rallies it is reported on, so its number is slightly optimistic.

<p align="center"><img src="media/videos/demo_rally_selected_side.gif" width="760" alt="Selected long rallies, side view"></p>

*Selected, not representative:* [`demo_rally_selected_side.mp4`](media/videos/demo_rally_selected_side.mp4) and
[`demo_rally_selected_closeup.mp4`](media/videos/demo_rally_selected_closeup.mp4) show seeds 143, 118, 61, 264 - the longest rallies (3-4 returns) found by scanning seeds 0-299.
[`demo_rally_overview.mp4`](media/videos/demo_rally_overview.mp4) is the unselected view.

### Run

```bash
python main.py simulate-rally        # interactive two-robot dashboard (needs a display)
python main.py demo-rally            # regenerate the three rally videos / GIFs
python main.py rally-eval            # 400-rally evaluation -> results/rally_evaluation.json
python main.py example-rally-data    # CSV + JSON recording of three rallies -> data/examples/
python main.py test --gui            # all tests, incl. the two-robot rules and the dashboard in rally mode
python evaluation/collect_rally_samples.py --model checkpoints/stage5_final.zip --rallies 400     # round 0: record return balls
python algorithms/train_ppo.py --init checkpoints/stage5_final.zip --stages 6 --budget 100000 --min-chunks 6 --max-chunks 6 --n-envs 6 --tag _rally
```

The dashboard is the same as for one robot (controls below) plus: camera presets `Behind robot A/B` and `Close-up A/B`, both paddle trails, robot A/B markers in the 2D plots,
a HUD line with serve side / returns / score, and per-robot columns (`a_*`, `b_*`) in the recorded CSV/JSON (112 columns). The ball forces, energy and momentum plots are identical in meaning to the single-robot version (force residual 2e-16 N, also with two paddles).

Rally-specific files: `environments/rally_env.py` (two-robot environment and referee), `simulator/rally_session.py`, `evaluation/rally_eval.py`, `evaluation/collect_rally_samples.py`, `data/rally_samples.npz` (recorded return balls),
`config/ppo_config.yaml` (`stages.6`, `rally`), `checkpoints/rally_model.zip`.

**Limits of the rally model.** Same assumptions as below (privileged state observations, 4 actuated joints, tuned bounce parameters) plus: the opponent is a copy of the same policy, the serve comes from a launcher, there is no spin-based play, and the rules are simplified (no let replays, no serve-order rules).

---

<p align="center"><img src="media/videos/demo_dashboard.gif" width="900" alt="Dashboard demo: 3D lab on the left, live plots on the right"></p>

*(10 s excerpt, 0.5x slow motion. Full videos: [`demo_dashboard.mp4`](media/videos/demo_dashboard.mp4).)*

## Single-robot demonstration videos

| Video | What it shows |
|---|---|
| [`demo_dashboard.mp4`](media/videos/demo_dashboard.mp4) · [GIF](media/videos/demo_dashboard.gif) | Six serves, overview camera: 3D lab + all live plots (position, velocity, acceleration, forces, energy, momentum, 2D tracking) |
| [`demo_closeup_forces.mp4`](media/videos/demo_closeup_forces.mp4) · [GIF](media/videos/demo_closeup_forces.gif) | Follow-ball close-up: spinning ball, force vectors, trail, predicted path, contact flashes at the paddle and the table |
| [`demo_side_tracking.mp4`](media/videos/demo_side_tracking.mp4) · [GIF](media/videos/demo_side_tracking.gif) | Side camera: the 3D motion next to the X–Z and X–Y tracking plots |

<p align="center"><img src="media/videos/demo_closeup_forces.gif" width="720" alt="Close-up with force vectors"></p>
<p align="center"><img src="media/videos/demo_side_tracking.gif" width="720" alt="Side view with 2D tracking"></p>

> **Hosting note.** GitHub shows GIFs inline from the repository; MP4 files in the repo are only linked. To get an inline MP4 player, edit the README on
> github.com and drag the `.mp4` into the editor (GitHub then hosts it and inserts a `user-attachments` URL).

## Features

* **Laboratory scene** — room with windows, ceiling light panels, workbench with monitors, shelving, whiteboard, motion-capture tripods, safety floor markings, glossy reflective floor, dynamic shadows; regulation **ITTF table** (2.74 × 1.525 m, 76 cm high) in blue with white lines, legs and apron, **net with posts and tape** (15.25 cm), **40 mm / 2.7 g orange ball** with spin markers, red-rubber paddle, ball launcher that re-aims at every serve. Everything that is cosmetic is non-colliding and has no influence on the physics.
* **Real robot model** — the official SO-101 MJCF from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (joint limits and STS3215 actuator gains untouched).
* **Interactive 3D view** (left): orbit / pan / zoom with the mouse, 5 camera presets, follow-ball mode.
* **Live 2D plots** (right): top-view and side-view ball tracking, position, velocity, acceleration, forces (symlog), energy, momentum, numeric read-out, session statistics.
* **Physics visualisation** — force vectors (gravity, air drag, normal, friction, paddle contact, net force `m·a`), velocity vector, motion trail, predicted trajectory, predicted interception point, contact flashes.
* **Recording** — start/stop CSV + JSON data recording (84 channels), screenshots, synchronised MP4 video recording of 3D + plots.
* **Training pipeline** — 5-stage curriculum PPO, deterministic evaluation, baselines, training graphs.
* **Verification suite** — physics, force-balance, 3D↔2D tracking, plots, recording/video and the real GUI are tested automatically.

## Installation

Tested on Ubuntu (Linux 6.8) with **Python 3.12**; CPU only (no GPU required).

```bash
sudo apt install python3.12-venv python3-tk ffmpeg      # ffmpeg is optional (MP4 export; GIF fallback exists)
git clone <this repository> && cd so101_table_tennis
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt                          # installs the CPU build of PyTorch
```

Rendering uses MuJoCo's offscreen renderer. The default backend is EGL (`MUJOCO_GL=egl`); if your machine has no EGL, set `MUJOCO_GL=osmesa`
(`sudo apt install libosmesa6`) or `glfw`.

## Run

```bash
python main.py simulate          # interactive dashboard (needs a display)
python main.py demo-videos       # regenerate media/videos/*.mp4 and *.gif   (headless)
python main.py example-data      # regenerate data/examples (CSV + JSON)
python main.py test              # verification suite;  add --gui to drive the real window too
python main.py eval              # deterministic evaluation + baselines -> results/final_evaluation.json
python main.py plots             # training graphs -> results/*.png
python main.py train --budget 100000 --n-envs 6      # curriculum training (see "Training")
python main.py export-scene      # full MJCF -> outputs/scene.xml  (python -m mujoco.viewer --mjcf outputs/scene.xml)
```

### Dashboard controls

| Control | Action |
|---|---|
| **Play / Pause** (`Space`) | run or freeze the simulation |
| **Step** (`S`) | advance exactly one 20 ms control step |
| **Reset** (`R`) | replay the current serve from its start |
| **Next serve** (`N`) | skip to the next serve |
| **Restart** | back to serve 1, statistics and plots cleared |
| speed (0.1x – 2x) | real-time factor; default 0.5x so that the 1 s rally is easy to follow |
| auto-serve | after each rally the next serve starts automatically (simulation runs continuously) |
| view / follow ball | Overview, Side, Top, Behind robot, Close-up; follow keeps the ball centred |
| forces, velocity, trail, prediction, contact fx, target | toggle the 3D overlays |
| **● Record data** | records every control step; **■ Stop** writes `outputs/recordings/recording_*.csv` + `.json` |
| **● Record video** | records 3D + plots (one frame per control step = 0.5x slow motion) to `outputs/videos/sim_*.mp4`; the GUI runs slower while recording |
| **Screenshot** | `outputs/screenshots/shot_*.png` (3D + plots) |
| Mouse on the 3D view | left-drag rotate · right/middle-drag pan · wheel zoom |

## What the visualisation shows

**3D overlays** (legend in the bottom-left of the view):

| Overlay | Meaning |
|---|---|
| blue arrow | gravity `m·g` |
| purple | air drag `½ρ·Cd·A·|v|·v` (Cd ≈ 0.4) |
| green | contact **normal** force (table, net, paddle) |
| orange | contact **friction** force |
| yellow | total paddle contact force |
| red | net force `m·a` measured from the velocity change |
| cyan | ball velocity (0.07 m per m/s) |
| orange→yellow ribbon | ball trail; green ribbon: paddle trail |
| yellow dots | predicted trajectory (ballistic + table bounce, no drag) |
| translucent green sphere | predicted interception point the policy aims for |
| expanding spheres | contact effect at the paddle (orange-red) and table (white-blue) |

Force arrow length is a saturating function of magnitude (`0.22 m · (1 − e^{−F/3mg})`) so 0.03 N gravity and multi-newton impacts are both visible; the plots carry the exact values. Contact vectors stay on screen for 0.12 s.

**2D plots** (all update live and are cleared at the start of each serve; vertical lines mark contacts — blue table, yellow paddle, grey net):
top view (X–Y) and side view (X–Z) ball tracking with the paddle path, prediction and interception point · position · velocity · acceleration · forces on a symlog axis ·
energy (translational, rotational, potential relative to the table top, total) · momentum · text panel with current values and session statistics (episodes, contact / return / landing rates).

**Consistency of the physics quantities.** Forces are the time-average over one 20 ms control step (20 × 1 ms physics steps) of what MuJoCo applies to the ball:
`F_gravity + F_drag + F_normal + F_friction`, with the contact forces read from `mj_contactForce`. This sum equals `m·Δv/Δt` to machine precision (`F_residual` ≈ 1e-16 N,
checked on every step of several rallies). Resting-ball check: normal force = 0.96 · m·g. Only forces that exist in the model are shown (no invented "applied force"; the paddle's push is the paddle contact force).

## Recorded data

`data/examples/example_three_serves.csv` / `.json` is a recording of three serves (166 rows). Each row is one control step:
`episode, t, sim_time`, ball `pos/vel/acc/spin` (xyz), `ball_speed`, per-force vectors and magnitudes (`F_gravity, F_drag, F_normal, F_friction, F_paddle, F_table, F_sum, F_net_ma` + `F_residual`),
`momentum`, `ke_trans, ke_rot, pe, energy_total`, paddle `pos/vel/normal/speed`, `joint1..4 q/target`, `predicted_intercept`, `contact_*` flags, `reward`.
The JSON holds the column list, units, per-episode outcomes and notes. Recording appends to an in-memory list and writes the files only when you press Stop: measured cost 0.02 ms per control step on top of 1.14 ms for the simulation step itself (≈ 2 %), and 42 ms to save 622 rows.

## Results

Deterministic policy (no exploration noise), 100 episodes with unseen seeds, random trajectories (stage 5) — `results/final_evaluation.json`:

| metric | trained PPO | passive arm | scripted IK baseline |
|---|---|---|---|
| paddle–ball contact | **100 %** | 36 % | 37 % |
| ball returned over the net | **74 %** | 0 % | 3 % |
| returned and landed on the opponent half | **72 %** | 0 % | 3 % |
| mean episode reward | 33.1 ± 12.2 | −6.3 | – |
| mean valid returns over 5 consecutive serves | 0.64 | – | – |

Episode ≈ 1.06 simulated seconds (53 control steps); evaluation runs ≈ 1,200 control steps/s on one CPU core; RAM ≈ 1.1 GB.
Fixed serve (stage 4): 76 % returned / 68 % landed. Training curves: `results/training_reward.png`, `interception_success.png`, `ball_return_success.png`, `training_performance.png`.

## Training

Curriculum with a checkpoint per stage (`checkpoints/stage{1..5}_final.zip`, final model `final_model.zip`): **1** paddle positioning (reach a static target) → **2** slow fixed ball (interception) → **3** paddle contact (small randomisation) → **4** ball return (fixed serve) → **5** random trajectories.
PPO hyper-parameters are those of `config/ppo_config.yaml` (lr 3e-4, n_steps 512, batch 64, 5 epochs, γ 0.99, λ 0.95, clip 0.2, ent 0.01, vf 0.5, max-grad-norm 0.5).
Total ≈ 2.26 M timesteps (stages 1–3: 60 k single env; stage 4: 400 k; stage 5: 1.8 M, both with 6 parallel environments, ≈ 1,900 steps/s). The reward is documented term by term in `environments/reward_function.py`.
The sequence used for the shipped model:

```bash
python main.py train --stages 1 2 3 --budget 60000                                                       # (1 env)
python main.py train --init checkpoints/stage3_final.zip --stages 4 --budget 100000 --min-chunks 4 --max-chunks 4 --n-envs 6
python main.py train --init checkpoints/stage4_final.zip --stages 5 --budget 100000 --min-chunks 6 --max-chunks 6 --n-envs 6
python main.py train --init checkpoints/stage5_final.zip --stages 5 --budget 100000 --min-chunks 12 --max-chunks 12 --n-envs 6
```
(each call overwrites `stageN_final.zip`; checkpoints were chosen by comparing candidates on 200 fresh episodes. Re-running gives a similar but not bit-identical policy.)

## Project structure

```
so101-robotic-table-tennis/
├── main.py                       entry point (simulate, demo-videos, test, train, eval, plots, ...)
├── config/ppo_config.yaml        PPO + environment + curriculum settings
├── assets/robot/                 official SO-101 MJCF + meshes (Apache-2.0, see LICENSE)
├── environments/
│   ├── scene_builder.py          builds the MuJoCo model with MjSpec (one robot, or two with two_robots=True)
│   ├── rally_env.py              two-robot environment + referee (rules, per-robot observations, force probe)
│   ├── lab_scene.py              visual-only laboratory (room, props, materials, launcher)
│   ├── table_tennis_env.py       Gymnasium env: obs/actions, serves, events, force probe
│   ├── ball_physics.py           constants, drag, trajectory predictor, launcher
│   └── reward_function.py        shaped reward (every term documented)
├── algorithms/train_ppo.py       curriculum PPO training
├── simulator/                    interactive dashboard
│   ├── app.py                    Tk application (left 3D / right plots / controls)
│   ├── session.py                runs policy, telemetry, 3D overlays, camera (single robot)
│   ├── rally_session.py          same for two robots (subclass)
│   ├── plots.py                  live matplotlib plots (blitting)
│   ├── recorder.py               CSV/JSON data recorder, MP4/GIF writer
│   └── export_video.py           headless synchronised video export
├── evaluation/                   evaluate.py, oracle.py (scripted baseline), sanity_tests.py, visualize_results.py,
│                                 rally_eval.py, collect_rally_samples.py
├── checkpoints/                  stage1-5 checkpoints + final_model.zip (single robot); stage6_final.zip = rally_model.zip (two robots)
├── logs/training/                training logs behind the final model (CSV)
├── results/                      final_evaluation.json, sanity_tests.json, training graphs, per-stage evaluations
├── data/examples/                example recording (CSV + JSON)
└── media/                        demonstration videos (MP4 + GIF) and images
```

## Modelling notes and limitations

* **Ball bounce.** MuJoCo has no restitution coefficient; contact `solref=(0.03, 0.034)` at a 1 ms timestep gives e ≈ 0.90 (verified by drop tests), paddle rubber ≈ 0.8. Friction: table 0.35, paddle 0.9. These are tuned approximations, not measurements. No spin-dependent aerodynamics (Magnus), air drag only.
* **Miniature game.** The SO-101 is small (reach ≈ 0.45 m), so serves are slow (1.3–1.8 m/s), bounce once about 0.3 m from the robot and are intercepted ≈ 0.3 m in front of it at 0.2–0.33 m above the table. There is one robot and no opponent.
* **Control.** 4 joints (pan, lift, elbow, wrist-flex) are commanded by velocity-limited position targets (6 rad/s cap, an assumption for the STS3215); wrist-roll and gripper are fixed. Arm links do not collide with anything (only the paddle does).
* **Privileged state.** The policy observes simulator state (ball, joints, predicted interception point), not camera images.
* **Skill limits.** ≈ 1 in 4 random serves is not returned; the final model no longer solves the static-target stage 1 (it specialises on ball serves).
* **Rendering.** Ball motion is shown at 50 Hz control rate; the GUI rendering speed depends on the CPU (software EGL). Use the speed selector when the machine is slow.

## Credits

Robot model: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0, generated with onshape-to-robot). Physics: [MuJoCo](https://mujoco.org). RL: [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).
