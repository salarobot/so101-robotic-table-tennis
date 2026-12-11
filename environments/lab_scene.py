"""Visual-only robotics-laboratory surroundings (no collision, no effect on physics except the floor plane).

Everything here is cosmetic: walls with windows, ceiling light panels, workbench with monitors, shelving, whiteboard,
motion-capture tripods, floor safety markings and a ball-launcher (mocap body repositioned per serve by the GUI).
"""
import numpy as np
import mujoco

G = mujoco.mjtGeom
VIS = dict(contype=0, conaffinity=0)


def add_lab_assets(spec):
    T = mujoco.mjtTexture; B = mujoco.mjtBuiltin; R = mujoco.mjtTextureRole
    spec.add_texture(name="sky", type=T.mjTEXTURE_SKYBOX, builtin=B.mjBUILTIN_GRADIENT, rgb1=[0.62, 0.72, 0.85],
                     rgb2=[0.12, 0.14, 0.2], width=256, height=256)
    spec.add_texture(name="floor_tex", type=T.mjTEXTURE_2D, builtin=B.mjBUILTIN_CHECKER, rgb1=[0.74, 0.75, 0.77],
                     rgb2=[0.66, 0.67, 0.70], width=512, height=512, mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.5, 0.5, 0.52])
    spec.add_texture(name="table_tex", type=T.mjTEXTURE_2D, builtin=B.mjBUILTIN_GRADIENT, rgb1=[0.04, 0.22, 0.52],
                     rgb2=[0.03, 0.16, 0.40], width=256, height=256)

    def mat(name, rgba, tex=None, refl=0.0, spec_=0.3, shine=0.5, emis=0.0, texrepeat=None):
        m = spec.add_material(name=name, rgba=rgba, reflectance=refl, specular=spec_, shininess=shine, emission=emis)
        if tex: m.textures[R.mjTEXROLE_RGB] = tex
        if texrepeat: m.texrepeat = texrepeat; m.texuniform = True
        return m
    mat("floor_mat", [1, 1, 1, 1], "floor_tex", refl=0.18, spec_=0.5, shine=0.6, texrepeat=[2.2, 2.2])
    mat("wall_mat", [0.86, 0.88, 0.9, 1], spec_=0.05)
    mat("wall_dark", [0.25, 0.28, 0.33, 1], spec_=0.1)
    mat("table_mat", [1, 1, 1, 1], "table_tex", spec_=0.55, shine=0.75)
    mat("metal_mat", [0.55, 0.57, 0.6, 1], spec_=0.8, shine=0.8)
    mat("dark_metal", [0.14, 0.15, 0.17, 1], spec_=0.6, shine=0.6)
    mat("net_mat", [0.93, 0.93, 0.93, 0.5], spec_=0.1)
    mat("ball_mat", [1.0, 0.6, 0.08, 1], spec_=0.9, shine=0.9)
    mat("ball_mark", [0.08, 0.08, 0.08, 1], spec_=0.3)
    mat("rubber_red", [0.78, 0.07, 0.07, 1], spec_=0.4, shine=0.4)
    mat("rubber_black", [0.05, 0.05, 0.05, 1], spec_=0.2)
    mat("wood_mat", [0.62, 0.42, 0.22, 1], spec_=0.2)
    mat("light_panel", [1, 1, 1, 1], emis=1.0, spec_=0.0)
    mat("screen", [0.25, 0.55, 0.95, 1], emis=0.8, spec_=0.0)
    mat("glass", [0.7, 0.85, 1.0, 0.35], spec_=0.9, shine=0.9, refl=0.05)
    mat("yellow_tape", [0.95, 0.78, 0.05, 1], spec_=0.2)
    mat("bench_top", [0.5, 0.52, 0.55, 1], spec_=0.4, shine=0.5)
    mat("cardboard", [0.72, 0.55, 0.35, 1], spec_=0.05)
    mat("launcher_mat", [0.18, 0.2, 0.24, 1], spec_=0.6, shine=0.6)


def add_lab(spec):
    w = spec.worldbody
    box = lambda name, pos, size, **kw: w.add_geom(name=name, type=G.mjGEOM_BOX, pos=list(pos), size=list(size), **VIS, **kw)
    cap = lambda p1, p2, r, **kw: w.add_geom(type=G.mjGEOM_CAPSULE, size=[r, 0, 0], fromto=[*p1, *p2], **VIS, **kw)
    cyl = lambda pos, r, hh, **kw: w.add_geom(type=G.mjGEOM_CYLINDER, pos=list(pos), size=[r, hh, 0], **VIS, **kw)

    spec.visual.headlight.ambient = [0.38, 0.38, 0.40]; spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.visual.quality.shadowsize = 4096
    spec.visual.global_.offwidth = 1920; spec.visual.global_.offheight = 1080
    # lights: two ceiling washes (one casts shadows) + a soft fill
    w.add_light(pos=[0.0, 0.0, 3.0], dir=[0.05, 0.0, -1], diffuse=[0.85, 0.85, 0.8], specular=[0.3, 0.3, 0.3], castshadow=True)
    w.add_light(pos=[-1.6, 1.4, 2.8], dir=[0.5, -0.4, -0.8], diffuse=[0.3, 0.3, 0.36], castshadow=False)
    w.add_light(pos=[1.6, -1.4, 2.8], dir=[-0.5, 0.4, -0.8], diffuse=[0.3, 0.3, 0.36], castshadow=False)

    # --- floor + room shell (room 9 m x 7 m x 3.2 m) --------------------------------------------
    w.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[4.5, 3.5, 0.1], material="floor_mat", contype=1, conaffinity=1)
    box("wall_back", [-4.55, 0, 1.6], [0.05, 3.6, 1.6], material="wall_mat")
    box("wall_front", [4.55, 0, 1.6], [0.05, 3.6, 1.6], material="wall_mat")
    box("wall_left", [0, 3.55, 1.6], [4.6, 0.05, 1.6], material="wall_mat")
    box("wall_right", [0, -3.55, 1.6], [4.6, 0.05, 1.6], material="wall_mat")
    box("skirting_back", [-4.49, 0, 0.06], [0.01, 3.5, 0.06], material="wall_dark")
    box("accent_stripe", [-4.5, 0, 1.0], [0.005, 3.5, 0.05], rgba=[0.05, 0.4, 0.75, 1])
    # ceiling light panels
    for x in (-2.6, 0.0, 2.6):
        for y in (-1.8, 1.8):
            box(f"ceil_light_{x}_{y}", [x, y, 3.17], [0.6, 0.12, 0.015], material="light_panel")
    # --- windows on back wall -----------------------------------------------------------------
    for k, y in enumerate((-2.2, 0.0, 2.2)):
        box(f"win_frame_{k}", [-4.49, y, 1.75], [0.012, 0.8, 0.7], material="dark_metal")
        box(f"win_glass_{k}", [-4.475, y, 1.75], [0.008, 0.74, 0.64], material="glass")
        box(f"win_mullion_{k}", [-4.47, y, 1.75], [0.006, 0.012, 0.64], material="dark_metal")
    # --- safety floor markings around the table ----------------------------------------------
    for nm, pos, size in (("tape_a", [0, 1.95, 0.004], [2.35, 0.03, 0.002]), ("tape_b", [0, -1.95, 0.004], [2.35, 0.03, 0.002]),
                          ("tape_c", [2.35, 0, 0.004], [0.03, 1.95, 0.002]), ("tape_d", [-2.35, 0, 0.004], [0.03, 1.95, 0.002])):
        box(nm, pos, size, material="yellow_tape")
    # --- workbench with monitors along +y wall ----------------------------------------------
    by = 3.15
    box("bench_top", [-1.0, by, 0.9], [1.9, 0.38, 0.025], material="bench_top")
    for x in (-2.75, -1.0, 0.75):
        box(f"bench_leg_{x}", [x, by, 0.44], [0.03, 0.34, 0.44], material="dark_metal")
    box("bench_shelf", [-1.0, by, 0.3], [1.85, 0.33, 0.015], material="dark_metal")
    for k, x in enumerate((-2.0, -1.0, 0.0)):
        box(f"mon_back_{k}", [x, by + 0.12, 1.2], [0.31, 0.015, 0.18], material="dark_metal")
        box(f"mon_screen_{k}", [x, by + 0.103, 1.2], [0.29, 0.004, 0.16], material="screen")
        cyl([x, by + 0.12, 1.0], 0.04, 0.05, material="dark_metal")
    for k, x in enumerate((-1.5, -0.5)):
        box(f"keyboard_{k}", [x, by - 0.08, 0.93], [0.2, 0.06, 0.008], material="dark_metal")
    box("pc_tower", [-2.6, by, 0.5], [0.1, 0.22, 0.2], material="dark_metal")
    box("pc_tower_led", [-2.6, by - 0.221, 0.58], [0.015, 0.002, 0.015], rgba=[0.2, 1, 0.3, 1])
    for k, (x, c) in enumerate(((-0.2, [0.9, 0.3, 0.2, 1]), (0.2, [0.2, 0.6, 0.9, 1]), (0.4, [0.9, 0.8, 0.2, 1]))):
        box(f"bin_{k}", [x, by - 0.05, 0.96], [0.07, 0.09, 0.04], rgba=c)
    # --- shelving unit along -y wall -----------------------------------------------------------
    sy = -3.3
    for x in (-3.6, -1.6):
        for yy in (sy - 0.18, sy + 0.18):
            box(f"post_{x}_{yy}", [x + (0 if x == -3.6 else 0), yy, 1.0], [0.02, 0.02, 1.0], material="metal_mat")
    for k, z in enumerate((0.05, 0.6, 1.15, 1.7)):
        box(f"shelf_{k}", [-2.6, sy, z], [1.03, 0.2, 0.012], material="metal_mat")
    rng = np.random.default_rng(3)
    for k in range(14):
        z = (0.05, 0.6, 1.15)[k % 3] + 0.012; sz = rng.uniform(0.08, 0.17); x = -3.4 + 0.14 * (k // 3) * 1.3 + rng.uniform(0, 0.05)
        box(f"crate_{k}", [x, sy + rng.uniform(-0.05, 0.05), z + sz], [rng.uniform(0.07, 0.13), 0.14, sz],
            rgba=[*rng.choice([[0.72, 0.55, 0.35], [0.25, 0.35, 0.5], [0.8, 0.8, 0.82], [0.85, 0.35, 0.2]]), 1])
    # --- whiteboard on the front wall -----------------------------------------------------------
    box("board_frame", [4.5, 0.0, 1.55], [0.015, 1.3, 0.62], material="metal_mat")
    box("board", [4.485, 0.0, 1.55], [0.008, 1.25, 0.58], rgba=[0.97, 0.97, 0.98, 1])
    for k, (y, z, ln, c) in enumerate(((-0.6, 1.85, 0.5, [0.1, 0.2, 0.8]), (-0.5, 1.7, 0.7, [0.1, 0.2, 0.8]), (0.4, 1.8, 0.45, [0.8, 0.15, 0.15]),
                                       (0.1, 1.5, 0.8, [0.1, 0.5, 0.2]), (-0.3, 1.3, 0.55, [0.1, 0.2, 0.8]))):
        box(f"scribble_{k}", [4.475, y, z], [0.002, ln / 2, 0.008], rgba=[*c, 1])
    # --- motion-capture tripods aimed at the table ----------------------------------------------
    for k, (x, y) in enumerate(((-2.6, 2.1), (-2.6, -2.1), (2.6, 2.1), (2.6, -2.1))):
        top = np.array([x, y, 1.55]); d = np.array([-x, -y, 0.0]); d /= np.linalg.norm(d)
        for a in (0, 2.09, 4.19):
            foot = top + [0.32 * np.cos(a), 0.32 * np.sin(a), 0]; foot[2] = 0.0
            cap(foot, top, 0.012, material="dark_metal")
        box(f"cam_body_{k}", top + [0, 0, 0.06], [0.07, 0.07, 0.045], material="dark_metal")
        cap(top + [0, 0, 0.06], top + [0, 0, 0.06] + 0.14 * d, 0.028, material="launcher_mat")
        cyl(top + [0, 0, 0.06] + 0.145 * d, 0.0, 0.0, rgba=[0, 0, 0, 0]) if False else None
        w.add_geom(type=G.mjGEOM_SPHERE, pos=list(top + [0, 0, 0.06] + 0.145 * d), size=[0.02, 0, 0], rgba=[0.3, 0.5, 1, 1], **VIS)
    # --- ball launcher (mocap: GUI aligns it with each serve) --------------------------------
    la = w.add_body(name="launcher", pos=[-0.7, 0, 0.9], mocap=True)
    la.add_geom(type=G.mjGEOM_BOX, size=[0.09, 0.07, 0.05], pos=[-0.06, 0, 0], material="launcher_mat", **VIS)
    la.add_geom(type=G.mjGEOM_CYLINDER, size=[0.032, 0.09, 0], pos=[0.05, 0, 0], quat=[0.7071, 0, 0.7071, 0], material="dark_metal", **VIS)
    la.add_geom(type=G.mjGEOM_CYLINDER, size=[0.036, 0.008, 0], pos=[0.13, 0, 0], quat=[0.7071, 0, 0.7071, 0], rgba=[0.9, 0.5, 0.1, 1], **VIS)
    la.add_geom(type=G.mjGEOM_BOX, size=[0.015, 0.015, 0.03], pos=[-0.08, 0, 0.07], rgba=[0.2, 1, 0.3, 1], **VIS)
    la.add_geom(type=G.mjGEOM_CAPSULE, size=[0.012, 0, 0], fromto=[-0.06, 0, -0.04, -0.06, 0, -0.32], material="metal_mat", **VIS)
