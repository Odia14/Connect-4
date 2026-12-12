"""Solve UR10e pickup and column poses for the measured board scene.

The legacy poses in results/ were solved for the 45 mm-pitch board
centred at Z = 1.150 m and the old token holder. This script re-solves
them for models/connect4_ur10e_v3_holder.xml, keeping the clearances
that worked on the legacy board:

  * release: carried token bottom edge level with the board top
  * aligned/hover: grasp site 127 mm above the release site, Y = -0.025
  * grasp: grasp site the same depth below the token's top edge

Every new pose is seeded from its legacy pose, so the IK stays on the
same arm branch. Every joint-space segment the game executes is
collision-checked with the carried token attached.

Output: results/measured/ (legacy results/ files are left untouched).

    python src/generate_measured_poses.py
"""

import csv
from pathlib import Path

import mujoco
import numpy as np

from measured_board import MeasuredBoard
from robot_common import Arm
from run_columns import load_poses

MODEL = "models/connect4_ur10e_v3_holder.xml"
OUT = Path("results/measured")

# Legacy geometry the old poses were solved against.
LEGACY_GRASP_DEPTH_BELOW_TOP = 0.0018    # site below token top edge
LEGACY_HOVER_ABOVE_RELEASE = 0.1268      # site Z: 1.4600 - 1.3332
HOVER_Y = -0.025
WRIST_ALIGN = np.radians(75)

m = mujoco.MjModel.from_xml_path(MODEL)
d = mujoco.MjData(m)
arm = Arm(m)
board = MeasuredBoard(m, d)

sid = m.site("grasp_site").id
token_joint = m.joint("red_token_freejoint")
qa = int(token_joint.qposadr[0])
va = int(token_joint.dofadr[0])
token_body = int(token_joint.bodyid[0])
token_gid = m.geom("red_token_geom").id
gripper_bodies = {
    int(m.geom_bodyid[m.geom(n).id])
    for n in ("hande_housing", "hande_left_pad", "hande_right_pad")
}

legacy = {
    "pre": np.load("results/pickup_edge_pregrasp_q.npy"),
    "grasp": np.load("results/pickup_edge_grasp_q.npy"),
    "via": np.load("results/transport_waypoint_q.npy"),
}
legacy_poses = load_poses("results/reach_sweep.csv")

token_home = d.qpos[qa:qa+7].copy()


def fk(q):
    arm.set_q(d, q)
    mujoco.mj_forward(m, d)
    return (
        d.site_xpos[sid].copy(),
        d.site_xmat[sid].reshape(3, 3).copy(),
    )


def solve(q_seed, p_target, R_target=None):
    """Damped least-squares IK: position plus orientation hold."""
    if R_target is None:
        R_target = fk(q_seed)[1]

    q = q_seed.copy()
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))

    for _ in range(800):
        p, R = fk(q)
        ep = p_target - p
        Re = R_target @ R.T
        er = 0.5 * np.array([
            Re[2, 1] - Re[1, 2],
            Re[0, 2] - Re[2, 0],
            Re[1, 0] - Re[0, 1],
        ])

        if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 1e-3:
            break

        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = np.vstack([jp[:, arm.vidx], jr[:, arm.vidx]])
        e = np.hstack([ep, er])
        dq = J.T @ np.linalg.solve(
            J @ J.T + 0.02**2 * np.eye(6), e
        )
        q = np.clip(q + np.clip(dq, -0.05, 0.05), arm.lo, arm.hi)

    p, R = fk(q)
    pos_err = np.linalg.norm(p_target - p)
    rot_err = np.degrees(np.arccos(np.clip(
        (np.trace(R_target.T @ R) - 1) / 2, -1, 1
    )))
    if pos_err > 5e-4 or rot_err > 0.5:
        raise RuntimeError(
            f"IK failed: {pos_err*1000:.2f} mm, {rot_err:.2f} deg"
        )
    return q


# Rigid token attachment, calibrated at the new grasp pose below.
rel_p = rel_R = None


def place_token(q):
    """Pose the arm; carry the token if attached, else leave it home."""
    arm.set_q(d, q)
    mujoco.mj_forward(m, d)
    if rel_p is None:
        d.qpos[qa:qa+7] = token_home
    else:
        R = d.site_xmat[sid].reshape(3, 3)
        p = d.site_xpos[sid]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (R @ rel_R).reshape(9))
        d.qpos[qa:qa+3] = p + R @ rel_p
        d.qpos[qa+3:qa+7] = quat
    d.qvel[va:va+6] = 0
    mujoco.mj_forward(m, d)


def collisions(q0, q1, label):
    """Contacts along a straight joint-space segment.

    Ignored: the token resting in its holder, and the gripper touching
    the token it is carrying (the grasp is virtual, so the carried
    token is non-colliding at runtime).
    """
    hits = {}
    for a in np.linspace(0, 1, 151):
        place_token((1 - a) * q0 + a * q1)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= -1e-4:
                continue
            g = (c.geom1, c.geom2)
            bodies = {int(m.geom_bodyid[x]) for x in g}
            if token_gid in g and (
                rel_p is not None or bodies & gripper_bodies
                or "holder" in (m.geom(g[0]).name + m.geom(g[1]).name)
            ):
                continue
            names = tuple(sorted(m.geom(x).name or "?" for x in g))
            # Pool tokens are hidden and non-colliding until released.
            if any(n.startswith("red_token_geom_piece") for n in names):
                continue
            hits[names] = max(hits.get(names, 0), -c.dist * 1000)
    status = "clear" if not hits else f"CONTACT {hits}"
    print(f"  {label:<28} {status}")
    return not hits


OUT.mkdir(parents=True, exist_ok=True)
ok = True

# --- Pickup -----------------------------------------------------------
print("=== PICKUP (V3 holder) ===")
token_top = d.xpos[token_body][2] + board.radius
p_old, R_old = fk(legacy["grasp"])
grasp_target = np.array([
    d.xpos[token_body][0] + (p_old[0] - (-0.05)),
    d.xpos[token_body][1] + (p_old[1] - (-0.20)),
    token_top - LEGACY_GRASP_DEPTH_BELOW_TOP,
])
q_grasp = solve(legacy["grasp"], grasp_target, R_old)
q_pre = legacy["pre"].copy()   # 82 mm above the old grasp: still clear
print("  grasp site Z:", round(fk(q_grasp)[0][2], 4),
      f"(token centre {d.xpos[token_body][2]:.4f})")

ok &= collisions(q_pre, q_grasp, "pre-grasp -> grasp")

# Calibrate the virtual grasp exactly as the controller does.
place_token(q_grasp)
R, p = fk(q_grasp)[1], fk(q_grasp)[0]
rel_p = R.T @ (d.xpos[token_body] - p)
rel_R = R.T @ d.xmat[token_body].reshape(3, 3)

ok &= collisions(q_grasp, q_pre, "lift")
ok &= collisions(q_pre, legacy["via"], "pre-grasp -> waypoint")

np.save(OUT / "pickup_edge_grasp_q.npy", q_grasp)
np.save(OUT / "pickup_edge_pregrasp_q.npy", q_pre)
np.save(OUT / "transport_waypoint_q.npy", legacy["via"])

# --- Columns ----------------------------------------------------------
rows = []
for col in range(1, 8):
    print(f"\n=== COLUMN {col} ===")
    x = board.column_x(col)

    q_old_aligned = np.load(f"results/column{col}_aligned_hover_q.npy")
    q_old_release = np.load(f"results/column{col}_release_q.npy")
    _, R_aligned = fk(q_old_aligned)
    _, R_release = fk(q_old_release)

    # Release: token centre over the column, bottom edge at board top.
    token_target = np.array([x, board.y, board.release_z])
    release_site = token_target - R_release @ rel_p
    q_release = solve(q_old_release, release_site, R_release)

    aligned_site = np.array([
        x, HOVER_Y, release_site[2] + LEGACY_HOVER_ABOVE_RELEASE
    ])
    q_aligned = solve(q_old_aligned, aligned_site, R_aligned)

    q_hover = q_aligned.copy()
    q_hover[5] -= WRIST_ALIGN
    if np.any(q_hover < arm.lo) or np.any(q_hover > arm.hi):
        raise RuntimeError(f"Column {col}: hover outside joint limits")

    place_token(q_release)
    tok = d.geom_xpos[token_gid]
    axis = d.geom_xmat[token_gid].reshape(3, 3)[:, 2]
    print("  release token:", np.round(tok, 4),
          f"XY err {np.linalg.norm(tok[:2]-token_target[:2])*1000:.2f} mm,",
          f"face tilt {np.degrees(np.arccos(min(1, abs(axis[1])))):.2f} deg")

    ok &= collisions(legacy["via"], q_hover, "waypoint -> hover")
    ok &= collisions(q_hover, q_aligned, "hover -> aligned")
    ok &= collisions(q_aligned, q_release, "aligned -> release")

    np.save(OUT / f"column{col}_aligned_hover_q.npy", q_aligned)
    np.save(OUT / f"column{col}_release_q.npy", q_release)
    rows.append((col, "hover", *q_hover))

with open(OUT / "reach_sweep.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["column", "pose"] + [f"q{i+1}" for i in range(6)])
    w.writerows(rows)

print("\nSaved poses to", OUT)
if not ok:
    print("CHECK: one or more segments have contacts (see above).")
    raise SystemExit(1)
print("PASS: all segments collision-free.")
