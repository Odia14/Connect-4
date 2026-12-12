"""Test two gravity-driven tokens in each measured-board column."""

import numpy as np
import mujoco

SCENE = "models/connect4_ur10e_real_aligned.xml"
PITCH = 0.033
DIAMETER = 0.03032
TABLE_Z = 0.750

def run_column(col):
    # Independent simulation for every column.
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)

    # Disable every stored pool token initially.
    for i in range(m.nbody):
        name = m.body(i).name or ""
        if name.startswith("red_token_piece"):
            m.body_gravcomp[i] = 1.0

    for i in range(m.ngeom):
        name = m.geom(i).name or ""
        if name.startswith("red_token_geom_piece"):
            m.geom_contype[i] = 0
            m.geom_conaffinity[i] = 0

    tokens = []
    for n in (0, 1):
        name = f"red_token_geom_piece{n:02d}"
        gid = m.geom(name).id
        bid = int(m.geom_bodyid[gid])
        jid = int(m.body_jntadr[bid])

        assert m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE

        qadr = int(m.jnt_qposadr[jid])
        vadr = int(m.jnt_dofadr[jid])
        tokens.append((gid, bid, qadr, vadr))

    mujoco.mj_forward(m, d)

    board = d.xpos[m.body("connect4_board").id].copy()
    x = board[0] + (col - 3) * PITCH
    y = board[1]
    top = board[2] + 0.106
    bottom = board[2] - 0.106

    def position(token, z):
        gid, bid, qa, va = token
        d.qpos[qa:qa+3] = [x, y, z]
        d.qvel[va:va+6] = 0

    def release(token):
        gid, bid, qa, va = token
        m.body_gravcomp[bid] = 0.0
        m.geom_contype[gid] = 1
        m.geom_conaffinity[gid] = 1

    def simulate(seconds):
        steps = round(seconds / m.opt.timestep)
        for _ in range(steps):
            mujoco.mj_step(m, d)

    # First token.
    position(tokens[0], top + 0.045)
    release(tokens[0])
    simulate(1.2)

    # Second token.
    position(tokens[1], top + 0.080)
    release(tokens[1])
    mujoco.mj_forward(m, d)
    simulate(1.2)

    if col == 0:
        print("\n=== COLUMN 1 STABILITY CHECK ===")

        for label in ("After 1.2 s", "After 2.2 s", "After 3.2 s"):
            if label != "After 1.2 s":
                simulate(1.0)

            print(label)
            for n, (gid, bid, qa, va) in enumerate(tokens):
                linear = np.linalg.norm(d.qvel[va:va+3])
                angular = np.linalg.norm(d.qvel[va+3:va+6])
                print(
                    f"Token {n+1}:",
                    "linear m/s =", round(float(linear), 6),
                    "angular rad/s =", round(float(angular), 6),
                    "Z =", round(float(d.geom_xpos[gid, 2]), 6)
                )

    results = []
    for gid, bid, qa, va in tokens:
        pos = d.geom_xpos[gid].copy()
        speed = float(np.linalg.norm(d.qvel[va:va+6]))
        axis = d.geom_xmat[gid].reshape(3, 3)[:, 2]
        results.append((pos, speed, axis))

    p1, v1, a1 = results[0]
    p2, v2, a2 = results[1]

    separation = abs(p2[2] - p1[2])
    x_error = max(abs(p1[0]-x), abs(p2[0]-x))
    y_error = max(abs(p1[1]-y), abs(p2[1]-y))

    passed = (
        bottom < p1[2] < top
        and bottom < p2[2] < top
        and p2[2] > p1[2]
        and abs(separation-DIAMETER) < 0.002
        and x_error < 0.004
        and y_error < 0.003
        and max(v1, v2) < 0.03
        and abs(a1[1]) > 0.98
        and abs(a2[1]) > 0.98
    )

    if col == 6:
        print("\n=== COLUMN 7 DIAGNOSTICS ===")
        print("Target X:", round(x, 6))
        print("Token 1 position:", np.round(p1, 6))
        print("Token 2 position:", np.round(p2, 6))
        print("Token 1 axis:", np.round(a1, 5))
        print("Token 2 axis:", np.round(a2, 5))

        print("\nFinal active contacts:")
        for i in range(d.ncon):
            contact = d.contact[i]
            n1 = m.geom(contact.geom1).name
            n2 = m.geom(contact.geom2).name
            if (
                "piece00" in n1 or "piece01" in n1
                or "piece00" in n2 or "piece01" in n2
            ):
                print(
                    n1, "<->", n2,
                    "distance:", round(contact.dist, 6)
                )

    return {
        "col": col+1,
        "separation": separation*1000,
        "x_error": x_error*1000,
        "speed": max(v1, v2),
        "z1": p1[2]-TABLE_Z,
        "z2": p2[2]-TABLE_Z,
        "passed": passed,
    }

print("\n=== UR10e MEASURED BOARD: ALL 7 COLUMNS ===")
print("Col | Gap mm | X drift mm | Max speed | Result")
print("-"*54)

results = []
for col in range(7):
    try:
        r = run_column(col)
        results.append(r)
        print(
            f"{r['col']:3d} | "
            f"{r['separation']:6.3f} | "
            f"{r['x_error']:10.3f} | "
            f"{r['speed']:9.5f} | "
            f"{'PASS' if r['passed'] else 'FAIL'}",
            flush=True
        )
    except Exception as e:
        print(f"{col+1:3d} | ERROR: {e}", flush=True)

passed = sum(r["passed"] for r in results)
print("-"*54)
print(f"RESULT: {passed}/7 columns passed")

if passed != 7:
    raise SystemExit(1)
