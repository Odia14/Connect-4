"""IK reach sweep: can the arm reach all 7 columns, tool pointing down?

    python src/reach_sweep.py --model models/connect4_full_scene.xml

For each column site it solves hover and release poses with damped least
squares (position + tool-axis-down; rotation about the tool axis is free),
seeded by continuation from the previous solution so all poses stay on one
IK branch. Prints a table and writes results/reach_sweep.csv.
No dynamics are stepped: this is pure kinematics plus a contact check.
"""
import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np

from robot_common import HOME, Arm, ensure_tool_site

Z_DOWN = np.array([0.0, 0.0, -1.0])


def axis_error(z, z_des):
    """Rotation vector that rotates z onto z_des (handles anti-parallel)."""
    c = np.cross(z, z_des)
    s = np.linalg.norm(c)
    ang = np.arctan2(s, np.dot(z, z_des))
    if s < 1e-9:
        if np.dot(z, z_des) > 0:
            return np.zeros(3)
        perp = np.cross(z, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(z, [0.0, 1.0, 0.0])
        return perp / np.linalg.norm(perp) * np.pi
    return c / s * ang


def kin(model, data, arm, q):
    data.qpos[arm.qidx] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


def solve_ik(model, data, arm, site_id, target, q_init, iters=300,
             tol_pos=1e-4, tol_rot=2e-3, lam=0.05, step_max=0.25, w_rot=0.5):
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    q = q_init.copy()
    for _ in range(iters):
        kin(model, data, arm, q)
        e_p = target - data.site_xpos[site_id]
        z = data.site_xmat[site_id].reshape(3, 3)[:, 2]
        e_r = axis_error(z, Z_DOWN)
        if np.linalg.norm(e_p) < tol_pos and np.linalg.norm(e_r) < tol_rot:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        J = np.vstack([jacp[:, arm.vidx], w_rot * jacr[:, arm.vidx]])
        err = np.concatenate([e_p, w_rot * e_r])
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), err)
        peak = np.max(np.abs(dq))
        if peak > step_max:
            dq *= step_max / peak
        q = np.clip(q + dq, arm.lo, arm.hi)

    kin(model, data, arm, q)
    e_p = target - data.site_xpos[site_id]
    z = data.site_xmat[site_id].reshape(3, 3)[:, 2]
    pos_err = np.linalg.norm(e_p)
    tilt = np.degrees(np.linalg.norm(axis_error(z, Z_DOWN)))
    ok = pos_err < 1e-3 and tilt < 0.5
    return q, ok, pos_err, tilt


def contact_pairs(model, data, arm, q):
    """Sorted list of body-pair names currently in contact at config q."""
    data.qpos[arm.qidx] = q
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    pairs = set()
    for i in range(data.ncon):
        c = data.contact[i]
        b1 = model.body(model.geom_bodyid[c.geom1]).name
        b2 = model.body(model.geom_bodyid[c.geom2]).name
        pairs.add(f"{b1}<->{b2}")
    return sorted(pairs)


def total_penetration(model, data):
    """Sum of penetration depths (m) over current contacts. Call after
    contact_pairs() so data holds the contacts for that configuration."""
    return float(sum(max(0.0, -data.contact[i].dist)
                     for i in range(data.ncon)))


def quality(model, data, arm, site_id, q):
    """sigma_min of the 6x6 Jacobian, joint-limit margin, contact list."""
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    kin(model, data, arm, q)
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    J = np.vstack([jacp[:, arm.vidx], jacr[:, arm.vidx]])
    sigma_min = np.linalg.svd(J, compute_uv=False)[-1]
    finite = np.isfinite(arm.lo)
    margin = np.min(np.minimum(q - arm.lo, arm.hi - q)[finite]) \
        if finite.any() else np.inf
    pairs = contact_pairs(model, data, arm, q)
    return sigma_min, margin, pairs


def best_solution(model, data, arm, site_id, target, seeds, ref):
    """Try every seed. Success = IK converged. Rank successes by:
       1. collision-free first (no contacts at all),
       2. otherwise least total penetration depth (graze beats deep),
       3. then fewest contacting pairs,
       4. then closest to `ref` (keeps the IK branch consistent)."""
    best = None
    for s in seeds:
        q, ok, pe, tilt = solve_ik(model, data, arm, site_id, target, s)
        if not ok:
            continue
        pairs = contact_pairs(model, data, arm, q)
        pen = total_penetration(model, data)
        key = (len(pairs) > 0, pen, len(pairs), np.linalg.norm(q - ref))
        if best is None or key < best[0]:
            best = (key, q, pe, tilt)
    if best is None:  # report the least-bad attempt from the first seed
        q, ok, pe, tilt = solve_ik(model, data, arm, site_id, target, seeds[0])
        return q, False, pe, tilt
    return best[1], True, best[2], best[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/connect4_full_scene.xml")
    ap.add_argument("--tool-length", type=float, default=0.15,
                    help="m beyond the flange to where the token sits")
    ap.add_argument("--hover", type=float, default=0.10,
                    help="m above the column site for the hover pose")
    ap.add_argument("--release", type=float, default=0.0,
                    help="m above the column site for the release pose")
    ap.add_argument("--target-y", type=float, default=None,
                    help="override world y of all targets (see notes)")
    ap.add_argument("--site-prefix", default="column_target")
    ap.add_argument("--seeds", type=int, default=30,
                    help="random IK restarts per pose (finds other branches)")
    ap.add_argument("--flange-t", type=float, default=0.0,
                    help="flange position along wrist_3 joint axis (m); "
                         "0.0 verified from tool0 in models/ur12e.urdf")
    ap.add_argument("--tool-sign", type=float, default=1.0,
                    help="+1 or -1: tool direction along the joint axis "
                         "(+1 verified from the URDF)")
    args = ap.parse_args()

    model_path, tool_name = ensure_tool_site(
        args.model, args.tool_length,
        flange_t=args.flange_t, sign=args.tool_sign)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    arm = Arm(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tool_name)

    arm.set_q(data, HOME)
    mujoco.mj_forward(model, data)
    cols = [i for i in range(model.nsite)
            if (model.site(i).name or "").startswith(args.site_prefix)]
    if len(cols) != 7:
        raise SystemExit(f"expected 7 '{args.site_prefix}*' sites, "
                         f"found {len(cols)}")
    cols.sort(key=lambda i: data.site_xpos[i][0])
    col_pos = [data.site_xpos[i].copy() for i in cols]
    if args.target_y is not None:
        for p in col_pos:
            p[1] = args.target_y

    kin(model, data, arm, HOME)
    print(f"\nHome tool position {np.round(data.site_xpos[site_id], 3)}, "
          f"tool z-axis {np.round(data.site_xmat[site_id].reshape(3,3)[:,2], 2)}"
          " (want ~[0 0 -1] if home is tool-down)")

    rng = np.random.default_rng(0)
    extra = [np.clip(HOME + rng.normal(0, 0.9, 6), arm.lo, arm.hi)
             for _ in range(args.seeds)]

    # Structured seeds: base turned toward each side. The board is behind the
    # robot (home faces +x), so pan = +-pi is the natural branch; plain
    # perturbations of HOME almost never reach it.
    structured = []
    for pan in (np.pi, -np.pi, np.pi / 2, -np.pi / 2):
        s0 = HOME.copy()
        s0[0] = pan
        structured.append(np.clip(s0, arm.lo, arm.hi))

    rows, prev = [], HOME.copy()
    print(f"\n{'col':>3s} {'pose':8s} {'x':>7s} {'y':>7s} {'z':>7s} "
          f"{'pos err mm':>10s} {'tilt deg':>8s} {'sig_min':>8s} "
          f"{'lim margin':>10s} {'max dq':>7s}  contacts")
    for ci, p in enumerate(col_pos, start=1):
        for pose, dz in (("hover", args.hover), ("release", args.release)):
            target = p + np.array([0.0, 0.0, dz])
            seeds = [prev] + [HOME] + structured + extra
            q, ok, pe, tilt = best_solution(model, data, arm, site_id,
                                            target, seeds, prev)
            sig, margin, pairs = quality(model, data, arm, site_id, q)
            dq = np.max(np.abs(q - prev))
            flag = "" if ok else "  <-- NO SOLUTION"
            if ok and pairs:
                flag = "  <-- COLLIDES"
            print(f"{ci:3d} {pose:8s} {target[0]:7.3f} {target[1]:7.3f} "
                  f"{target[2]:7.3f} {pe * 1e3:10.3f} {tilt:8.2f} "
                  f"{sig:8.3f} {np.degrees(margin):9.1f}d {dq:7.2f}  "
                  f"{','.join(pairs) or '-'}{flag}")
            rows.append([ci, pose, *target, pe * 1e3, tilt, sig,
                         np.degrees(margin), dq, int(ok), ";".join(pairs),
                         *q])
            if ok:
                prev = q

    out = Path("results")
    out.mkdir(exist_ok=True)
    with open(out / "reach_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["column", "pose", "x", "y", "z", "pos_err_mm", "tilt_deg",
                    "sigma_min", "limit_margin_deg", "max_dq_from_prev",
                    "ok", "contacts"] + [f"q{i + 1}" for i in range(6)])
        w.writerows(rows)
    n_ok = sum(r[-8] for r in rows)  # the 'ok' column
    print(f"\n{n_ok}/{len(rows)} poses solved. Saved results/reach_sweep.csv")
    print("Rules of thumb: sig_min < ~0.05 = near singular; lim margin < ~10 "
          "deg = uncomfortable; any contact other than excluded pairs needs a "
          "look; a max dq > ~2 rad between neighbours means a branch flip.")


if __name__ == "__main__":
    main()
