"""Pickup and column release poses for the REAL-measurement board scene.

Kinematic only (nothing is stepped, nothing moves). Reads everything from the
scene built by src/build_real_cell_scene.py, so it follows the sheet values
automatically. Writes to results_real/, never to results/ (those poses are
for the old simulated board).

    PYTHONPATH=src python src/generate_real_release_poses.py \
        [--model models/connect4_real_final_board.xml] [--out results_real]

The scenes are in the REAL UR12e joint convention (base turned so pan = 0
points at the board, see build_real_cell_scene.face_board), so the angles
saved here are the real robot's joint angles: no pan offset. Do not set
ARM=ur10e. Among all converged solutions the one nearest the real Home pose
is kept, so every pose is a short move from Home on the same arm branch.

Method (same idea as generate_column_release_poses.py, without its sim
constants):
  1. Pickup: IK for grasp_site 2 mm below the token's top edge, keeping the
     HOME gripper orientation (tool down, fingers close along world X). The
     carried token's pose relative to the gripper is calibrated there, and
     at that orientation the token's normal lies along world Y, which is also
     the slot normal, so the same orientation is kept at the board.
  2. For each column: carry the token to its release spot (token centre at
     the entry height + token radius, i.e. its lowest point at the entry,
     centred on the slot) with full 6D IK, then solve a 100 mm hover above
     it and descend in 10 mm steps from that hover (each step seeded by the
     last, so the path is a straight vertical line).
  3. A pose passes only if IK converges to < 0.3 mm in x/y and the token
     normal is within 1 deg of Y, with no contact between the arm, carried
     token and board/table/holder anywhere on the hover-to-release descent.
"""
import argparse
import csv
import os
from pathlib import Path

import mujoco
import numpy as np

from robot_common import HOME, Arm

HOVER = 0.10          # m above the release pose
DESCENT_STEP = 0.010  # m
GRASP_BELOW_TOP = 0.002
SANE_LIMIT = np.radians(200)
IGNORE = {frozenset(("red_token", "token_holder"))}


def orient_err(R, Rd):
    return 0.5 * sum(np.cross(R[:, i], Rd[:, i]) for i in range(3))


class Solver:
    def __init__(self, model_path):
        self.m = mujoco.MjModel.from_xml_path(model_path)
        self.d = mujoco.MjData(self.m)
        self.arm = Arm(self.m)
        self.sid = self.m.site("grasp_site").id
        self.jp = np.zeros((3, self.m.nv))
        self.jr = np.zeros((3, self.m.nv))
        self.arm.set_q(self.d, HOME)
        mujoco.mj_forward(self.m, self.d)
        self.R_home = self.d.site_xmat[self.sid].reshape(3, 3).copy()
        tj = self.m.joint("red_token_freejoint")
        self.tq = int(tj.qposadr[0])
        self.tv = int(tj.dofadr[0])
        self.tbody = int(tj.bodyid[0])
        self.rel_p = self.rel_R = None

    def ik(self, target, q0, tol=2e-4, iters=2500):
        m, d, arm = self.m, self.d, self.arm
        q = q0.copy()
        for _ in range(iters):
            arm.set_q(d, q)
            mujoco.mj_forward(m, d)
            ep = target - d.site_xpos[self.sid]
            er = orient_err(d.site_xmat[self.sid].reshape(3, 3), self.R_home)
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < 3e-3:
                # reject solutions that wind a joint far round (e.g. wrist 1
                # at -333 deg): they are valid IK but not usable paths
                return q, bool(np.all(np.abs(q) <= SANE_LIMIT))
            mujoco.mj_jacSite(m, d, self.jp, self.jr, self.sid)
            J = np.vstack([self.jp[:, arm.vidx], 0.5 * self.jr[:, arm.vidx]])
            e = np.concatenate([ep, 0.5 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.04 ** 2 * np.eye(6), e)
            pk = np.abs(dq).max()
            if pk > 0.1:
                dq *= 0.1 / pk
            q = np.clip(q + dq, arm.lo, arm.hi)
        return q, False

    def attach(self, q):
        """Put the token in the gripper for configuration q."""
        m, d = self.m, self.d
        self.arm.set_q(d, q)
        mujoco.mj_forward(m, d)
        R = d.site_xmat[self.sid].reshape(3, 3)
        p = d.site_xpos[self.sid]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (R @ self.rel_R).reshape(9))
        d.qpos[self.tq:self.tq + 3] = p + R @ self.rel_p
        d.qpos[self.tq + 3:self.tq + 7] = quat
        d.qvel[self.tv:self.tv + 6] = 0
        mujoco.mj_forward(m, d)

    def bad_contacts(self, tol=1e-5):
        m, d = self.m, self.d
        out = {}
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= -tol:
                continue
            b1 = m.body(int(m.geom_bodyid[c.geom1])).name
            b2 = m.body(int(m.geom_bodyid[c.geom2])).name
            if frozenset((b1, b2)) in IGNORE:
                continue
            g1 = m.geom(c.geom1).name or b1
            g2 = m.geom(c.geom2).name or b2
            k = "<->".join(sorted((g1, g2)))
            out[k] = max(out.get(k, 0), -c.dist * 1e3)
        return out

    def quality(self, q):
        m, d, arm = self.m, self.d, self.arm
        arm.set_q(d, q)
        mujoco.mj_forward(m, d)
        mujoco.mj_jacSite(m, d, self.jp, self.jr, self.sid)
        J = np.vstack([self.jp[:, arm.vidx], self.jr[:, arm.vidx]])
        sig = np.linalg.svd(J, compute_uv=False)[-1]
        fin = np.isfinite(arm.lo)
        margin = np.min(np.minimum(q - arm.lo, arm.hi - q)[fin])
        return sig, np.degrees(margin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/connect4_real_final_board.xml")
    ap.add_argument("--out", default="results_real")
    ap.add_argument("--seeds", type=int, default=60)
    a = ap.parse_args()
    if os.environ.get("ARM", "").lower() == "ur10e":
        raise SystemExit("unset ARM: the real-cell scenes use the real UR12e "
                         "joint convention and Home pose")
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    S = Solver(a.model)
    m, d = S.m, S.d
    rng = np.random.default_rng(0)
    seeds = [HOME] + [np.clip(HOME + rng.normal(0, 0.8, 6), S.arm.lo,
                              S.arm.hi) for _ in range(a.seeds)]

    # ---- pickup -------------------------------------------------------
    tok = d.geom("red_token_geom").xpos.copy()
    r = float(m.geom("red_token_geom").size[0])
    grasp_pos = np.array([tok[0], tok[1], tok[2] + r - GRASP_BELOW_TOP])
    q_calib = None
    for s0 in seeds:
        q, ok = S.ik(grasp_pos, s0)
        if ok:
            q_calib = q
            break
    if q_calib is None:
        raise SystemExit("no IK solution for the grasp pose")

    # calibrate the carried token against the gripper at the grasp pose
    S.arm.set_q(d, q_calib)
    mujoco.mj_forward(m, d)
    Rg = d.site_xmat[S.sid].reshape(3, 3).copy()
    S.rel_p = Rg.T @ (d.xpos[S.tbody] - d.site_xpos[S.sid])
    S.rel_R = Rg.T @ d.xmat[S.tbody].reshape(3, 3)

    # ---- board numbers read from the scene ---------------------------
    entry_z = float(d.geom("channel_front").xpos[2]
                    + m.geom("channel_front").size[2])
    rows = []
    print(f"pickup token {np.round(tok, 4)}; entry height {entry_z:.4f} m; "
          f"release token centre z {entry_z + r:.4f} m")
    print(f"{'col':>3s} {'x':>7s} {'xy err mm':>9s} {'tilt':>5s} {'sig_min':>7s}"
          f" {'margin':>7s} {'':>9s}  result")
    prev = q_calib
    for col in range(1, 8):
        site = d.site(f"column_target_{col - 1}").xpos
        centre = np.array([site[0], site[1], entry_z + r])
        # site target so that the CARRIED TOKEN centre lands on `centre`
        tgt_site = lambda c, R: c - R @ S.rel_p   # noqa: E731
        R_t = S.R_home
        best = None
        for s in [prev] + seeds:
            qh, ok = S.ik(tgt_site(centre + [0, 0, HOVER], R_t), s)
            if not ok:
                continue
            # descend in straight 10 mm steps, token attached, checking hits
            steps = int(round(HOVER / DESCENT_STEP))
            q, hits, good = qh, {}, True
            S.attach(q)
            for k in list(S.bad_contacts().items()):
                hits[k[0]] = k[1]
            path = [q]
            for i in range(1, steps + 1):
                z = HOVER - i * DESCENT_STEP
                q, ok2 = S.ik(tgt_site(centre + [0, 0, z], R_t), q)
                if not ok2:
                    good = False
                    break
                S.attach(q)
                for kk, v in S.bad_contacts().items():
                    hits[kk] = max(hits.get(kk, 0), v)
                path.append(q)
            if not good:
                continue
            sig = min(S.quality(p)[0] for p in path)
            key = (bool(hits), np.linalg.norm(qh - HOME), -sig)
            if best is None or key < best[0]:
                best = (key, qh, q, hits, path)
        if best is None:
            print(f"{col:3d}  NO SOLUTION")
            rows.append([col, "", "", "", "", "", "no solution"])
            continue
        _, qh, qr, hits, path = best
        S.attach(qr)
        tok_c = d.geom("red_token_geom").xpos.copy()
        normal = d.geom("red_token_geom").xmat.reshape(3, 3)[:, 2].copy()
        xy = np.linalg.norm(tok_c[:2] - centre[:2]) * 1e3
        tilt = np.degrees(np.arccos(np.clip(abs(normal[1]), 0, 1)))
        sig, mar = S.quality(qr)
        sigmin = min(S.quality(p)[0] for p in path)
        ok = xy < 0.3 and tilt < 1.0 and not hits
        swing = 0.0  # filled in once the pickup poses are known
        print(f"{col:3d} {centre[0]:7.3f} {xy:9.3f} {tilt:5.2f} "
              f"{sigmin:7.3f} {mar:6.0f}d {swing:8.0f}d  "
              f"{'PASS' if ok else 'FAIL ' + str(hits)}")
        rows.append([col, f"{xy:.3f}", f"{tilt:.2f}", f"{sigmin:.3f}",
                     f"{mar:.1f}", f"{swing:.0f}", "pass" if ok else
                     "fail " + ";".join(f"{k}={v:.2f}mm"
                                        for k, v in hits.items())])
        if ok:
            np.save(out / f"column{col}_aligned_hover_q.npy", qh)
            np.save(out / f"column{col}_release_q.npy", qr)
            prev = qh

    # ---- pickup poses, on the arm branch nearest the real Home pose ----
    hovers = {c: np.load(out / f"column{c}_aligned_hover_q.npy")
              for c in range(1, 8)
              if (out / f"column{c}_aligned_hover_q.npy").exists()}
    if not hovers:
        raise SystemExit("no column passed, cannot choose a pickup branch")
    q_pre = None
    for s0 in seeds:
        q, ok = S.ik(grasp_pos + [0, 0, HOVER], s0)
        if ok and (q_pre is None
                   or np.linalg.norm(q - HOME) < np.linalg.norm(q_pre - HOME)):
            q_pre = q
    if q_pre is None:
        raise SystemExit("no pregrasp pose on the column branch")
    q, path_down, hit_pick = q_pre, [q_pre], {}
    for i in range(1, int(round(HOVER / DESCENT_STEP)) + 1):
        q, ok = S.ik(grasp_pos + [0, 0, HOVER - i * DESCENT_STEP], q)
        if not ok:
            raise SystemExit("pickup descent lost the IK solution")
        S.arm.set_q(d, q)
        mujoco.mj_forward(m, d)
        for kk, v in S.bad_contacts().items():
            hit_pick[kk] = max(hit_pick.get(kk, 0), v)
        path_down.append(q)
    q_grasp = q
    np.save(out / "pickup_edge_pregrasp_q.npy", q_pre)
    np.save(out / "pickup_edge_grasp_q.npy", q_grasp)
    sig_p = min(S.quality(p)[0] for p in path_down)
    mar_p = min(S.quality(p)[1] for p in path_down)
    print(f"\npickup: pregrasp {np.degrees(q_pre).round(0)} deg, grasp "
          f"{np.degrees(q_grasp).round(0)} deg\n        sig_min {sig_p:.3f}, "
          f"limit margin {mar_p:.0f} deg, contacts "
          f"{hit_pick or 'none'}")

    # transit with the token in the gripper: straight joint path from the
    # pickup pregrasp (lifted straight up from the grasp) to each hover
    print("\ntransit pregrasp -> column hover, token carried:")
    for c, qh in hovers.items():
        worst, hits = 0.0, {}
        for t in np.linspace(0, 1, 120):
            S.attach((1 - t) * q_pre + t * qh)
            for kk, v in S.bad_contacts().items():
                hits[kk] = max(hits.get(kk, 0), v)
        sw = np.degrees(np.abs(qh - q_pre).max())
        print(f"  col{c}: biggest joint move {sw:4.0f} deg, "
              f"{'clear' if not hits else 'HITS ' + str(hits)}")
        for row in rows:
            if row[0] == c:
                row[5] = f"{sw:.0f}"
                if hits:
                    row[6] += " transit:" + ";".join(hits)

    with open(out / "release_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["column", "token_xy_err_mm", "token_tilt_deg",
                    "min_sigma_min", "limit_margin_deg",
                    "max_joint_move_pregrasp_to_hover_deg", "result"])
        w.writerows(rows)
    print(f"\nSaved to {out}/ (model {a.model})")


if __name__ == "__main__":
    main()
