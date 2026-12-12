"""Reusable UR10e Connect-4 controller.

Uses one MuJoCo model/data instance across multiple moves.
Grasping is virtual. Previous pieces are represented visually.
"""

import time
import mujoco
import numpy as np

from robot_common import (
    Arm, TORQUE_LIMITS, configure_dynamics, min_jerk
)
from run_columns import load_poses
from test_ur12e_gravcomp import torque_command


class Connect4RobotController:
    def __init__(
        self,
        model_path="models/connect4_ur10e_persistent_game.xml",
        viewer=None,
        pose_dir="results",
    ):
        self.pose_dir = pose_dir
        self.m = mujoco.MjModel.from_xml_path(model_path)
        self.m.opt.timestep = 0.0005
        self.m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

        self.d = mujoco.MjData(self.m)
        self.arm = Arm(self.m)
        configure_dynamics(self.m, self.d, self.arm)

        self.viewer = viewer
        self.q_pre = np.load(f"{pose_dir}/pickup_edge_pregrasp_q.npy")
        self.q_grasp = np.load(f"{pose_dir}/pickup_edge_grasp_q.npy")
        self.q_via = np.load(f"{pose_dir}/transport_waypoint_q.npy")
        self.poses = load_poses(f"{pose_dir}/reach_sweep.csv")

        self.site = self.m.site("grasp_site").id
        self.joint = self.m.joint("red_token_freejoint")
        self.qadr = int(self.joint.qposadr[0])
        self.vadr = int(self.joint.dofadr[0])
        self.token_body = int(self.joint.bodyid[0])
        self.token_geom = self.m.geom("red_token_geom")

        self.left_act = self.m.actuator("hande_left_control").id
        self.right_act = self.m.actuator("hande_right_control").id

        self.arm.set_q(self.d, self.q_pre)
        self.d.ctrl[self.left_act] = 0.0
        self.d.ctrl[self.right_act] = 0.0
        mujoco.mj_forward(self.m, self.d)

        self.token_start = self.d.qpos[
            self.qadr:self.qadr+7
        ].copy()

        self.attached = False
        self.rel_pos = None
        self.rel_rot = None
        self.saturated = 0

    def update_token(self):
        if not self.attached:
            return

        m, d = self.m, self.d
        mujoco.mj_forward(m, d)

        R = d.site_xmat[self.site].reshape(3, 3).copy()
        p = d.site_xpos[self.site].copy()

        d.qpos[self.qadr:self.qadr+3] = (
            p + R @ self.rel_pos
        )

        quat = np.zeros(4)
        mujoco.mju_mat2Quat(
            quat, (R @ self.rel_rot).reshape(9)
        )
        d.qpos[self.qadr+3:self.qadr+7] = quat
        d.qvel[self.vadr:self.vadr+6] = 0.0
        mujoco.mj_forward(m, d)

    def step(self, qd, dqd, ddqd):
        m, d = self.m, self.d

        mujoco.mj_step1(m, d)
        tau = torque_command(
            m, d, self.arm, "ctc", qd, dqd, ddqd
        )

        if np.any(np.abs(tau) > TORQUE_LIMITS):
            self.saturated += 1

        d.ctrl[self.arm.aidx] = np.clip(
            tau, -TORQUE_LIMITS, TORQUE_LIMITS
        )

        mujoco.mj_step2(m, d)
        self.update_token()

        if not np.all(np.isfinite(d.qpos)):
            raise RuntimeError("Non-finite simulation state")

    def sync(self, k):
        if self.viewer is not None and k % 40 == 0:
            if not self.viewer.is_running():
                raise RuntimeError("Viewer closed during robot motion")
            self.viewer.sync()
            time.sleep(self.m.opt.timestep * 40)

    def hold(self, q, duration):
        zero = np.zeros(6)
        n = round(duration / self.m.opt.timestep)

        for k in range(n):
            self.step(q, zero, zero)
            self.sync(k)

    def move(self, label, target, duration=2.0):
        start = self.arm.q(self.d)
        print(f"\n=== {label} ===", flush=True)

        dt = self.m.opt.timestep
        n = round((duration + 0.4) / dt)

        for k in range(n):
            qd, dqd, ddqd = min_jerk(
                start, target, k*dt, duration
            )
            self.step(qd, dqd, ddqd)
            self.sync(k)

            if k > 0 and k % max(1, n // 4) == 0:
                print(
                    f"  Motion progress: {100*k/n:.0f}%",
                    flush=True
                )

        error = np.max(np.abs(self.arm.q(self.d) - target))
        print("Final joint error:", round(error, 6), "rad")

        if error > 0.02:
            raise RuntimeError(
                f"{label}: tracking error {error:.6f} rad"
            )

    def set_fingers(self, closed, pose):
        n = round(0.6 / self.m.opt.timestep)
        zero = np.zeros(6)

        for k in range(n):
            u = (k+1)/n
            value = 0.0073 * (u if closed else 1-u)
            self.d.ctrl[self.left_act] = value
            self.d.ctrl[self.right_act] = value

            self.step(pose, zero, zero)
            self.sync(k)

    def attach_token(self):
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)

        R = d.site_xmat[self.site].reshape(3, 3).copy()
        p = d.site_xpos[self.site].copy()
        token_p = d.xpos[self.token_body].copy()
        token_R = d.xmat[
            self.token_body
        ].reshape(3, 3).copy()

        self.rel_pos = R.T @ (token_p-p)
        self.rel_rot = R.T @ token_R

        self.token_geom.contype = 0
        self.token_geom.conaffinity = 0
        self.attached = True

    def release_token(self, pose):
        self.set_fingers(False, pose)
        self.attached = False

        self.d.qvel[self.vadr:self.vadr+6] = 0.0
        self.token_geom.contype = 1
        self.token_geom.conaffinity = 1
        mujoco.mj_forward(self.m, self.d)

    def reset_pickup_token(self):
        """Prepare the reusable token for the next robot turn."""
        self.attached = False
        self.d.qpos[
            self.qadr:self.qadr+7
        ] = self.token_start

        self.d.qvel[
            self.vadr:self.vadr+6
        ] = 0.0

        self.token_geom.contype = 1
        self.token_geom.conaffinity = 1
        mujoco.mj_forward(self.m, self.d)

    def place(self, column, row=0, player_color=None):
        """Execute one move using a persistent simulation.

        column: physical column 1-7
        row: logical game row 0-5

        For row > 0, the final stack is visual-only.
        """
        if column not in range(1, 8):
            raise ValueError("Column must be 1 through 7")
        if row not in range(6):
            raise ValueError("Row must be 0 through 5")

        q_board = self.poses[(column, "hover")]
        q_aligned = np.load(
            f"results/column{column}_aligned_hover_q.npy"
        )
        q_release = np.load(
            f"results/column{column}_release_q.npy"
        )

        if player_color is None:
            player_color = [1.0, 0.85, 0.0, 1.0]

        self.token_geom.rgba[:] = player_color

        print(
            f"\n>>> ROBOT MOVE: COLUMN {column}, ROW {row+1}",
            flush=True
        )

        zero = np.zeros(6)
        self.hold(self.q_pre, 0.5)

        self.move("DESCEND TO TOKEN", self.q_grasp)
        self.set_fingers(True, self.q_grasp)
        self.attach_token()

        self.move("LIFT TOKEN", self.q_pre)
        self.move("TRANSPORT VIA WAYPOINT", self.q_via)
        self.move("MOVE ABOVE BOARD", q_board)
        self.move("ALIGN WRIST", q_aligned)
        self.move("CONTROLLED DESCENT", q_release)

        if row == 0:
            self.release_token(q_release)

            max_pen = 0.0
            n = round(1.5 / self.m.opt.timestep)

            for k in range(n):
                self.step(q_release, zero, zero)
                for i in range(self.d.ncon):
                    c = self.d.contact[i]
                    if self.token_geom.id in (c.geom1, c.geom2):
                        max_pen = max(
                            max_pen, max(0, -c.dist)*1000
                        )
                self.sync(k)

            expected_x = -0.435 + (column-1)*0.045
            final = self.d.geom_xpos[
                self.token_geom.id
            ].copy()
            speed = np.linalg.norm(
                self.d.qvel[self.vadr:self.vadr+3]
            )
            print("Physical token final:", np.round(final, 5))
            print("Final speed:", round(speed, 5))
            print("Peak penetration (mm):", round(max_pen, 3))

            if not (
                abs(final[0]-expected_x) < 0.003
                and abs(final[1]) < 0.004
                and 1.02 < final[2] < 1.05
                and speed < 0.05
            ):
                raise RuntimeError(
                    "Physical token placement check failed"
                )
        else:
            print(
                "Stacked placement uses visual token "
                "(no physical gravity stacking)."
            )
            self.set_fingers(False, q_release)
            self.attached = False

        self.move("RETREAT ABOVE BOARD", q_aligned)

        # Remove the reusable physical token from the board
        # before returning to the pickup station.
        self.token_geom.contype = 0
        self.token_geom.conaffinity = 0
        self.token_geom.rgba[3] = 0.0

        self.move("RETURN TO BOARD HOVER", q_board)
        self.move("RETURN VIA WAYPOINT", self.q_via)
        self.move("RETURN TO PRE-GRASP", self.q_pre)

        # A visual token now represents the completed move.
        geom = self.m.geom(
            f"game_token_r{row}_c{column-1}"
        )
        self.m.geom_rgba[geom.id] = player_color

        self.reset_pickup_token()
        self.token_geom.rgba[3] = 1.0

        if self.viewer is not None:
            self.viewer.sync()

        print(
            f"COMPLETE: column {column}, row {row+1}",
            flush=True
        )

        return True
