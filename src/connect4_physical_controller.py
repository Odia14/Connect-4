"""Persistent physical stacking controller for Connect-4.

Virtual grasp and idealized release handoff.
Released pieces remain dynamic and collidable.
"""

import mujoco
import numpy as np

from connect4_robot_controller import Connect4RobotController
from measured_board import MeasuredBoard

# Measured physical board + V3 token holder.
# Poses come from src/generate_measured_poses.py.
MODEL = "models/connect4_ur10e_v3_holder.xml"
POSE_DIR = "results/measured"


class PhysicalConnect4Controller(Connect4RobotController):
    def __init__(self, viewer=None, model_path=MODEL,
                 pose_dir=POSE_DIR):
        super().__init__(
            model_path=model_path,
            viewer=viewer,
            pose_dir=pose_dir,
        )
        self.board = MeasuredBoard(self.m, self.d)

        self.m.opt.timestep = 0.0002
        self.m.opt.iterations = 200

        self.pool = []

        for i in range(42):
            suffix = f"_piece{i:02d}"
            joint = self.m.joint(
                "red_token_freejoint" + suffix
            )
            geom = self.m.geom(
                "red_token_geom" + suffix
            )

            geom.contype = 0
            geom.conaffinity = 0
            geom.rgba[3] = 0

            self.pool.append({
                "q": int(joint.qposadr[0]),
                "v": int(joint.dofadr[0]),
                "geom": geom.id,
                "body": int(joint.bodyid[0]),
            })

        self.next_piece = 0

    def physical_release(self, pose, color):
        """Hand off carried token to a physical dynamic body."""
        if self.next_piece >= len(self.pool):
            raise RuntimeError("Physical token pool exhausted")

        self.set_fingers(False, pose)

        # Preserve the exact carried pose at release.
        self.update_token()

        piece = self.pool[self.next_piece]
        self.next_piece += 1

        q = piece["q"]
        v = piece["v"]
        gid = piece["geom"]

        self.d.qpos[q:q+7] = self.d.qpos[
            self.qadr:self.qadr+7
        ].copy()
        self.d.qvel[v:v+6] = 0.0

        self.attached = False

        # The original transport token is now hidden and
        # non-collidable. The new body takes over at exactly
        # the same pose, without an observable position jump.
        self.token_geom.contype = 0
        self.token_geom.conaffinity = 0
        self.token_geom.rgba[3] = 0

        geom = self.m.geom(gid)
        geom.contype = 1
        geom.conaffinity = 1
        geom.rgba[:] = color

        self.m.body_gravcomp[piece["body"]] = 0

        mujoco.mj_forward(self.m, self.d)

        pos = self.d.geom_xpos[gid].copy()
        print("Physical release at:", np.round(pos, 5))

        return piece

    def place_physical(self, column, row, color=None):
        if column not in range(1, 8):
            raise ValueError("Column must be 1-7")
        if row not in range(6):
            raise ValueError("Row must be 0-5")

        if color is None:
            color = [1.0, 0.85, 0.0, 1.0]

        # The AI carries a yellow token from pickup onward.
        # Match its color to the dynamic token created at release.
        self.token_geom.rgba[:] = color

        q_board = self.poses[(column, "hover")]
        q_aligned = np.load(
            f"{self.pose_dir}/column{column}_aligned_hover_q.npy"
        )
        q_release = np.load(
            f"{self.pose_dir}/column{column}_release_q.npy"
        )

        zero = np.zeros(6)

        print(
            f"\n=== PHYSICAL MOVE: COLUMN {column}, "
            f"ROW {row+1} ===",
            flush=True
        )

        self.hold(self.q_pre, 0.5)
        self.move("PICKUP DESCENT", self.q_grasp)
        self.set_fingers(True, self.q_grasp)
        self.attach_token()

        self.move("TOKEN LIFT", self.q_pre)
        self.move("TRANSPORT VIA WAYPOINT", self.q_via)
        self.move("COLUMN HOVER", q_board)
        self.move("TOKEN ALIGNMENT", q_aligned)
        self.move("RELEASE APPROACH", q_release)

        piece = self.physical_release(q_release, color)

        # The released body remains active and collidable.
        # All previously placed pieces remain in the simulation.
        max_pen = 0.0
        contacts_with_piece = 0

        n = round(1.5 / self.m.opt.timestep)

        for k in range(n):
            self.step(q_release, zero, zero)

            for j in range(self.d.ncon):
                contact = self.d.contact[j]
                if piece["geom"] in (
                    contact.geom1, contact.geom2
                ):
                    contacts_with_piece += 1
                    max_pen = max(
                        max_pen,
                        max(0, -contact.dist) * 1000
                    )

            self.sync(k)

        gid = piece["geom"]
        pos = self.d.geom_xpos[gid].copy()
        speed = np.linalg.norm(
            self.d.qvel[piece["v"]:piece["v"]+3]
        )

        expected_x = self.board.column_x(column)
        expected_z = self.board.row_z(row)

        print("\n=== PHYSICAL PLACEMENT CHECK ===")
        print("Final position:", np.round(pos, 5))
        print("Expected Z:", round(expected_z, 5))
        print("Speed:", round(speed, 6))
        print("Peak contact penetration (mm):",
              round(max_pen, 3))
        print("Contact samples:", contacts_with_piece)

        success = (
            abs(pos[0]-expected_x) < 0.005
            and abs(pos[1]-self.board.y) < 0.004
            and abs(pos[2]-expected_z) < 0.008
            and speed < 0.02
            and contacts_with_piece > 0
        )

        if not success:
            raise RuntimeError(
                f"Physical placement failed: "
                f"column={column}, row={row+1}"
            )

        self.move("RETREAT", q_aligned)
        self.move("RETURN TO HOVER", q_board)
        self.move("RETURN VIA WAYPOINT", self.q_via)
        self.move("RETURN TO PICKUP", self.q_pre)

        self.reset_pickup_token()
        self.token_geom.rgba[3] = 1.0

        print(
            f"PASS: Physical token retained in "
            f"column {column}, row {row+1}",
            flush=True
        )

        return piece
