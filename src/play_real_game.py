"""Whole Connect-4 game on the REAL-measurement cell, with physical tokens.

Uses models/connect4_real_physical_game.xml (measured board, tokens, table,
board and pickup positions) and the poses in results_real/ made by
src/generate_real_release_poses.py. Human = red, robot = yellow (minimax).

The scene uses the real UR12e joint convention: the robot starts at the real
Home pose (facing the board) and every saved angle is a real joint angle.
The arm is moved kinematically (joint-space min-jerk between the solved
poses, no torque control), and the carried token is attached to the gripper
until release. Everything released afterwards, and every human token, is a
free physical body that falls into the slot, lands on the floor or on the
stack, and stays in the simulation.

    PYTHONPATH=src python src/play_real_game.py            # viewer
    PYTHONPATH=src python src/play_real_game.py --headless \\
        --frames /some/dir        # no window, writes PNG frames

The human types their column (1-7) in the terminal each turn, as in
connect4_play_physical_viewer.py; q quits. For unattended runs use
--moves 4,3,4,... (scripted human columns) or --auto (seeded random human).
Other options: --speed 2 (faster than real time), --max-turns N, --depth N.
"""
import argparse
import os
import struct
import time
import zlib
from pathlib import Path

import mujoco
import numpy as np

if os.environ.get("ARM", "").lower() == "ur10e":
    raise SystemExit("unset ARM: the real-cell scene uses the real UR12e "
                     "joint convention, and starts from the real Home pose")

from game_engine import Connect4, best_robot_move  # noqa: E402
from generate_real_release_poses import Solver  # noqa: E402
from robot_common import HOME  # noqa: E402

MODEL = "models/connect4_real_physical_game.xml"
RESULTS = Path("results_real")
RED = [0.9, 0.1, 0.1, 1.0]
YELLOW = [1.0, 0.85, 0.0, 1.0]
FINGER_CLOSED = 0.012   # m of slide per finger around the token's top edge
JOINT_SPEED = 0.9       # rad/s, largest joint
PIECE_COUNT = 42


def write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        body = tag + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xffffffff))
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class RealGame:
    def __init__(self, viewer=None, frames=None, speed=1.0):
        self.S = Solver(MODEL)
        self.m, self.d, self.arm = self.S.m, self.S.d, self.S.arm
        m, d = self.m, self.d
        self.viewer, self.speed = viewer, speed
        self.frames = Path(frames) if frames else None
        self.renderer = None
        if self.frames:
            self.frames.mkdir(parents=True, exist_ok=True)
            self.renderer = mujoco.Renderer(m, 480, 640)
            self.cam = mujoco.MjvCamera()
            self.cam.azimuth, self.cam.elevation = 90, -14
            self.cam.distance, self.cam.lookat[:] = 1.9, [-0.15, 0, 1.0]
        self.frame_no = 0
        self.t_last_frame = -1.0

        self.q_pre = np.load(RESULTS / "pickup_edge_pregrasp_q.npy")
        self.q_grasp = np.load(RESULTS / "pickup_edge_grasp_q.npy")
        self.hover = {c: np.load(RESULTS / f"column{c}_aligned_hover_q.npy")
                      for c in range(1, 8)}
        self.release = {c: np.load(RESULTS / f"column{c}_release_q.npy")
                        for c in range(1, 8)}

        # carried-token calibration at the grasp pose (token sits in holder)
        self.token_home = d.qpos[self.S.tq:self.S.tq + 7].copy()
        S = self.S
        S.arm.set_q(d, self.q_grasp)
        mujoco.mj_forward(m, d)
        Rg = d.site_xmat[S.sid].reshape(3, 3).copy()
        S.rel_p = Rg.T @ (d.xpos[S.tbody] - d.site_xpos[S.sid])
        S.rel_R = Rg.T @ d.xmat[S.tbody].reshape(3, 3)
        d.qpos[S.tq:S.tq + 7] = self.token_home

        self.fj = [int(m.jnt_qposadr[m.joint(n).id])
                   for n in ("hande_left_joint", "hande_right_joint")]
        self.fingers = 0.0
        self.carrying = False
        self.q = np.array(HOME, dtype=float)

        # the 42 pool pieces: hidden, no collisions, floating, until used
        self.pool = []
        for i in range(PIECE_COUNT):
            sfx = f"_piece{i:02d}"
            j = m.joint("red_token_freejoint" + sfx)
            g = m.geom("red_token_geom" + sfx)
            g.contype = 0
            g.conaffinity = 0
            g.rgba[3] = 0
            self.pool.append(dict(q=int(j.qposadr[0]), v=int(j.dofadr[0]),
                                  geom=g.id, body=int(j.bodyid[0])))
        self.next_piece = 0
        self.tok_geom = m.geom("red_token_geom")
        self.entry_z = float(d.geom("channel_front").xpos[2]
                             + m.geom("channel_front").size[2])
        self.radius = float(self.tok_geom.size[0])
        self.col_x = [float(d.site(f"column_target_{i}").xpos[0])
                      for i in range(7)]
        self.slot_y = float(d.site("column_target_0").xpos[1])
        self.floor_z = float(d.geom("slot_floor").xpos[2]
                             + m.geom("slot_floor").size[2]) + self.radius
        self.hits = {}
        self.sync_arm(HOME)
        self.sync()

    # ---- low level ----------------------------------------------------
    def sync_arm(self, q):
        self.q = np.asarray(q, dtype=float)
        self.arm.set_q(self.d, self.q)
        for a in self.fj:
            self.d.qpos[a] = self.fingers
        if self.carrying:
            S, d = self.S, self.d
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            mujoco.mj_forward(self.m, d)
            R = d.site_xmat[S.sid].reshape(3, 3)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (R @ S.rel_R).reshape(9))
            d.qpos[S.tq:S.tq + 3] = d.site_xpos[S.sid] + R @ S.rel_p
            d.qpos[S.tq + 3:S.tq + 7] = quat
            d.qvel[S.tv:S.tv + 6] = 0

    def sync(self):
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()
        if self.renderer is not None and \
                self.d.time - self.t_last_frame >= 0.5:
            self.t_last_frame = self.d.time
            self.renderer.update_scene(self.d, self.cam)
            write_png(self.frames / f"f{self.frame_no:05d}.png",
                      self.renderer.render())
            self.frame_no += 1

    def running(self):
        return self.viewer is None or self.viewer.is_running()

    def advance(self, q, seconds):
        """Hold arm pose q and let the physics run for `seconds`."""
        dt = self.m.opt.timestep
        n = max(1, int(round(seconds / dt)))
        wall0, t0 = time.time(), self.d.time
        frame = 1.0 / 30.0 * self.speed
        next_sync = self.d.time
        for _ in range(n):
            if not self.running():
                raise SystemExit("viewer closed")
            self.sync_arm(q)
            mujoco.mj_step(self.m, self.d)
            self.track_contacts()
            if self.d.time >= next_sync:
                self.sync()
                next_sync += frame
                if self.viewer is not None:
                    ahead = (self.d.time - t0) / self.speed \
                        - (time.time() - wall0)
                    if ahead > 0:
                        time.sleep(ahead)

    def track_contacts(self):
        """Note any arm/carried-token contact with the board, table, holder."""
        d, m = self.d, self.m
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > -1e-4:
                continue
            b1 = m.body(int(m.geom_bodyid[c.geom1])).name
            b2 = m.body(int(m.geom_bodyid[c.geom2])).name
            pair = frozenset((b1, b2))
            if "connect4_board" in pair and not any(
                    n.startswith("red_token_piece") for n in pair):
                self.hits[tuple(sorted(pair))] = True

    def move(self, label, q_to, minimum=1.0):
        q_from = self.q.copy()
        dur = max(minimum, np.abs(q_to - q_from).max() / JOINT_SPEED)
        print(f"   {label:22s} {dur:4.1f} s", flush=True)
        dt = self.m.opt.timestep
        n = max(1, int(round(dur / dt)))
        wall0, t0 = time.time(), self.d.time
        frame = 1.0 / 30.0 * self.speed
        next_sync = self.d.time
        for k in range(1, n + 1):
            if not self.running():
                raise SystemExit("viewer closed")
            s = k / n
            e = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.sync_arm(q_from + (q_to - q_from) * e)
            mujoco.mj_step(self.m, self.d)
            self.track_contacts()
            if self.d.time >= next_sync:
                self.sync()
                next_sync += frame
                if self.viewer is not None:
                    ahead = (self.d.time - t0) / self.speed \
                        - (time.time() - wall0)
                    if ahead > 0:
                        time.sleep(ahead)

    def set_fingers(self, closed, seconds=0.5):
        target = FINGER_CLOSED if closed else 0.0
        start = self.fingers
        steps = max(1, int(seconds / 0.01))
        for i in range(1, steps + 1):
            self.fingers = start + (target - start) * i / steps
            self.advance(self.q, 0.01)

    # ---- tokens -------------------------------------------------------
    def spawn(self, pos, color, quat=(1, 0, 0, 0)):
        if self.next_piece >= len(self.pool):
            raise RuntimeError("token pool exhausted")
        p = self.pool[self.next_piece]
        self.next_piece += 1
        d, m = self.d, self.m
        d.qpos[p["q"]:p["q"] + 3] = pos
        d.qpos[p["q"] + 3:p["q"] + 7] = quat
        d.qvel[p["v"]:p["v"] + 6] = 0
        m.geom_contype[p["geom"]] = 1
        m.geom_conaffinity[p["geom"]] = 1
        m.geom_rgba[p["geom"]] = color
        m.body_gravcomp[p["body"]] = 0
        mujoco.mj_forward(m, d)
        return p

    def settle_report(self, piece, column, row, who):
        self.advance(self.q, 1.0)
        d = self.d
        pos = d.geom_xpos[piece["geom"]].copy()
        speed = float(np.linalg.norm(d.qvel[piece["v"]:piece["v"] + 3]))
        exp_z = self.floor_z + row * 2 * self.radius
        err_x = (pos[0] - self.col_x[column - 1]) * 1e3
        err_z = (pos[2] - exp_z) * 1e3
        ok = abs(err_x) < 3.0 and abs(err_z) < 2.0 and speed < 0.02
        print(f"   {who} token: x err {err_x:+.2f} mm, z err {err_z:+.2f} mm, "
              f"speed {speed:.4f} m/s -> {'settled' if ok else 'CHECK'}",
              flush=True)
        return ok

    def human_move(self, column, row):
        x = self.col_x[column - 1]
        z = self.entry_z + self.radius + 0.04
        piece = self.spawn([x, self.slot_y, z], RED)
        return self.settle_report(piece, column, row, "human")

    def robot_move(self, column, row):
        S, m, d = self.S, self.m, self.d
        self.carrying = False
        if np.abs(self.q - self.q_pre).max() > 1e-6:
            self.move("to pickup", self.q_pre)
        self.move("pickup descent", self.q_grasp, 0.8)
        self.set_fingers(True)
        self.carrying = True
        self.tok_geom.rgba[:] = YELLOW
        self.move("lift", self.q_pre, 0.8)
        self.move(f"carry to column {column}", self.hover[column], 1.5)
        self.move("descend to release", self.release[column], 0.8)
        # release: the carried token becomes a free body at the same pose
        pos = d.geom_xpos[self.tok_geom.id].copy()
        quat = d.qpos[S.tq + 3:S.tq + 7].copy()
        self.carrying = False
        self.tok_geom.contype = 0
        self.tok_geom.conaffinity = 0
        self.tok_geom.rgba[3] = 0
        piece = self.spawn(pos, YELLOW, quat)
        self.set_fingers(False, 0.4)
        ok = self.settle_report(piece, column, row, "robot")
        self.move("retreat", self.hover[column], 0.8)
        self.move("back to pickup", self.q_pre, 1.5)
        # a fresh token appears in the holder
        d.qpos[S.tq:S.tq + 7] = self.token_home
        d.qvel[S.tv:S.tv + 6] = 0
        self.tok_geom.contype = 1
        self.tok_geom.conaffinity = 1
        self.tok_geom.rgba[:] = [0.9, 0.1, 0.08, 1]
        mujoco.mj_forward(m, d)
        return ok


def winner_of(game):
    w = game.winner
    return w() if callable(w) else w


def ask_column(rg, legal):
    """Prompt in the terminal until the human gives a legal column."""
    while True:
        if not rg.running():
            return None
        raw = input("\nYour move: choose column 1-7 (or q to quit): ").strip()
        if raw.lower() in ("q", "quit"):
            return None
        try:
            col = int(raw)
        except ValueError:
            print("Enter a number from 1 to 7.")
            continue
        if col - 1 not in legal:
            print("That column is full or not 1-7.")
            continue
        return col


def play(rg, args):
    game = Connect4()
    rng = np.random.default_rng(args.seed)
    moves = [int(v) for v in args.moves.split(",")] if args.moves else []
    results = []
    print("\n=== REAL-CELL CONNECT-4: human RED vs robot YELLOW ===\n")
    interactive = not (args.moves or args.auto)
    for turn in range(args.max_turns if not interactive else 10 ** 6):
        legal = game.legal_moves()
        if interactive:
            col = ask_column(rg, legal)
            if col is None:
                print("quit")
                break
        elif moves:
            col = moves.pop(0)
            if col - 1 not in legal:
                print(f"human column {col} is full, skipping")
                continue
        else:
            w = np.array([1.0 + 2 * (3 - abs(c - 3)) for c in legal])
            col = int(rng.choice(legal, p=w / w.sum())) + 1
        row = game.play(col - 1)
        print(f"HUMAN: column {col}, row {row + 1}", flush=True)
        results.append(rg.human_move(col, row))
        print(game.display() or "")
        if winner_of(game):
            print("GAME OVER: human wins")
            break
        if game.is_draw():
            print("GAME OVER: draw")
            break
        ai = best_robot_move(game, depth=args.depth)
        arow = game.play(ai)
        print(f"ROBOT: column {ai + 1}, row {arow + 1}", flush=True)
        results.append(rg.robot_move(ai + 1, arow))
        print(game.display() or "")
        if winner_of(game):
            print("GAME OVER: robot wins")
            break
        if game.is_draw():
            print("GAME OVER: draw")
            break
    bad = [k for k, ok in enumerate(results) if not ok]
    print(f"\n{len(results)} tokens placed, "
          f"{len(results) - len(bad)} settled as expected"
          + (f", check #{[b + 1 for b in bad]}" if bad else ""))
    print("arm/board contacts during the game:",
          sorted(rg.hits) or "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", help="scripted human columns, e.g. 4,3,4")
    ap.add_argument("--auto", action="store_true",
                    help="seeded random human instead of terminal input")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--max-turns", type=int, default=21,
                    help="turn limit for --moves/--auto runs")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--frames")
    ap.add_argument("--hold", action="store_true",
                    help="keep the viewer open after the game ends")
    a = ap.parse_args()
    if a.headless and not (a.moves or a.auto):
        raise SystemExit("--headless needs --moves or --auto (no viewer to "
                         "type into)")
    if a.headless:
        rg = RealGame(None, a.frames, a.speed)
        play(rg, a)
        return
    import mujoco.viewer
    rg = RealGame(None, a.frames, a.speed)
    with mujoco.viewer.launch_passive(rg.m, rg.d) as viewer:
        viewer.cam.azimuth, viewer.cam.elevation = 90, -14
        viewer.cam.distance = 1.9
        viewer.cam.lookat[:] = [-0.15, 0, 1.0]
        rg.viewer = viewer
        rg.sync()
        try:
            play(rg, a)
        except SystemExit:
            pass
        if a.hold:
            while viewer.is_running():
                rg.sync()
                time.sleep(0.05)


if __name__ == "__main__":
    main()
