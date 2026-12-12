"""Move the real (or mock) UR12e to a Connect-4 column: hover, release, hover.

Loads the poses solved for the measured real board (results_real/
column<N>_aligned_hover_q.npy and column<N>_release_q.npy, made by
src/generate_real_release_poses.py), converts them to the robot's frame,
checks them and only then, if execute:=true, sends one trajectory.

SAFE BY DEFAULT: execute is false, so this prints the plan and exits without
moving anything. Run it that way first, then on mock hardware, and only run
it on the real arm with Nivii present, a spotter at the emergency stop and the
speed slider at 10 percent.

NOT VALIDATED ON THE REAL CELL. The poses use the measured board, table and
token sizes and are in the real UR12e joint convention (pan_offset 0). They
ASSUME the arm is mounted so that pan = 0 points at the board (sheet row A5,
not read from the pendant), and the pickup height and gripper opening are
still simulator values. Treat every pose as unverified until you have checked
it by hand.
"""
import math
from pathlib import Path

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from connect4_ros import plan
from connect4_ros.plan import JOINTS


def find_results_dir():
    """Walk up from this file (resolves --symlink-install) to results_real/.

    Deliberately not results/: those poses were solved for the old simulated
    board and are wrong for the real one.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / 'results_real').is_dir():
            return str(parent / 'results_real')
    return ''


class ColumnMove(Node):
    def __init__(self):
        super().__init__('column_move')
        self.declare_parameter(
            'controller', 'scaled_joint_trajectory_controller')
        self.declare_parameter('column', 4)               # 1..7
        self.declare_parameter('results_dir', find_results_dir())
        self.declare_parameter('pan_offset', 0.0)         # sim -> robot frame
        self.declare_parameter('max_step', 0.8)           # rad per joint
        self.declare_parameter('execute', False)          # dry run by default
        self.current = None
        self.create_subscription(
            JointState, '/joint_states', self.on_joint_state, 10)
        controller = self.get_parameter('controller').value
        self.client = ActionClient(
            self, FollowJointTrajectory,
            f'/{controller}/follow_joint_trajectory')

    def on_joint_state(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if all(j in positions for j in JOINTS):
            self.current = [positions[j] for j in JOINTS]


def make_point(positions, seconds):
    point = JointTrajectoryPoint()
    point.positions = [float(p) for p in positions]
    point.velocities = [0.0] * len(positions)  # stop at each point
    point.time_from_start = Duration(sec=int(seconds))
    return point


def finish(node):
    node.destroy_node()
    rclpy.shutdown()


def main():
    rclpy.init()
    node = ColumnMove()
    log = node.get_logger()

    column = int(node.get_parameter('column').value)
    results = Path(node.get_parameter('results_dir').value)
    if not 1 <= column <= 7:
        log.error(f'column must be 1..7, got {column}')
        return finish(node)
    try:
        sim_hover = np.load(results / f'column{column}_aligned_hover_q.npy')
        sim_release = np.load(results / f'column{column}_release_q.npy')
    except FileNotFoundError as exc:
        log.error(f'Missing pose file: {exc.filename}. Set results_dir or '
                  'generate them with: PYTHONPATH=src python '
                  'src/generate_real_release_poses.py in the Connect-4 repo.')
        return finish(node)

    # 1. Where is the robot now?
    while rclpy.ok() and node.current is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    start = list(node.current)

    # 2. Convert the simulator poses to the robot's joint angles.
    offset = float(node.get_parameter('pan_offset').value)
    hover = plan.sim_to_robot(sim_hover, start, offset)
    release = plan.sim_to_robot(sim_release, start, offset)
    waypoints = [hover, release, hover]
    labels = ['hover', 'release', 'hover']

    # 3. Guards: joint limits, then step size, before anything is sent.
    errors = plan.check_limits(waypoints, labels)
    errors += plan.check_steps(
        start, waypoints, labels, float(node.get_parameter('max_step').value))
    if errors:
        for e in errors:
            log.error(e)
        log.error('Refusing to move. Jog the arm closer to the column hover '
                  'pose first. (max_step:=6.3 is for MOCK HARDWARE ONLY.)')
        return finish(node)

    # 4. Times from the largest joint change in each segment.
    times = plan.plan_times(start, waypoints)
    for label, wp, t in zip(labels, waypoints, times):
        log.info(f'{label:8s} by t={t:3d} s  '
                 + ' '.join(f'{math.degrees(v):7.1f}' for v in wp) + ' deg')

    if not node.get_parameter('execute').value:
        log.warn('DRY RUN: plan is valid but nothing was sent. '
                 'Add -p execute:=true to move.')
        return finish(node)

    # 5. Send one trajectory and wait.
    if not node.client.wait_for_server(timeout_sec=5.0):
        log.error('No trajectory action server. Is the controller active?')
        return finish(node)
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = JOINTS
    goal.trajectory.points = [make_point(w, t)
                              for w, t in zip(waypoints, times)]
    log.info(f'Moving to column {column}')
    send_future = node.client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, send_future)
    handle = send_future.result()
    if not handle.accepted:
        log.error('Goal rejected by the controller')
        return finish(node)
    result_future = handle.get_result_async()
    rclpy.spin_until_future_complete(node, result_future)
    result = result_future.result().result
    if result.error_code == FollowJointTrajectory.Result.SUCCESSFUL:
        log.info('Done')
    else:
        log.error(f'Failed: {result.error_code} {result.error_string}')
    finish(node)


if __name__ == '__main__':
    main()
