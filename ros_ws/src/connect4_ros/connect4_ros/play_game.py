"""Pick a token and drop it in a Connect-4 column, or play a whole game.

Uses the poses solved for the measured real board (results_real/), in the
real UR12e joint convention. Modes:

  mode:=pick_drop  one pick from the holder and drop into `column`
  mode:=game       you type your column, the minimax AI answers, and the
                   robot picks and drops its token each turn. You drop your
                   own (red) token by hand; reload the holder when asked.

SAFE BY DEFAULT: execute is false, so nothing moves and the whole plan is
printed. With execute:=true every segment still waits for you to press Enter
(step_by_step:=false removes that, do not use it until you trust the cell).
Only run it on the real arm with Nivii present, a spotter at the emergency
stop and the speed slider at 10 percent.

The gripper has three modes:
  gripper:=ros     drive the Hande through the hande_urcap_bridge action
                   /gripper_controller/gripper_cmd (start it first, see below).
                   Closing must stall on the token; if the fingers close fully
                   with nothing between them the run stops (no token picked).
  gripper:=manual  asks you to close or open the Hande on the pendant
  gripper:=none    skips the gripper (only for moving the empty arm)

Start the gripper bridge (a copy of the one in the kite workspace; robot_ip
is the arm's):
  ros2 run connect4_ros hande_urcap_bridge --ros-args -p robot_ip:=10.18.1.106
  ros2 service call /hande_urcap_bridge/activate std_srvs/srv/Trigger
Activating closes and opens the Hande once, so keep fingers clear.

NOT VALIDATED ON THE REAL CELL. The board position is only good to about
4 mm until it is calibrated, and the slot gives a token about 1.7 mm of
room along the row.
"""
import math
import sys
from pathlib import Path

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from control_msgs.action import FollowJointTrajectory, GripperCommand
from sensor_msgs.msg import JointState

from connect4_ros import plan
from connect4_ros.column_move import find_results_dir, make_point
from connect4_ros.plan import JOINTS


def find_repo_src():
    """Walk up from this file to the repo's src/ (has game_engine.py)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / 'src' / 'game_engine.py').is_file():
            return str(parent / 'src')
    return ''


class Mover(Node):
    def __init__(self):
        super().__init__('play_game')
        self.declare_parameter(
            'controller', 'scaled_joint_trajectory_controller')
        self.declare_parameter('mode', 'pick_drop')       # or 'game'
        self.declare_parameter('column', 4)               # pick_drop only
        self.declare_parameter('results_dir', find_results_dir())
        self.declare_parameter('pan_offset', 0.0)
        self.declare_parameter('max_step', 1.0)           # rad per joint
        self.declare_parameter('execute', False)          # dry run default
        self.declare_parameter('step_by_step', True)
        self.declare_parameter('gripper', 'manual')       # ros|manual|none
        self.declare_parameter(
            'gripper_action', '/gripper_controller/gripper_cmd')
        self.declare_parameter('gripper_force', 20.0)     # N, Hand-E 20..130
        self.declare_parameter('gripper_open', 0.025)     # m per finger
        self.declare_parameter('depth', 4)                # AI search depth
        self.current = None
        self.create_subscription(
            JointState, '/joint_states', self.on_joint_state, 10)
        controller = self.get_parameter('controller').value
        self.client = ActionClient(
            self, FollowJointTrajectory,
            f'/{controller}/follow_joint_trajectory')
        self.grip_client = ActionClient(
            self, GripperCommand, self.get_parameter('gripper_action').value)
        self.log = self.get_logger()

    def on_joint_state(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if all(j in positions for j in JOINTS):
            self.current = [positions[j] for j in JOINTS]

    def param(self, name):
        return self.get_parameter(name).value

    def wait_for_state(self):
        self.current = None
        while rclpy.ok() and self.current is None:
            rclpy.spin_once(self, timeout_sec=0.1)
        return list(self.current)

    # ---- poses ----------------------------------------------------------
    def load(self, name):
        path = Path(self.param('results_dir')) / f'{name}.npy'
        return np.load(path)

    def robot_pose(self, name, start):
        return plan.sim_to_robot(
            self.load(name), start, float(self.param('pan_offset')))

    # ---- motion ---------------------------------------------------------
    def go(self, label, targets, start=None, split=False):
        """Move through `targets` (list of (label, q)); True if completed.

        `split` breaks a step above max_step into sub-steps on the same
        straight joint-space line. Pass it only when `start` is a planned
        pose that the generator already checked; a start read from the live
        robot must stay under the limit or the move is refused.
        """
        start = list(start) if start is not None else self.wait_for_state()
        labels = [t[0] for t in targets]
        waypoints = [t[1] for t in targets]
        if split:
            waypoints, labels = plan.split_steps(
                start, waypoints, labels, float(self.param('max_step')))
        errors = plan.check_limits(waypoints, labels)
        errors += plan.check_steps(
            start, waypoints, labels, float(self.param('max_step')))
        if errors:
            for e in errors:
                self.log.error(e)
            self.log.error(f'Refusing to run "{label}". Jog the arm closer '
                           'to the first pose, or check results_dir.')
            return False
        times = plan.plan_times(start, waypoints)
        for lab, wp, t in zip(labels, waypoints, times):
            self.log.info(
                f'  {lab:9s} by t={t:3d} s  '
                + ' '.join(f'{math.degrees(v):7.1f}' for v in wp) + ' deg')
        if not self.param('execute'):
            return True
        if self.param('step_by_step'):
            answer = input(f'>>> Enter to run "{label}" '
                           '(anything else aborts): ')
            if answer.strip():
                self.log.warn('Aborted by operator.')
                return False
        if not self.client.wait_for_server(timeout_sec=5.0):
            self.log.error('No trajectory action server. '
                           'Is the controller active?')
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        goal.trajectory.points = [make_point(w, t)
                                  for w, t in zip(waypoints, times)]
        future = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        handle = future.result()
        if not handle.accepted:
            self.log.error('Goal rejected by the controller')
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            self.log.error(f'Failed: {result.error_code} '
                           f'{result.error_string}')
            return False
        return True

    # ---- gripper ----------------------------------------------------------
    def gripper(self, action):
        mode = self.param('gripper')
        if mode == 'none' or not self.param('execute'):
            self.log.info(f'  [gripper {action}] (skipped)')
            return True
        if mode == 'manual':
            answer = input(f'>>> {action.upper()} the gripper on the pendant, '
                           'then press Enter (anything else aborts): ')
            return not answer.strip()
        return self.gripper_ros(action)

    def gripper_ros(self, action):
        """Open or close through the hande_urcap_bridge action."""
        if self.param('step_by_step'):
            answer = input(f'>>> Enter to {action.upper()} the gripper '
                           '(anything else aborts): ')
            if answer.strip():
                self.log.warn('Aborted by operator.')
                return False
        if not self.grip_client.wait_for_server(timeout_sec=5.0):
            self.log.error(
                'No gripper action server. Start hande_urcap_bridge.py and '
                'activate it (see the top of play_game.py).')
            return False
        goal = GripperCommand.Goal()
        closing = action == 'close'
        goal.command.position = (
            0.0 if closing else float(self.param('gripper_open')))
        goal.command.max_effort = float(self.param('gripper_force'))
        future = self.grip_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        handle = future.result()
        if not handle.accepted:
            self.log.error('Gripper goal rejected (is the Hand-E active?)')
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result
        if closing and not result.stalled:
            self.log.error('Fingers closed fully with nothing between them: '
                           'no token was picked up. Stopping.')
            return False
        if not closing and not result.reached_goal:
            self.log.error('Gripper did not open fully. Stopping.')
            return False
        self.log.info(f'  [gripper {action}] ok, opening '
                      f'{result.position * 1000:.1f} mm per finger')
        return True

    # ---- sequences ----------------------------------------------------------
    def pick_and_drop(self, column):
        """Holder -> pick -> column hover -> release -> back at pregrasp."""
        start = self.wait_for_state()
        pre = self.robot_pose('pickup_edge_pregrasp_q', start)
        grasp = self.robot_pose('pickup_edge_grasp_q', start)
        hover = self.robot_pose(f'column{column}_aligned_hover_q', start)
        release = self.robot_pose(f'column{column}_release_q', start)
        self.log.info(f'--- pick and drop into column {column} ---')
        steps = [
            ('to pickup', [('pregrasp', pre)]),
            ('pickup descent', [('grasp', grasp)]),
            ('GRIP', None),
            ('lift', [('pregrasp', pre)]),
            ('carry', [('hover', hover)]),
            ('descend', [('release', release)]),
            ('RELEASE', None),
            ('retreat', [('hover', hover)]),
            ('back', [('pregrasp', pre)]),
        ]
        position = start
        first = True
        for label, targets in steps:
            if targets is None:
                ok = self.gripper('close' if label == 'GRIP' else 'open')
            else:
                # the first step starts from the live robot and must pass the
                # step guard as it is; later steps start at planned poses
                ok = self.go(label, targets, start=position,
                             split=not first)
                first = False
                position = list(targets[-1][1])
            if not ok:
                return False
        return True


def play_game(node):
    repo_src = find_repo_src()
    if not repo_src:
        node.log.error('Cannot find the repo src/ with game_engine.py')
        return
    sys.path.insert(0, repo_src)
    from game_engine import Connect4, best_robot_move  # noqa: E402

    game = Connect4()
    node.log.info('Human: RED (you drop it by hand). Robot: YELLOW.')
    while rclpy.ok():
        raw = input('\nYour move: column 1-7 (q to quit): ').strip().lower()
        if raw == 'q':
            return
        try:
            col = int(raw)
        except ValueError:
            print('Enter a number from 1 to 7.')
            continue
        if col - 1 not in game.legal_moves():
            print('That column is full or not 1-7.')
            continue
        game.play(col - 1)
        print(f'Drop your red token in column {col} by hand.')
        print(game.display() or '')
        if game.winner():
            print('GAME OVER: you win')
            return
        if game.is_draw():
            print('GAME OVER: draw')
            return
        ai = best_robot_move(game, depth=int(node.param('depth')))
        game.play(ai)
        input(f'Robot plays column {ai + 1}. Put a token in the holder, '
              'then press Enter: ')
        if not node.pick_and_drop(ai + 1):
            node.log.error('Robot move did not complete. Stopping.')
            return
        print(game.display() or '')
        if game.winner():
            print('GAME OVER: robot wins')
            return
        if game.is_draw():
            print('GAME OVER: draw')
            return


def main():
    rclpy.init()
    node = Mover()
    try:
        if not node.param('results_dir'):
            node.log.error('No results_real/ found. Set results_dir.')
        elif node.param('mode') == 'game':
            play_game(node)
        else:
            column = int(node.param('column'))
            if not 1 <= column <= 7:
                node.log.error(f'column must be 1..7, got {column}')
            elif node.pick_and_drop(column) and not node.param('execute'):
                node.log.warn('DRY RUN: plan is valid, nothing was sent. '
                              'Add -p execute:=true to move.')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
