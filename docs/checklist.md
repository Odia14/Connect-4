# Real-robot checklist: pick a token and play Connect-4

Run these in order. Each stage depends on the one before it.
Anything that moves the arm needs **Nivii present, a spotter at the
emergency stop, and the speed slider at 10 percent**.

Every ROS command below needs these two lines first, in each new terminal
(no full stop at the end of the second line):

```
source /opt/ros/jazzy/setup.bash
source ~/Connect-4/ros_ws/install/setup.bash
```

## Stage 0: a few minutes, no robot motion

- [ ] Gripper control is the Robotiq URCap socket (robot port 63352), through
  the bridge copied from the kite workspace. The robot is at 10.18.1.106, the
  same as the UR driver. Needs the Robotiq Grippers URCap installed on the
  robot. Take any `/joint_states` calibration readings **before** starting the
  bridge, because it also publishes gripper-only messages on `/joint_states`.
  1. Terminal A (the two `source` lines first):
     `ros2 run connect4_ros hande_urcap_bridge --ros-args -p robot_ip:=10.18.1.106`
     It exits with "cannot reach the Robotiq URCap" if the URCap is missing.
  2. **Keep fingers clear.** Activation closes and opens the gripper once:
     `ros2 service call /hande_urcap_bridge/activate std_srvs/srv/Trigger`
  3. Test with the gripper empty (open is 0.025 per finger, closed is 0):
     `ros2 action send_goal /gripper_controller/gripper_cmd control_msgs/action/GripperCommand "{command: {position: 0.0, max_effort: 20.0}}"`
     then the same with `position: 0.025`.
  4. Use `-p gripper:=ros` with `play_game`. It stops with "no token was
     picked up" if the close does not stall on a token.
- [x] Check the token holder is still where the gripper was held for the
  pickup reading (655 mm toward the board, 341 mm left of the base axis),
  with a token in it.
- [x] Rebuild the ROS package after any code change:
  `cd ~/Connect-4/ros_ws && colcon build --packages-select connect4_ros --symlink-install`

## Stage 1: dry run, no robot motion

- [x] `ros2 run connect4_ros column_move --ros-args -p column:=4`
  prints the plan from the real Home pose and says DRY RUN (passed).
- [x] Try a few other columns, for example `-p column:=1` and `-p column:=7`.
- [ ] `ros2 run connect4_ros play_game --ros-args -p column:=4` prints the
  full pick-and-drop plan and says DRY RUN (passed once, repeat after any
  pose change).

## Stage 2: board calibration, about 20 minutes (needs Nivii, spotter, 10%)

This is the step that gets the board position under 2 mm. Until it is done
the slot positions are only good to about 4 mm.

- [ ] Move to Home, then jog above slot 4.
- [ ] Hold one token in the gripper and lower it slowly into the slot gap.
- [ ] Slide it until it touches the **left** divider, then run
  `ros2 topic echo --once /joint_states` and keep the output.
- [ ] Slide it until it touches the **right** divider and run the same
  command again.
- [x] Paste both readings to Claude. Claude recomputes the board position
  and regenerates every pose in `results_real/`. Done once on 2026-12-12
  for slot 4: the two touches were 9.7 mm apart along the row (about 3.4
  mm expected for a token in a 33.67 mm opening) and the board is now
  mounted on their midpoint, 980 mm from the base axis and 11 mm left.
- [ ] Repeat the touch-off at slot 1 and slot 7 only if the Stage 4 drop
  test misses. The tool was 4 degrees off vertical at the slot 4 touch; the
  Move tab's Align function would get it under 1.
- [x] Flange face to fingertip bottom measured: about 168 mm (D4). The slot 4
  touch was 252-254 mm above the table with the token in the gap, which fits.

**Fixed 2026-12-12 (flange):** the sim mounted the gripper 100 mm from the
wrist, but the real UR flange is 116.55 mm out. The robot's own TCP pose
(pendant TCP offset 0) matched that to under 1 mm. Poses were regenerated,
so the old ones would have put the real gripper about 16.5 mm too low. The
measured 168 mm fingertip length then replaced the sim's 130 mm: without it
the fingertips would have gone about 13 mm into the table at the pickup.
Now the fingertips are 25 mm above the table at the grasp and 13 mm above
the board entry at release.

## Stage 3: empty-gripper moves with the real arm (same safety setup)

- [ ] `ros2 run connect4_ros play_game --ros-args -p column:=4 -p execute:=true -p gripper:=none`
  (goes to the pickup, then hover, release, hover with no token; press
  Enter before each segment).
- [ ] Watch the fingers over the slot. If the offset looks wrong, note which
  way and by how much, and tell Claude.
- [ ] Repeat for columns 1 and 7.

## Stage 4: hand-held drop test

- [ ] Hold a token by hand over the release pose, at the height the gripper
  would let go, and drop it.
- [ ] Do it for columns 1, 4 and 7. It should land in the right slot every
  time. If it doesn't, the calibration (stage 2) needs another pass.

## Stage 5: the first autonomous pick (needs the gripper working)

- [ ] Pick-and-drop software is written (`play_game`). Use `-p gripper:=ros`
  with the bridge from stage 0 running; the default `manual` asks you to
  close and open it on the pendant instead.
- [ ] Watch the first descent to the token closely: the pickup height (C6)
  is still the simulator's value.
- [ ] With the robot at 10 percent, run one pick and drop into column 4:
  `ros2 run connect4_ros play_game --ros-args -p column:=4 -p execute:=true -p gripper:=ros`
  (without `gripper:=ros` it asks you to close and open the gripper on the
  pendant at the right moments).

## Stage 6: the full game

- [ ] Game driver is written (`mode:=game`): you type your column, the
  minimax AI answers, and the robot picks and drops its token. You drop your
  own red token by hand and reload the holder when asked.
- [ ] Start with a short game:
  `ros2 run connect4_ros play_game --ros-args -p mode:=game -p execute:=true -p gripper:=ros`

## Still open on the measurement sheet (`docs/real_cell_measurements.md`)

- [ ] A5: confirm which way the arm points at pan = 0 (the poses assume it
  points at the board; your joint-state readings agree).
- [ ] C6: token resting height in the holder.
- [ ] D1, D2: gripper opening that grips the token, and whether a token slips
  at the 20 N minimum force. D4: confirm the pendant TCP offset is 0 (the
  fingertip length, 168 mm, is measured). D5 is answered: the URCap socket.
- [ ] B7: height of the bottom row's token centre (still derived).
- [ ] B13: photos of the board from the robot side and from above.

Deadline: 17 December.
