"""Pure planning helpers (no ROS imports): timing, step guard, limits, frame.

Same rules as the Activity 2 node (two_poses.py): 0.2 rad/s, at least 4 s per
segment, and refuse before sending anything if a joint step is too large.
"""
import math

JOINTS = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# UR12e joint position limits (ROS 2 ur_description): +-360 deg, elbow +-180.
LIMITS = [2 * math.pi, 2 * math.pi, math.pi,
          2 * math.pi, 2 * math.pi, 2 * math.pi]

SPEED_LIMIT = 0.2        # rad/s
MIN_SEGMENT_TIME = 4     # s


def wrap_near(angle, reference):
    """Return angle + k*2pi, choosing k so the result is closest to reference."""
    return angle + 2 * math.pi * round((reference - angle) / (2 * math.pi))


def sim_to_robot(q, current, pan_offset):
    """Convert a pose solved in the simulator frame to the robot's joint angles.

    The simulator's UR10e-frame board scene has its pan zero rotated by pi
    relative to the UR12e URDF/ROS frame (verified by forward kinematics),
    so pan_offset defaults to pi. It is the one number that ties the sim cell
    to the real cell. The board position is now measured; pi itself is still
    unconfirmed against the pendant (sheet row A5).
    """
    out = list(map(float, q))
    out[0] = wrap_near(out[0] + pan_offset, current[0])
    return out


def max_change(p, q):
    return max(abs(b - a) for a, b in zip(p, q))


def segment_duration(p, q):
    """Whole seconds at SPEED_LIMIT, never below MIN_SEGMENT_TIME."""
    return max(MIN_SEGMENT_TIME, math.ceil(max_change(p, q) / SPEED_LIMIT))


def plan_times(start, waypoints):
    """Cumulative times from the START of the trajectory, one per waypoint."""
    times, t, prev = [], 0, start
    for wp in waypoints:
        t += segment_duration(prev, wp)
        times.append(t)
        prev = wp
    return times


def check_steps(start, waypoints, labels, max_step):
    """Error strings for every joint step above max_step; [] means accepted."""
    errors, prev, prev_label = [], start, 'start'
    for wp, label in zip(waypoints, labels):
        for joint, a, b in zip(JOINTS, prev, wp):
            step = abs(b - a)
            if step > max_step:
                errors.append(
                    f'segment {prev_label} -> {label}: {joint} would move '
                    f'{step:.3f} rad ({math.degrees(step):.1f} deg), '
                    f'limit {max_step:.3f} rad')
        prev, prev_label = wp, label
    return errors


def check_limits(waypoints, labels):
    errors = []
    for wp, label in zip(waypoints, labels):
        for joint, v, lim in zip(JOINTS, wp, LIMITS):
            if abs(v) > lim:
                errors.append(
                    f'{label}: {joint} target {math.degrees(v):.1f} deg is '
                    f'outside +-{math.degrees(lim):.0f} deg')
    return errors
