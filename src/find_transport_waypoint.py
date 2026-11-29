"""Search for a collision-free two-segment transport route.

Uses sampled joint-space interpolation; does not guarantee
continuous-path clearance or dynamic feasibility.
"""
import mujoco
import numpy as np

from robot_common import Arm, HOME
from run_columns import load_poses

m = mujoco.MjModel.from_xml_path(
    "models/connect4_ur10e_holder_physics.xml"
)
d = mujoco.MjData(m)
arm = Arm(m)

pickup = np.load("results/pickup_edge_pregrasp_q.npy")
goal = load_poses("results/reach_sweep.csv")[(4, "hover")]

token = m.geom("red_token_geom")
token.contype = 0
token.conaffinity = 0

def clear(q0, q1, samples=81):
    for a in np.linspace(0, 1, samples):
        arm.set_q(d, (1-a)*q0 + a*q1)
        mujoco.mj_forward(m, d)
        for i in range(d.ncon):
            if d.contact[i].dist < -1e-5:
                return False
    return True

rng = np.random.default_rng(42)

# Candidate waypoints around pickup, goal, and HOME.
centers = [pickup, goal, HOME]
solutions = []

for center in centers:
    for _ in range(300):
        q = center + rng.normal(0, 0.35, 6)
        q = np.clip(q, arm.lo, arm.hi)

        if clear(pickup, q) and clear(q, goal):
            length = (
                np.linalg.norm(q-pickup)
                + np.linalg.norm(goal-q)
            )
            solutions.append((length, q.copy()))

print("=== TRANSPORT WAYPOINT SEARCH ===")
print("Candidates checked:", len(centers) * 300)
print("Valid two-segment routes:", len(solutions))

if solutions:
    solutions.sort(key=lambda x: x[0])
    q_best = solutions[0][1]
    np.save("results/transport_waypoint_q.npy", q_best)

    print("PASS: Candidate waypoint found.")
    print("Joint angles (deg):",
          np.round(np.degrees(q_best), 2))
    print("Saved: results/transport_waypoint_q.npy")
else:
    print("No waypoint found in this search.")
    print("Next option: multi-waypoint planning.")
