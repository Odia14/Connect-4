"""Look at one solved pose from results/reach_sweep.csv.

    python src/show_pose.py --col 4 --pose release
    python src/show_pose.py --col 4 --pose release --no-viewer

Prints every contact (geom ids/names, bodies, penetration depth in mm) and
the joint angles, then opens the MuJoCo viewer on the posed arm. Use it to
see WHAT is hitting the board and how deep, before moving anything.
"""
import argparse
import csv
import time

import mujoco
import mujoco.viewer  # module level: importing inside main() shadows `mujoco`
import numpy as np

from robot_common import Arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/connect4_full_scene_tool.xml")
    ap.add_argument("--csv", default="results/reach_sweep.csv")
    ap.add_argument("--col", type=int, required=True)
    ap.add_argument("--pose", choices=["hover", "release"], required=True)
    ap.add_argument("--no-viewer", action="store_true")
    args = ap.parse_args()

    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    row = next(r for r in rows
               if int(r["column"]) == args.col and r["pose"] == args.pose)
    q = np.array([float(row[f"q{i + 1}"]) for i in range(6)])

    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)
    arm = Arm(model)
    arm.set_q(data, q)
    mujoco.mj_forward(model, data)

    print(f"column {args.col} {args.pose}: q = {np.round(q, 3)} rad "
          f"= {np.round(np.degrees(q), 1)} deg")
    print(f"contacts: {data.ncon}")
    for i in range(data.ncon):
        c = data.contact[i]
        names = []
        for g in (c.geom1, c.geom2):
            gname = model.geom(g).name or f"geom#{g}"
            bname = model.body(model.geom_bodyid[g]).name
            names.append(f"{gname} ({bname})")
        print(f"  {names[0]}  <->  {names[1]}   "
              f"penetration {max(0.0, -c.dist) * 1e3:.2f} mm")

    if args.no_viewer:
        return
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
