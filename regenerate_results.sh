#!/usr/bin/env bash
# Regenerate the gitignored results/*.npy and results/reach_sweep.csv that the
# UR10e Connect-4 scenes need (run_columns, multicolumn, persistent board).
#
# These must all use the SAME scene/arm: the UR10e final-board scene has its
# pan zero rotated 180 deg from the UR12e full scene, so ARM=ur10e and the
# matching --model are required. Mixing them gives mirrored poses and
# 700+ mm release errors.
#
# Usage (needs mujoco + numpy):  ./regenerate_results.sh [python]
set -euo pipefail
cd "$(dirname "$0")"

PY="${1:-python3}"
MODEL="models/connect4_ur10e_final_board.xml"
export ARM=ur10e PYTHONPATH=src MUJOCO_GL="${MUJOCO_GL:-egl}"

mkdir -p results
run() { echo ">>> $*"; "$PY" "$@"; }

run src/pickup_ik.py
run src/pickup_edge_grasp_ik.py
run src/reach_sweep.py --model "$MODEL"
run src/find_transport_waypoint.py
# Columns 2-7; column 1 is reported "not approved" here and is covered below.
run src/generate_column_release_poses.py
run src/generate_column1_release.py

echo "Done. Generated:"; ls results
