"""Are the files in src/ the current versions? Catches stale copies.

    python src/check_sync.py

Looks for a marker string that only the latest version of each file has.
Exit code 1 if anything is stale or missing.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

MARKERS = {
    "robot_common.py": ['os.environ.get("ARM"', "np.where(current > 0",
                        "flange_t=None", "joint damping"],
    "test_ur12e_gravcomp.py": ["COMP_PASSIVE", "def check_passive",
                               "def mass_matrix"],
    "reach_sweep.py": ["structured", "total_penetration", "--flange-t"],
    "show_pose.py": ["import mujoco.viewer  # module level"],
    "run_columns.py": ["def precheck"],
    "prepare_ur10e.py": ["parent = {c: p for p in root.iter() for c in p}"],
    "urdf_tool0.py": ["def origin_T"],
}


def main():
    bad = 0
    for name, markers in MARKERS.items():
        path = HERE / name
        if not path.exists():
            print(f"MISSING  {name}")
            bad += 1
            continue
        text = path.read_text()
        missing = [m for m in markers if m not in text]
        if missing:
            print(f"STALE    {name}   (lacks: {missing[0]!r})")
            bad += 1
        else:
            print(f"ok       {name}")
    print("\nAll files current." if not bad else
          f"\n{bad} file(s) need recopying before you run anything.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
