"""Where is tool0 relative to wrist_3_link? Read it from the URDF.

    python src/urdf_tool0.py models/ur12e.urdf

Composes the fixed joints from wrist_3_link down to tool0 (or flange) and
reports position and z-axis in the wrist_3_link frame, which is also the
MuJoCo body frame (the importer keeps link frames). Compares with the
wrist_3_joint axis and prints the matching reach_sweep.py flags if tool0
lies on that axis. Pure numpy/ElementTree; no MuJoCo needed.
"""
import sys
import xml.etree.ElementTree as ET

import numpy as np


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p), np.sin(p),
                              np.cos(y), np.sin(y))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx  # URDF convention: fixed-axis XYZ


def origin_T(joint):
    o = joint.find("origin")
    xyz = [0.0, 0.0, 0.0]
    rpy = [0.0, 0.0, 0.0]
    if o is not None:
        xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
    T = np.eye(4)
    T[:3, :3] = rpy_to_R(*rpy)
    T[:3, 3] = xyz
    return T, xyz, rpy


def main(path, prefix=""):
    root = ET.parse(path).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    target = next((n for n in (prefix + "tool0", prefix + "flange")
                   if n in by_child), None)
    if target is None:
        sys.exit("no tool0/flange link found in URDF")
    start = prefix + "wrist_3_link"

    chain, link = [], target
    while link != start:
        if link not in by_child:
            sys.exit(f"{target} is not a descendant of {start}")
        chain.append(by_child[link])
        link = by_child[link].find("parent").get("link")
    chain.reverse()

    T = np.eye(4)
    print(f"Chain from {start} to {target}:")
    for j in chain:
        Tj, xyz, rpy = origin_T(j)
        print(f"  {j.get('name')}: xyz={xyz} rpy={np.round(rpy, 5).tolist()}")
        T = T @ Tj
    pos, zax = T[:3, 3], T[:3, 2]
    print(f"\n{target} in {start} frame:")
    print("  position :", np.round(pos, 5))
    print("  z-axis   :", np.round(zax, 5))

    j3 = next(j for j in root.findall("joint")
              if j.get("name") == prefix + "wrist_3_joint")
    ax = np.array([float(v) for v in
                   j3.find("axis").get("xyz").split()])
    ax /= np.linalg.norm(ax)
    t = float(pos @ ax)
    off_axis = np.linalg.norm(pos - t * ax)
    print(f"\nwrist_3 joint axis (child frame): {np.round(ax, 3)}")
    print(f"  tool0 distance along axis: {t:+.5f} m, "
          f"off-axis distance: {off_axis:.5f} m")
    print(f"  z-axis . joint axis = {float(zax @ ax):+.3f}")
    if off_axis < 1e-4 and abs(abs(zax @ ax) - 1) < 1e-3:
        sign = 1 if zax @ ax > 0 else -1
        print("\ntool0 lies on the joint axis and points along it. Use:")
        print(f"  --flange-t {t:.5f} --tool-sign {sign}")
    else:
        print("\ntool0 is NOT simply on/along the joint axis. The "
              "--flange-t/--tool-sign flags cannot express this; paste this "
              "output and I will give you the explicit site pos/zaxis.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
