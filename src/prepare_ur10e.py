"""Prepare the MuJoCo Menagerie UR10e for this project.

    python src/prepare_ur10e.py

1. Copies the Menagerie folder (with its meshes) to models/ur10e/.
2. Writes models/ur10e_pd.xml where
   - meshdir is absolute (so the file works from any directory and can be
     merged into the full scene),
   - the position actuators are replaced by torque motors (our controllers
     write torques); force limits are read from the Menagerie file,
   - a `tool_site` is added at attachment_site + tool_length along its z-axis.
Run `ARM=ur10e` when using the other scripts (selects the Menagerie HOME).
"""
import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from robot_common import JOINTS, TORQUE_LIMITS


def quat_to_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def parse_range(text):
    lo, hi = (float(v) for v in text.split())
    return lo, hi


def forcerange_for(root, el):
    """forcerange on the element itself, else from its default class, else
    inherited from the nearest enclosing parent default class (MuJoCo's
    default classes nest, e.g. size3_limited inside size3)."""
    if el.get("forcerange"):
        return parse_range(el.get("forcerange"))
    parent = {c: p for p in root.iter() for c in p}
    cls = el.get("class")
    d = next((x for x in root.iter("default") if x.get("class") == cls), None)
    while d is not None and d.tag == "default":
        for child in d:
            if child.tag != "default" and child.get("forcerange"):
                return parse_range(child.get("forcerange"))
        d = parent.get(d)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(
        Path.home() / "robot_connect4/mujoco_menagerie/universal_robots_ur10e"))
    ap.add_argument("--dst", default="models/ur10e")
    ap.add_argument("--out", default="models/ur10e_pd.xml")
    ap.add_argument("--tool-length", type=float, default=0.15)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst).resolve()
    shutil.copytree(src, dst, dirs_exist_ok=True)

    tree = ET.parse(dst / "ur10e.xml")
    root = tree.getroot()

    # 1. absolute mesh/texture dirs
    comp = root.find("compiler")
    if comp is None:
        comp = ET.Element("compiler")
        root.insert(0, comp)
    for attr in ("meshdir", "texturedir"):
        rel = comp.get(attr)
        if rel is not None:
            comp.set(attr, str((dst / rel).resolve()))
    if comp.get("meshdir") is None:
        comp.set("meshdir", str(dst))

    # 2. actuators -> motors
    old = root.find("actuator")
    limits = {}
    if old is not None:
        for el in old:
            fr = forcerange_for(root, el)
            if el.get("joint") and fr:
                limits[el.get("joint")] = max(abs(fr[0]), abs(fr[1]))
        root.remove(old)
    new = ET.SubElement(root, "actuator")
    print("joint                force limit used [N m]")
    for name, default in zip(JOINTS, TORQUE_LIMITS):
        lim = limits.get(name, default)
        src_note = "from Menagerie" if name in limits else "DEFAULT (not found)"
        print(f"  {name:20s} {lim:7.1f}   {src_note}")
        ET.SubElement(new, "motor", {
            "name": name.replace("_joint", "_motor"), "joint": name,
            "gear": "1", "ctrllimited": "true", "ctrlrange": f"{-lim} {lim}",
            "forcelimited": "true", "forcerange": f"{-lim} {lim}"})

    # 3. tool site from attachment_site
    parent = site = None
    for p in root.iter():
        for c in p:
            if c.tag == "site" and c.get("name") == "attachment_site":
                parent, site = p, c
    if site is None:
        raise SystemExit("attachment_site not found in ur10e.xml")
    for bad in ("euler", "axisangle", "xyaxes", "zaxis"):
        if site.get(bad) is not None:
            raise SystemExit(f"attachment_site uses '{bad}'; unsupported here")
    pos = np.array(site.get("pos", "0 0 0").split(), float)
    quat_txt = site.get("quat", "1 0 0 0")
    z_axis = quat_to_R(np.array(quat_txt.split(), float))[:, 2]
    tool_pos = pos + z_axis * args.tool_length
    ET.SubElement(parent, "site", {
        "name": "tool_site",
        "pos": " ".join(f"{v:.6f}" for v in tool_pos),
        "quat": quat_txt, "size": "0.01", "rgba": "1 0 0 1"})
    print(f"\nattachment_site local pos {pos}, z-axis {np.round(z_axis, 3)}")
    print(f"tool_site local pos {np.round(tool_pos, 4)} "
          f"({args.tool_length} m beyond attachment_site)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out, encoding="unicode", xml_declaration=True)
    print(f"\nWrote {out}  (meshdir = {comp.get('meshdir')})")


if __name__ == "__main__":
    main()
