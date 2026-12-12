"""Build UR12e variants of the Connect-4 board scenes.

The UR12e and UR10e have identical kinematics (same link lengths, same
joint limits; verified by comparing FK of the UR10e scene against the UR12e
URDF scene: tool axis agrees to 0.0 deg, position to ~0.3 mm). So every
pose in results/ (solved in the UR10e-frame scene) applies unchanged.
What differs, and what this script patches, is mass:

  * UR12e link masses, from ROS 2 ur_description physical_parameters.yaml
    (inertia tensors are scaled by the mass ratio).
  * Payload on the flange. The lab setting is 1.370 kg (Hande-E with
    nothing in the fingers), so the Hande housing mass is set to make the
    wrist-3-and-beyond subtree 1.370 kg + the wrist-3 link itself.

Usage:  python src/build_ur12e_scene.py
Writes: models/connect4_ur12e_final_board.xml
        models/connect4_ur12e_physical_game.xml
        models/connect4_ur12e_game.xml   (kinematic demo; home keyframe set)
Use with ARM=ur10e (that selects the HOME for this scene's base frame) and
CONNECT4_MODEL=models/connect4_ur12e_physical_game.xml for the physical game.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

# kg, UR12e (ur_description/config/ur12e/physical_parameters.yaml)
UR12E_MASS = {
    "base": 4.0,
    "shoulder_link": 7.369,
    "upper_arm_link": 13.051,
    "forearm_link": 3.989,
    "wrist_1_link": 2.1,
    "wrist_2_link": 1.98,
    "wrist_3_link": 0.615,
}
# Real UR12e home pose (ROS joint_states, reordered to the JOINTS order):
# pan, lift, elbow, wrist_1, wrist_2, wrist_3.
UR12E_HOME = [-0.0092066, -1.5708109, -1.5707928,
              -1.5707741, 1.5707896, 0.0]
PAYLOAD_KG = 1.370  # lab setting: gripper only, nothing in the fingers

SCENES = {
    "models/connect4_ur10e_final_board.xml":
        "models/connect4_ur12e_final_board.xml",
    "models/connect4_ur10e_physical_game.xml":
        "models/connect4_ur12e_physical_game.xml",
    "models/connect4_ur10e_game.xml":
        "models/connect4_ur12e_game.xml",
}


def scale_inertial(inertial, new_mass):
    old = float(inertial.get("mass"))
    k = new_mass / old
    inertial.set("mass", f"{new_mass:.6g}")
    if inertial.get("diaginertia"):
        vals = [float(v) * k for v in inertial.get("diaginertia").split()]
        inertial.set("diaginertia", " ".join(f"{v:.9g}" for v in vals))


def patch(src, dst):
    tree = ET.parse(src)
    root = tree.getroot()
    root.set("model", Path(dst).stem)

    bodies = {b.get("name"): b for b in root.iter("body")}
    for name, mass in UR12E_MASS.items():
        inertial = bodies[name].find("inertial")
        scale_inertial(inertial, mass)

    # Payload: Hande housing + two finger pads must total PAYLOAD_KG.
    hande = bodies["hande"]
    pads = [g for g in hande.iter("geom")
            if g.get("name") in ("hande_left_pad", "hande_right_pad")]
    housing = next(g for g in hande.iter("geom")
                   if g.get("name") == "hande_housing")
    pads_mass = sum(float(g.get("mass")) for g in pads)
    housing.set("mass", f"{PAYLOAD_KG - pads_mass:.6g}")

    # Keyframes: replace the first six values (the arm) with the real home.
    home = " ".join(f"{v:.7g}" for v in UR12E_HOME)
    for key in root.iter("key"):
        if key.get("name") == "home":
            for attr in ("qpos", "ctrl"):
                vals = key.get(attr)
                if vals:
                    rest = vals.split()[6:]
                    key.set(attr, " ".join([home] + rest))

    ET.indent(tree)
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    print(f"{src} -> {dst}")


if __name__ == "__main__":
    for s, d in SCENES.items():
        patch(Path(s), Path(d))
