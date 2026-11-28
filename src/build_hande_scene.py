
"""Add a simplified Robotiq Hand-E to the UR10e scene."""

from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco

SOURCE = Path("models/connect4_ur10e_scene.xml")
OUTPUT = Path("models/connect4_ur10e_hande.xml")

tree = ET.parse(SOURCE)
root = tree.getroot()

wrist = next(
    b for b in root.iter("body")
    if b.get("name") == "wrist_3_link"
)

attachment = next(
    s for s in wrist.iter("site")
    if s.get("name") == "attachment_site"
)

# Use the verified attachment transform.
gripper = ET.SubElement(wrist, "body", {
    "name": "hande",
    "pos": attachment.get("pos", "0 0 0"),
    "quat": attachment.get("quat", "1 0 0 0"),
})

# Simplified Hand-E main housing.
ET.SubElement(gripper, "geom", {
    "name": "hande_housing",
    "type": "cylinder",
    "pos": "0 0 0.0495",
    "size": "0.033 0.0495",
    "mass": "0.9",
    "rgba": "0.18 0.20 0.23 1",
})


# Two independently actuated, synchronized-by-command jaws.
# 0 m = open; 0.025 m = closed.
for side, x, direction in [
    ("left", -0.035, 1),
    ("right", 0.035, -1),
]:
    finger = ET.SubElement(gripper, "body", {
        "name": f"hande_{side}_finger",
        "pos": f"{x} 0 0.105",
    })

    ET.SubElement(finger, "joint", {
        "name": f"hande_{side}_joint",
        "type": "slide",
        "axis": f"{direction} 0 0",
        "limited": "true",
        "range": "0 0.025",
        "damping": "5",
    })

    ET.SubElement(finger, "geom", {
        "name": f"hande_{side}_pad",
        "type": "box",
        "size": "0.008 0.018 0.045",
        "mass": "0.06",
        "rgba": "0.08 0.09 0.10 1",
    })

# Placeholder grasp-center reference.
ET.SubElement(gripper, "site", {
    "name": "hande_tcp",
    "pos": "0 0 0.15",
    "size": "0.004",
    "rgba": "0 1 0 1",
})


# Grasp reference at the midpoint of the two finger pads
# when both fingers are opened symmetrically.
ET.SubElement(gripper, "site", {
    "name": "grasp_site",
    "pos": "0 0 0.105",
    "size": "0.004",
    "rgba": "1 1 0 1",
})

actuators = root.find("actuator")

for side in ("left", "right"):
    ET.SubElement(actuators, "position", {
        "name": f"hande_{side}_control",
        "joint": f"hande_{side}_joint",
        "kp": "300",
        "kv": "20",
        "ctrllimited": "true",
        "ctrlrange": "0 0.025",
        "forcelimited": "true",
        "forcerange": "-130 130",
    })

root.set("model", "connect4_ur10e_hande")

ET.indent(tree, space="  ")
tree.write(OUTPUT, encoding="unicode", xml_declaration=True)

model = mujoco.MjModel.from_xml_path(str(OUTPUT))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print("Created:", OUTPUT)
print("Joints:", model.njnt)
print("Actuators:", model.nu)
print("Sites:", model.nsite)
print("Initial contacts:", data.ncon)

assert model.njnt == 8
assert model.nu == 8
assert model.nsite == 11
assert model.site("grasp_site").id >= 0

print("PASS: Simplified Hand-E scene compiled.")
