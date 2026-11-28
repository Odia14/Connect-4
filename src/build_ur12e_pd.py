
from pathlib import Path
import xml.etree.ElementTree as ET

models = Path.home() / "connect4_robot/models"
source = models / "ur12e.xml"
destination = models / "ur12e_pd.xml"

tree = ET.parse(source)
root = tree.getroot()

joints = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

# Provisional torque limits in N*m.
# These are test settings, not validated UR12e ratings.
torque_limits = [150, 150, 100, 40, 40, 30]

# Remove any existing actuators.
for old in root.findall("actuator"):
    root.remove(old)

# Add torque-controlled motors.
actuator = ET.SubElement(root, "actuator")

for joint, limit in zip(joints, torque_limits):
    ET.SubElement(
        actuator,
        "motor",
        {
            "name": joint.replace("_joint", "_motor"),
            "joint": joint,
            "gear": "1",
            "ctrllimited": "true",
            "ctrlrange": f"{-limit} {limit}",
            "forcelimited": "true",
            "forcerange": f"{-limit} {limit}",
        }
    )

# Exclude the previously identified base/shoulder
# interference at the body level.
contact = root.find("contact")

if contact is None:
    contact = ET.SubElement(root, "contact")

ET.SubElement(
    contact,
    "exclude",
    {
        "body1": "world",
        "body2": "shoulder_link",
    }
)

tree.write(
    destination,
    encoding="unicode",
    xml_declaration=True
)

print("Created:", destination)
print("Torque actuators:", len(joints))
print("Added world/shoulder contact exclusion")

