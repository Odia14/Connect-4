
from pathlib import Path
import copy
import xml.etree.ElementTree as ET

PROJECT = Path.home() / "connect4_robot"
MODELS = PROJECT / "models"

ROBOT = MODELS / "ur12e_pd_fixed.xml"
TABLE = MODELS / "workstation.xml"
BOARD = MODELS / "connect4_board.xml"
OUTPUT = MODELS / "connect4_full_scene.xml"

robot_root = ET.parse(ROBOT).getroot()
table_root = ET.parse(TABLE).getroot()
board_root = ET.parse(BOARD).getroot()

# Use the robot XML as our foundation.
# This preserves its compiler settings,
# actuators, joint definitions, and exclusions.
root = robot_root

worldbody = root.find("worldbody")
assets = root.find("asset")

if assets is None:
    assets = ET.Element("asset")
    root.insert(0, assets)

# ------------------------------------------
# 1. Merge the board and table materials
# ------------------------------------------

for source_root in (table_root, board_root):
    source_assets = source_root.find("asset")

    if source_assets is not None:
        for asset in source_assets:
            assets.append(copy.deepcopy(asset))

# ------------------------------------------
# 2. Mount the UR12e on the tabletop
# ------------------------------------------

robot_mount = ET.Element(
    "body",
    {
        "name": "robot_mount",
        "pos": "0.32 0 0.75",
    }
)

# Move the original robot scene under its
# mounting frame, preserving nested frames.
for child in list(worldbody):
    worldbody.remove(child)
    robot_mount.append(child)

worldbody.append(robot_mount)

# ------------------------------------------
# 3. Add the workstation
# ------------------------------------------

table_world = table_root.find("worldbody")

for element in table_world:
    worldbody.append(copy.deepcopy(element))

# ------------------------------------------
# 4. Add the Connect-4 board
# ------------------------------------------

board_world = board_root.find("worldbody")

board_mount = ET.Element(
    "body",
    {
        "name": "board_mount",
        "pos": "-0.30 0 0.75",
    }
)

for element in board_world:

    # Avoid duplicate floor, camera, light.
    if element.tag in ("camera", "light"):
        continue

    if element.tag == "geom":
        if element.get("type") == "plane":
            continue

    copied = copy.deepcopy(element)

    # Board cylinders use Euler 90 degrees.
    # Convert this rotation to a quaternion
    # so it does not depend on the robot's
    # compiler angle setting.
    for geom in copied.iter("geom"):
        if geom.get("euler") == "90 0 0":
            geom.attrib.pop("euler")
            geom.set(
                "quat",
                "0.70710678 0.70710678 0 0"
            )

    board_mount.append(copied)

worldbody.append(board_mount)

# ------------------------------------------
# 5. Save the integrated scene
# ------------------------------------------

tree = ET.ElementTree(root)
ET.indent(tree, space="  ")

tree.write(
    OUTPUT,
    encoding="unicode",
    xml_declaration=True,
)

print("Integrated scene created!")
print("Saved:", OUTPUT)

