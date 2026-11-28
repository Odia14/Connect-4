
"""Build the UR10e Connect-4 workstation."""

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

MODELS = Path("models")

ROBOT = MODELS / "ur10e_pd.xml"
TABLE = MODELS / "workstation.xml"
BOARD = MODELS / "connect4_board.xml"
OUTPUT = MODELS / "connect4_ur10e_scene.xml"

robot = ET.parse(ROBOT).getroot()
table = ET.parse(TABLE).getroot()
board = ET.parse(BOARD).getroot()

robot.set("model", "connect4_ur10e")

world = robot.find("worldbody")
assets = robot.find("asset")

assert world is not None
assert assets is not None

# 1. Merge materials and other assets.
existing = {
    (e.tag, e.get("name"))
    for e in assets
    if e.get("name")
}

for source in (table, board):
    source_assets = source.find("asset")
    if source_assets is None:
        continue

    for asset in source_assets:
        name = asset.get("name")
        key = (asset.tag, name)

        if name and key in existing:
            raise ValueError(
                f"Duplicate asset: {key}"
            )

        assets.append(copy.deepcopy(asset))

        if name:
            existing.add(key)

# 2. Mount the original UR10e body on the table.
robot_mount = ET.Element(
    "frame",
    {
        "name": "robot_mount",
        "pos": "0.32 0 0.75",
    },
)

for child in list(world):
    world.remove(child)
    robot_mount.append(child)

world.append(robot_mount)

# 3. Add the workbench.
for element in table.find("worldbody"):
    world.append(copy.deepcopy(element))

# 4. Add the Connect-4 board.
board_mount = ET.Element(
    "frame",
    {
        "name": "board_mount",
        "pos": "-0.30 0 0.75",
    },
)

for element in board.find("worldbody"):
    if element.tag in ("light", "camera"):
        continue

    if element.tag == "geom":
        if element.get("type") == "plane":
            continue

    copied = copy.deepcopy(element)

    # Board uses a 90-degree Euler rotation
    # for its circular slot markers.
    # Convert to quaternion independently
    # of the UR10e compiler angle setting.
    for geom in copied.iter("geom"):
        if geom.get("euler") == "90 0 0":
            del geom.attrib["euler"]
            geom.set(
                "quat",
                "0.70710678 0.70710678 0 0",
            )
        elif geom.get("euler") is not None:
            raise ValueError(
                f"Unhandled board Euler angle: "
                f"{geom.get('euler')}"
            )

    board_mount.append(copied)

world.append(board_mount)

# 5. Save without overwriting UR12e files.
tree = ET.ElementTree(robot)
ET.indent(tree, space="  ")
tree.write(
    OUTPUT,
    encoding="unicode",
    xml_declaration=True,
)

print("Created:", OUTPUT)

# 6. Compile and verify the new scene.
model = mujoco.MjModel.from_xml_path(
    str(OUTPUT)
)

assert model.njnt == 6
assert model.nu == 6
assert model.nsite == 9

print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("Actuators:", model.nu)
print("Sites:", model.nsite)
print("Geometries:", model.ngeom)
print("PASS: UR10e workstation compiled!")
