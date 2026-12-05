"""Add 42 visual game tokens to the validated UR10e board."""

from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco

SOURCE = Path("models/connect4_ur10e_right_frame_test.xml")
OUTPUT = Path("models/connect4_ur10e_persistent_game.xml")

tree = ET.parse(SOURCE)
root = tree.getroot()

board = root.find(".//body[@name='connect4_board']")
if board is None:
    raise RuntimeError("connect4_board not found")

# Board coordinates relative to its center.
# Seven column centers, six token levels.
X0 = -0.135
Z0 = -0.1125
PITCH = 0.045

for row in range(6):
    for col in range(7):
        name = f"game_token_r{row}_c{col}"

        if root.find(f".//geom[@name='{name}']") is not None:
            raise RuntimeError(f"Duplicate geom: {name}")

        ET.SubElement(
            board,
            "geom",
            {
                "name": name,
                "type": "cylinder",
                "pos": (
                    f"{X0 + col*PITCH:.6f} "
                    f"-0.018 "
                    f"{Z0 + row*PITCH:.6f}"
                ),
                "size": "0.019 0.003",
                "euler": "90 0 0",
                "rgba": "0.9 0.1 0.1 0",
                "contype": "0",
                "conaffinity": "0",
                "mass": "0",
                "group": "2",
            },
        )

tree.write(OUTPUT, encoding="unicode")

model = mujoco.MjModel.from_xml_path(str(OUTPUT))

for row in range(6):
    for col in range(7):
        model.geom(f"game_token_r{row}_c{col}")

print("Created:", OUTPUT)
print("Verified: 42 game token geometries")
print("Robot and physical token retained.")
print("Board model loaded successfully.")
