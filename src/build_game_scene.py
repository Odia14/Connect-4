
"""Build a MuJoCo scene with 42 addressable Connect-4 token slots."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

SOURCE = Path("models/connect4_ur10e_holder_physics.xml")
OUTPUT = Path("models/connect4_ur10e_game.xml")

ROWS = 6
COLS = 7
PITCH = 0.045

tree = ET.parse(SOURCE)
root = tree.getroot()

board = next(
    b for b in root.iter("body")
    if b.get("name") == "connect4_board"
)

# Each token is a visual-only cylinder.
# Its circular faces are parallel to the board panel.
for row in range(ROWS):
    for col in range(COLS):
        x = -0.135 + col * PITCH
        y = -0.019
        z = -0.1125 + row * PITCH

        ET.SubElement(board, "geom", {
            "name": f"game_token_r{row}_c{col}",
            "type": "cylinder",
            "pos": f"{x:.6f} {y:.6f} {z:.6f}",
            "size": "0.020 0.004",
            "quat": "0.70710678 0.70710678 0 0",
            "rgba": "1 0 0 0",
            "contype": "0",
            "conaffinity": "0",
            "mass": "0.01",
        })

root.set("model", "connect4_ur10e_game")

ET.indent(tree, space="  ")
tree.write(
    OUTPUT,
    encoding="unicode",
    xml_declaration=True
)

model = mujoco.MjModel.from_xml_path(str(OUTPUT))

slots = [
    model.geom(f"game_token_r{r}_c{c}").id
    for r in range(ROWS)
    for c in range(COLS)
]

assert len(set(slots)) == 42

print("Created:", OUTPUT)
print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("Actuators:", model.nu)
print("Game token slots:", len(slots))
print("PASS: All 42 slots compiled.")
