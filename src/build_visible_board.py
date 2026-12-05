"""Create a visible Connect-4 board while preserving collision geometry."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

source = Path("models/connect4_ur10e_functional_board_v3.xml")
output = Path("models/connect4_ur10e_visible_board.xml")

tree = ET.parse(source)
root = tree.getroot()

board = root.find(".//body[@name='connect4_board']")
if board is None:
    raise RuntimeError("Board body not found")

# Remove only the non-colliding opaque visual panel.
panel = board.find("./geom[@name='board_panel']")
if panel is None:
    raise RuntimeError("board_panel not found")

board.remove(panel)

# Keep guide wall physics, but make walls invisible.
for name in ("channel_front", "channel_back"):
    wall = board.find(f"./geom[@name='{name}']")
    if wall is None:
        raise RuntimeError(f"{name} missing")

    wall.set("rgba", "0.2 0.5 0.9 0")

# Preserve existing frame geometry and decorative slots.
tree.write(output, encoding="unicode")

# Verify that MuJoCo can load the new model.
m = mujoco.MjModel.from_xml_path(str(output))

print("Created:", output)
print("Model loaded successfully.")
print("Number of geoms:", m.ngeom)
print("Board panel removed:",
      mujoco.mj_name2id(
          m, mujoco.mjtObj.mjOBJ_GEOM, "board_panel"
      ) == -1)
