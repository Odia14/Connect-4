"""Resize a COPY of the validated UR10e Connect-4 scene.

Geometry-only preparation. Existing trajectories are not valid
for this scene until recalculated and tested.
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

SOURCE = Path("models/connect4_ur10e_physical_game.xml")
OUTPUT = Path("models/connect4_ur10e_real_dimensions.xml")
CONFIG = Path("config/physical_connect4_board.json")

cfg = json.loads(CONFIG.read_text())
b = cfg["board"]
chip = cfg["token"]

mm = lambda value: float(value) / 1000.0
pitch = mm(b["column_spacing"])
row_pitch = mm(b["row_spacing"])
width = mm(b["grid_width"])
height = mm(b["grid_height"])
radius = mm(chip["diameter"]) / 2
thickness = mm(chip["thickness"])

tree = ET.parse(SOURCE)
root = tree.getroot()
root.set("model", "ur10e_connect4_measured")

board = root.find(".//body[@name='connect4_board']")
assert board is not None

geoms = {
    g.get("name"): g
    for g in board.findall("geom")
}

def change(name, pos, size):
    g = geoms[name]
    g.set("pos", " ".join(f"{v:.7f}" for v in pos))
    g.set("size", " ".join(f"{v:.7f}" for v in size))

# Keep the existing board-center world location for now.
# The final placement relative to the workstation is
# a separate calibration step.

side_half = 0.003
change("left_frame",
       [-width/2 + side_half, 0, 0],
       [side_half, 0.0045, height/2])
change("right_frame",
       [width/2 - side_half, 0, 0],
       [side_half, 0.0045, height/2])


# Add internal guides to the two outermost channels.
# The 31 mm clear opening leaves 0.34 mm per side
# for a perfectly centered 30.32 mm token.
#
# These fill the 6 mm lateral gaps between the
# original outer frame and the correct channel boundary.
for label, sign in (("left", -1), ("right", 1)):
    guide_inner_face = 3 * pitch + 0.0155
    guide_half_width = 0.003
    guide_center = sign * (
        guide_inner_face + guide_half_width
    )

    ET.SubElement(
        board, "geom",
        name=f"{label}_inner_guide",
        type="box",
        pos=f"{guide_center:.7f} 0 0",
        size=f"{guide_half_width:.7f} 0.0045 {height/2:.7f}",
        rgba="0.05 0.20 0.65 1"
    )

# Bottom support: top surface just below bottom chip.
bottom_center = -2.5 * row_pitch
floor_top = bottom_center - radius
support_half = 0.004

change("bottom_frame",
       [0, 0, floor_top - support_half],
       [width/2, 0.0045, support_half])

# Divider thickness 2 mm leaves 31 mm between
# adjacent internal divider faces.
for i in range(6):
    x = (i - 2.5) * pitch
    change(f"column_divider_{i}",
           [x, 0, 0],
           [0.001, 0.004, height/2])

# Approximate 5.7 mm internal channel gap.
# Physical chip thickness = 5.1 mm.
inner_gap = thickness + 0.0006
wall_half = (mm(b["grid_thickness"]) - inner_gap) / 4
wall_center = inner_gap/2 + wall_half

for name, sign in (
    ("channel_front", -1),
    ("channel_back", 1)
):
    change(name,
           [0, sign * wall_center, 0],
           [width/2, wall_half, height/2])

# Reposition the original circular grid outlines.
# Original centers were 45 mm apart in both axes.
# Preserve each segment's existing orientation.
pattern = re.compile(r"face_r(\d+)_c(\d+)_s(\d+)")

for name, geom in geoms.items():
    match = pattern.fullmatch(name or "")
    if not match:
        continue

    row, col, segment = map(int, match.groups())

    original = [
        float(v) for v in geom.get("pos").split()
    ]

    old_cx = (col - 3) * 0.045
    old_cz = (row - 2.5) * 0.045

    new_cx = (col - 3) * pitch
    new_cz = (row - 2.5) * row_pitch

    # Scale the circular outlines to fit the new chips.
    scale = radius / 0.020

    geom.set(
        "pos",
        f"{new_cx + (original[0]-old_cx)*scale:.7f} "
        f"{-0.0055:.7f} "
        f"{new_cz + (original[2]-old_cz)*scale:.7f}"
    )

    old_size = [
        float(v) for v in geom.get("size").split()
    ]
    geom.set(
        "size",
        f"{old_size[0]*scale:.7f} "
        f"0.0005 "
        f"{old_size[2]*scale:.7f}"
    )

# Reposition visual-only game markers.
for geom in board.findall("geom"):
    name = geom.get("name", "")
    m = re.fullmatch(r"game_token_r(\d+)_c(\d+)", name)
    if not m:
        continue

    row, col = map(int, m.groups())
    geom.set(
        "pos",
        f"{(col-3)*pitch:.7f} -0.006 "
        f"{(row-2.5)*row_pitch:.7f}"
    )
    geom.set("size", f"{radius*0.95:.7f} 0.002")

# Resize pickup token plus every dynamic pool token.
physical = 0
for geom in root.iter("geom"):
    name = geom.get("name", "")
    if name == "red_token_geom" or re.fullmatch(
        r"red_token_geom_piece\d{2}", name
    ):
        geom.set("size", f"{radius:.7f} {thickness/2:.7f}")
        physical += 1

assert physical == 43, f"Expected 43 physical tokens, got {physical}"

tree.write(OUTPUT, encoding="unicode")

model = mujoco.MjModel.from_xml_path(str(OUTPUT))

assert model.nu == 8
assert model.nsite == 11

print("\n=== MEASURED UR10e SCENE ===")
print("Compilation: PASS")
print("Output:", OUTPUT)
print("Actuators:", model.nu)
print("Sites:", model.nsite)
print("Physical tokens resized:", physical)
print("Columns:", b["columns"])
print("Column pitch:", b["column_spacing"], "mm")
print("Row pitch:", b["row_spacing"], "mm")
print("Token diameter:", chip["diameter"], "mm")
print("Token thickness:", chip["thickness"], "mm")
print("Old UR10e model: unchanged")
