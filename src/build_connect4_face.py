"""Add a visible Connect-4 faceplate with 42 circular openings."""
from pathlib import Path
import xml.etree.ElementTree as ET
import math
import mujoco

source = Path("models/connect4_ur10e_clear_board_v2.xml")
output = Path("models/connect4_ur10e_final_board.xml")

tree = ET.parse(source)
root = tree.getroot()

board = root.find(".//body[@name='connect4_board']")
if board is None:
    raise RuntimeError("Board not found")

# The faceplate will sit at the front of the functional board.
# All faceplate pieces are visual-only.
FACE_Y = -0.0125
THICKNESS = 0.001
PITCH = 0.045
RADIUS = 0.0205
SEGMENTS = 24

# Build a ring of narrow blue pieces around each opening.
for row in range(6):
    for col in range(7):
        cx = -0.135 + col * PITCH
        cz = -0.1125 + row * PITCH

        for k in range(SEGMENTS):
            a0 = 2*math.pi*k/SEGMENTS
            a1 = 2*math.pi*(k+1)/SEGMENTS
            mid = (a0+a1)/2

            # Each segment is a short rectangular bar
            # tangent to the opening.
            radius = RADIUS + 0.0015

            x = cx + radius*math.cos(mid)
            z = cz + radius*math.sin(mid)

            tangent_angle = mid + math.pi/2

            half_length = radius * math.sin(math.pi/SEGMENTS)
            half_width = 0.0016

            # Rotation around the Y axis.
            qw = math.cos(tangent_angle/2)
            qy = math.sin(tangent_angle/2)

            ET.SubElement(board, "geom", {
                "name": f"face_r{row}_c{col}_s{k}",
                "type": "box",
                "pos": f"{x:.6f} {FACE_Y:.6f} {z:.6f}",
                "size": f"{half_length:.6f} {THICKNESS:.6f} {half_width:.6f}",
                "quat": f"{qw:.6f} 0 {qy:.6f} 0",
                "rgba": "0.06 0.25 0.85 1",
                "contype": "0",
                "conaffinity": "0",
            })

tree.write(output, encoding="unicode")

m = mujoco.MjModel.from_xml_path(str(output))

print("Created:", output)
print("Visual face segments added:", 6*7*SEGMENTS)
print("Model loaded successfully.")
print("Physics guides retained.")
