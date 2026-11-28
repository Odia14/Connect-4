
"""Add one upright Connect-4 token to the UR10e/Hand-E scene."""

import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco

source = Path("models/connect4_ur10e_hande.xml")
output = Path("models/connect4_ur10e_token.xml")

tree = ET.parse(source)
root = tree.getroot()
world = root.find("worldbody")

if world is None:
    raise RuntimeError("Missing worldbody")

# Upright disc staged on the 0.75 m high tabletop.
# Fixed for geometry inspection; dynamics come later.
token = ET.SubElement(world, "body", {
    "name": "red_token",
    "pos": "-0.05 -0.20 0.770",
})

ET.SubElement(token, "geom", {
    "name": "red_token_geom",
    "type": "cylinder",
    "size": "0.020 0.004",
    "quat": "0.70710678 0.70710678 0 0",
    "rgba": "0.9 0.1 0.08 1",
    "contype": "0",
    "conaffinity": "0",
})

root.set("model", "connect4_ur10e_token")

ET.indent(tree, space="  ")
tree.write(output, encoding="unicode", xml_declaration=True)

model = mujoco.MjModel.from_xml_path(str(output))

print("Created:", output)
print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("Token geometry:", model.geom("red_token_geom").name)
print("PASS: Token scene compiled successfully.")
