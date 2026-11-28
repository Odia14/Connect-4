
"""Add a simple upright token holder to the Connect-4 simulation."""

from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco

source = Path("models/connect4_ur10e_token.xml")
output = Path("models/connect4_ur10e_holder.xml")

tree = ET.parse(source)
root = tree.getroot()
world = root.find("worldbody")

if world is None:
    raise RuntimeError("Missing worldbody")

x, y = -0.05, -0.20
table_z = 0.75

holder = ET.SubElement(world, "body", {
    "name": "token_holder",
    "pos": f"{x} {y} {table_z}",
})

def add_box(name, pos, size):
    ET.SubElement(holder, "geom", {
        "name": name,
        "type": "box",
        "pos": pos,
        "size": size,
        "rgba": "0.25 0.25 0.28 1",
    })

# Base: 54 mm long, 40 mm wide, 12 mm high
add_box("holder_base", "0 0 0.006", "0.027 0.020 0.006")

# Two guides leave a nominal 10 mm slot along Y
add_box("holder_front", "0 -0.008 0.016", "0.027 0.003 0.004")
add_box("holder_back", "0 0.008 0.016", "0.027 0.003 0.004")

# Position the upright token above the holder base.
token = next(
    b for b in world.findall("body")
    if b.get("name") == "red_token"
)
token.set("pos", f"{x} {y} {table_z + 0.012 + 0.020}")

root.set("model", "connect4_ur10e_holder")

ET.indent(tree, space="  ")
tree.write(output, encoding="unicode", xml_declaration=True)

model = mujoco.MjModel.from_xml_path(str(output))

print("Created:", output)
print("Bodies:", model.nbody)
print("Geometries:", model.ngeom)
print("PASS: Holder scene compiled successfully.")
