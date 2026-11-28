
"""Enable free-body physics for the Connect-4 token."""

from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco

source = Path("models/connect4_ur10e_holder.xml")
output = Path("models/connect4_ur10e_holder_physics.xml")

tree = ET.parse(source)
root = tree.getroot()

token = next(
    body for body in root.iter("body")
    if body.get("name") == "red_token"
)

# Give the token six degrees of freedom.
ET.SubElement(token, "freejoint", {
    "name": "red_token_freejoint"
})

geom = next(
    g for g in token.findall("geom")
    if g.get("name") == "red_token_geom"
)

# Enable collision detection.
geom.set("contype", "1")
geom.set("conaffinity", "1")

# Provisional token mass: 10 grams.
geom.set("mass", "0.01")
geom.set("friction", "0.8 0.005 0.0001")

# Start slightly above the holder surface
# to avoid initial penetration.
position = [
    float(v) for v in token.get("pos").split()
]
position[2] += 0.001

token.set(
    "pos",
    " ".join(str(v) for v in position)
)

root.set("model", "connect4_holder_physics")

ET.indent(tree, space="  ")
tree.write(
    output,
    encoding="unicode",
    xml_declaration=True
)

model = mujoco.MjModel.from_xml_path(str(output))

print("Created:", output)
print("Joints:", model.njnt)
print("Degrees of freedom:", model.nv)
print("Token collision enabled:", bool(
    model.geom("red_token_geom").contype[0]
))
print("PASS: Physics-enabled scene compiled.")
