
from pathlib import Path
import xml.etree.ElementTree as ET

models = Path.home() / "connect4_robot/models"

source = models / "ur12e_pd.xml"
destination = models / "ur12e_pd_fixed.xml"

tree = ET.parse(source)
root = tree.getroot()

worldbody = root.find("worldbody")

# Find the base mesh inside the nested frame.
base_geom = None
parent_element = None

for parent in worldbody.iter():
    for child in list(parent):
        if (
            child.tag == "geom"
            and child.get("mesh") == "base"
        ):
            base_geom = child
            parent_element = parent
            break

    if base_geom is not None:
        break

if base_geom is None:
    raise RuntimeError("Base collision mesh not found")

# Remove base geometry from its original location.
parent_element.remove(base_geom)

# Create a fixed body in the same parent frame.
base_body = ET.SubElement(
    parent_element,
    "body",
    {"name": "base_collision"}
)

base_body.append(base_geom)

# Update the contact exclusion.
contact = root.find("contact")

if contact is None:
    contact = ET.SubElement(root, "contact")

for exclusion in list(contact.findall("exclude")):
    if {
        exclusion.get("body1"),
        exclusion.get("body2")
    } == {"world", "shoulder_link"}:
        contact.remove(exclusion)

ET.SubElement(
    contact,
    "exclude",
    {
        "body1": "base_collision",
        "body2": "shoulder_link"
    }
)

tree.write(
    destination,
    encoding="unicode",
    xml_declaration=True
)

print("Created:", destination)
print("Moved base mesh into base_collision body")
print("Updated base/shoulder contact exclusion")
