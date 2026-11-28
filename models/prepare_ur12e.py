from pathlib import Path
import xml.etree.ElementTree as ET

project = Path.home() / "connect4_robot"
source = project / "models/ur12e.urdf"
output = project / "models/ur12e_mujoco.urdf"

description = (
    Path.home()
    / "robot_connect4"
    / "Universal_Robots_ROS2_Description"
)

tree = ET.parse(source)
root = tree.getroot()

# Remove DAE-based visual geometry for the initial test.
for link in root.findall("link"):
    for visual in link.findall("visual"):
        link.remove(visual)

# Resolve collision mesh paths.
mesh_count = 0

for mesh in root.findall(".//collision/geometry/mesh"):
    filename = mesh.get("filename")

    if not filename:
        continue

    prefix = "package://ur_description/"

    if filename.startswith(prefix):
        relative = filename[len(prefix):]
        resolved = description / relative

        if not resolved.is_file():
            raise FileNotFoundError(resolved)

        mesh.set("filename", str(resolved))
        mesh_count += 1

tree.write(output, encoding="utf-8",
           xml_declaration=True)

print("Prepared:", output)
print("Collision meshes resolved:", mesh_count)
