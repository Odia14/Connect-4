"""Install the measured V3 holder in a copy of the UR10e scene."""

from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

SRC = Path("models/connect4_ur10e_real_aligned.xml")
OUT = Path("models/connect4_ur10e_v3_holder.xml")

tree = ET.parse(SRC)
root = tree.getroot()

holder = root.find(".//body[@name='token_holder']")
token = root.find(".//body[@name='red_token']")

assert holder is not None, "Token holder body missing"
assert token is not None, "Pickup token body missing"

# V3 dimensions in meters.
base_x = 0.080
base_y = 0.060
base_z = 0.008

slot_length = 0.024
slot_width = 0.0058
slot_depth = 0.008

token_radius = 0.03032 / 2
token_thickness = 0.0051

# Holder body origin remains on tabletop: Z = 0.750.
holder_xyz = np.fromstring(holder.get("pos"), sep=" ")

# Replace only holder geometry.
for geom in list(holder.findall("geom")):
    holder.remove(geom)

# Solid base. Top surface is 8 mm above tabletop.
ET.SubElement(
    holder, "geom",
    name="holder_base",
    type="box",
    pos="0 0 0.004",
    size="0.040 0.030 0.004",
    rgba="0.25 0.25 0.28 1"
)

# Opposing walls create a 5.8 mm clear channel.
# The walls rise 8 mm above the base surface.
wall_half_width = 0.003
wall_half_height = slot_depth / 2
wall_y = slot_width / 2 + wall_half_width
wall_z = base_z + wall_half_height

for name, sign in (
    ("holder_front", -1),
    ("holder_back", 1)
):
    ET.SubElement(
        holder, "geom",
        name=name,
        type="box",
        pos=f"0 {sign*wall_y:.7f} {wall_z:.7f}",
        size=f"{slot_length/2:.7f} "
             f"{wall_half_width:.7f} "
             f"{wall_half_height:.7f}",
        rgba="0.25 0.25 0.28 1"
    )

# The lower edge of the upright token touches
# the slot floor (top of the base).
floor_z = holder_xyz[2] + base_z
token_center_z = floor_z + token_radius

# Preserve the token's existing X/Y alignment.
old_token_xyz = np.fromstring(token.get("pos"), sep=" ")
old_token_xyz[2] = token_center_z
token.set(
    "pos",
    " ".join(f"{v:.7f}" for v in old_token_xyz)
)

tree.write(OUT, encoding="unicode")

# Compile and verify.
m = mujoco.MjModel.from_xml_path(str(OUT))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

assert m.nu == 8
assert m.nsite == 11

holder_pos = d.xpos[m.body("token_holder").id]
token_pos = d.xpos[m.body("red_token").id]

print("\n=== UR10e V3 HOLDER ===")
print("Compilation: PASS")
print("Model:", OUT)
print("Holder position:", np.round(holder_pos, 5))
print("Token position:", np.round(token_pos, 5))
print("Slot clear width:", slot_width*1000, "mm")
print("Slot depth:", slot_depth*1000, "mm")
print("Token thickness:", token_thickness*1000, "mm")
print("Side clearance:",
      round((slot_width-token_thickness)*500, 3),
      "mm per side")
print("UR10e actuators:", m.nu)
