"""Build a Connect-4 game board with 42 independent physical tokens.

Preserves the validated persistent-game model.
Unused tokens begin parked, hidden, and gravity-compensated.
"""

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

SOURCE = Path("models/connect4_ur10e_persistent_game.xml")
OUTPUT = Path("models/connect4_ur10e_physical_game.xml")

tree = ET.parse(SOURCE)
root = tree.getroot()

board = root.find(".//body[@name='connect4_board']")
if board is None:
    raise RuntimeError("Board body not found")

# Narrow the channel to 8.4 mm internal width.
front = board.find("./geom[@name='channel_front']")
back = board.find("./geom[@name='channel_back']")

if front is None or back is None:
    raise RuntimeError("Channel guide walls not found")

front.set("pos", "0 -0.0062 -0.005")
back.set("pos", "0 0.0062 -0.005")

# Preserve the successful stiff-contact configuration.
for name in (
    "channel_front",
    "channel_back",
    "bottom_frame",
    "red_token_geom",
):
    geom = root.find(f".//geom[@name='{name}']")
    if geom is None:
        raise RuntimeError(f"Missing geometry: {name}")

    geom.set("solref", "0.002 1")
    geom.set("solimp", "0.99 0.999 0.0001")
    geom.set("friction", "1 0.005 0.0001")

# Locate the original physical token as our template.
original = next(
    (
        body for body in root.iter("body")
        if body.find(
            "./freejoint[@name='red_token_freejoint']"
        ) is not None
    ),
    None
)

if original is None:
    raise RuntimeError("Physical token body not found")

parent = next(
    (p for p in root.iter() if original in list(p)),
    None
)

if parent is None:
    raise RuntimeError("Token parent body not found")

# Create 42 independent pieces for the game.
# The original pickup token remains unchanged.
for number in range(42):
    token = deepcopy(original)
    suffix = f"_piece{number:02d}"

    for elem in token.iter():
        if "name" in elem.attrib:
            elem.set("name", elem.get("name") + suffix)

    # Park pieces outside the workstation.
    # Each new token will be activated during gameplay.
    token.set("pos", "0.6 -0.6 0.8")
    token.set("gravcomp", "1")

    geom = token.find(
        f".//geom[@name='red_token_geom{suffix}']"
    )

    if geom is None:
        raise RuntimeError(f"Token geom {number} missing")

    geom.set("rgba", "1 0.85 0 0")
    # Compile each token as collision-capable.
    # Runtime initialization will disable inactive pieces.
    geom.set("contype", "1")
    geom.set("conaffinity", "1")
    geom.set("solref", "0.002 1")
    geom.set("solimp", "0.99 0.999 0.0001")
    geom.set("friction", "1 0.005 0.0001")

    parent.append(token)

tree.write(OUTPUT, encoding="unicode")

# Verify that MuJoCo can compile the full game model.
m = mujoco.MjModel.from_xml_path(str(OUTPUT))

for number in range(42):
    suffix = f"_piece{number:02d}"

    m.joint("red_token_freejoint" + suffix)
    m.geom("red_token_geom" + suffix)

print("\n=== PHYSICAL GAME MODEL ===")
print("Output:", OUTPUT)
print("Physical game tokens: 42")
print("Independent token joints: verified")
print("Robot and board: retained")
print("Channel width: 8.4 mm")
print("Stiff contacts: enabled")
print("Inactive tokens: parked")
print("Model compilation: PASS")
print("Total bodies:", m.nbody)
print("Total geoms:", m.ngeom)
print("Total DOFs:", m.nv)
