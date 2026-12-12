"""Rebuild the Connect-4 scenes from the REAL board and token measurements.

Source of numbers: docs/real_cell_measurements.md (measured 2026-12-11).
Takes the UR12e scenes (robot, table, gripper, pickup token untouched) and
replaces the simulated board (325 x 290 mm on 260 mm legs, 45/40 mm pitch,
40 mm tokens) with the real one (255 x 195 x 13 mm on a 26 mm base, 35 mm
pitch, 30.32 x 5.1 mm tokens).

Usage:  python src/build_real_cell_scene.py [--funnel]
Writes: models/connect4_real_final_board.xml
        models/connect4_real_physical_game.xml
With --funnel the file names get a _funnel suffix and a lead-in hopper is
added on top of the board (the sheet warns the token has only 0.68 mm of
clearance in the slot).

Board frame: the board body origin is the centre of the 255 x 195 grid in
x and z, and the middle of the slot in y. Everything is derived from the
constants below, so when B1 to B4 and the pickup rows are measured, edit
ONLY this block and rerun.

PLACEHOLDERS (not measured yet; still the simulation's values):
  PICKUP_*         token holder position (C4, C5, C6, C7).
  TOKEN_MASS_KG    C3.
Table height, size and position (A1 to A3) are measured; see the A3 note.
"""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

# ---- measured (mm -> m) -----------------------------------------------
MM = 1e-3
TOKEN_D = 30.32 * MM          # C1
TOKEN_T = 5.1 * MM            # C2
PITCH = 34.67 * MM            # B5 (calipers, left wall col 3 to left wall col 4); also used for rows (B8)
ENTRY_Z = 243 * MM            # B6 top entry above table
ROW0_Z = (26 + 7 + 35 / 2) * MM   # B7 hole centre: base 26 + 7 margin + pitch/2 (derived, confirm)
SLOT_W = 35 * MM              # B9 opening width (equals the pitch)
SLOT_D = 8 * MM               # B10 depth (gap between front and back faces)
BOARD_T = 13 * MM             # B14 thickness
GRID_W = 255 * MM             # B14
GRID_H = 195 * MM             # B14
BASE_W, BASE_D, BASE_H = 261 * MM, 260 * MM, 26 * MM   # B15
NCOL, NROW = 7, 6

# Board 13 mm thick with an 8 mm slot gives 2.5 mm faces.
MIN_DIVIDER_T = 1 * MM
FACE_PLATE_T = (BOARD_T - SLOT_D) / 2

# Contact softness for board and tokens. The sim board's very stiff settings
# (0.002 / 0.99 0.999) tunnel when a token drops the 240 mm from the entry at
# ~2 m/s (it ends up inside the faces, 10 mm below the floor). These settle
# every drop height tried, 48 mm to 280 mm.
SOLREF = "0.004 1"
SOLIMP = "0.95 0.99 0.001"

# ---- placeholders (sim values until measured) ---------------------------
TABLE_TOP_Z = 810 * MM              # A1 (measured)
TABLE_LEN, TABLE_WID = 1825 * MM, 760 * MM   # A2 (measured)
TABLE_THICK = 0.05                  # sim value
# A3 (measured): robot base axis is 605 mm from the away edge and 1220 mm
# from the toward edge (sum 1825 = A2 length), centred on the width.
ROBOT_X = 0.32                      # robot_mount x in the scene (unchanged)
A3_AWAY = 605 * MM
A3_TOWARD = 1220 * MM
assert abs(A3_AWAY + A3_TOWARD - TABLE_LEN) < 1e-9
# board side is -x, so the away edge is at +x
TABLE_CENTER_XY = (ROBOT_X + A3_AWAY - TABLE_LEN / 2, 0.0)
TOKEN_MASS_KG = 0.010               # C3
# Pickup spot from the real robot's joint states with the gripper held above
# the token (2026-12-12, forward kinematics in this scene): 655 mm toward the
# board and 341 mm to the LEFT of the base axis, looking at the board. The
# sheet's ruler values C4 = 320 / C5 = 200 disagree; the holder may have been
# moved. Tool tilt was 3.1 deg, so allow a few mm. Re-derived with the
# 116.55 mm flange and 168 mm fingertips (xy moved by about 2 mm).
PICKUP_XY = (-0.3343, -0.3366)
HOLDER_BASE_H = 0.012               # holder base height, sim value

# ---- board position (from the real robot, 2026-12-12) --------------------
# The ruler values B1 = 1030 / B2 = 820 / B3 = 0 disagreed with the robot.
# The gripper was centred by eye on slot 1 and then slot 7 and the real
# joint states were read. Forward kinematics in this scene puts the fingertip
# centre at (-0.7612, -0.0154) over slot 1 (1081 mm from the base axis, tool
# tilt 1.5 deg) and (-0.5620, -0.0065) over slot 7 (882 mm, tilt 3.2 deg).
# Those are 199.3 mm apart, but 6 gaps x 34.67 mm = 208.0 mm, so the two hand
# placements disagree by ~9 mm: about +-4 mm of centring error at each end.
# The board centre is therefore the MIDPOINT of the two readings, with the
# measured pitch, no twist (the 9 mm sideways difference is the same size as
# the centring error, so it does not show a real twist). Column 1 is the
# farthest (B4). Expect +-4 mm of position error here until it is calibrated
# by touching a held token against the slot walls.
COL1_XY = (-0.7613, -0.0163)        # re-derived with the 168 mm fingertips
COL7_XY = (-0.5628, -0.0090)
# Slot-4 touch-off (2026-12-12, token held IN the slot gap, tool corrected to
# flange 116.55 + fingertips 168 mm): touching the LEFT divider of column 4
# put the fingertips at (-0.6644, -0.0107), the RIGHT divider at
# (-0.6546, -0.0111), 252-254 mm above the table. The midpoint is the slot-4
# centre and is what the board is mounted on. It agrees with the
# hand-centred slot 1 / slot 7 midpoint to under 3 mm. The two touches are 9.9 mm apart along
# the row, a little more than the ~3.4 mm of token play in a 33.67 mm
# opening, so treat this as +-3 mm until the Nivii-supervised drop test.
TOUCH4_LEFT_XY = (-0.6644, -0.0107)
TOUCH4_RIGHT_XY = (-0.6546, -0.0111)
BOARD_MOUNT_XY = ((TOUCH4_LEFT_XY[0] + TOUCH4_RIGHT_XY[0]) / 2,
                  (TOUCH4_LEFT_XY[1] + TOUCH4_RIGHT_XY[1]) / 2)

# ---- derived ------------------------------------------------------------
GRID_TOP = BASE_H + GRID_H                     # 221 mm above table
BODY_Z = BASE_H + GRID_H / 2                   # board origin above table
GUIDE_TOP = ENTRY_Z                            # walls rise to the entry lip
FLOOR_TOP = ROW0_Z - TOKEN_D / 2               # token rests here (30.8 mm)


def z_rel(z_above_table):
    return z_above_table - BODY_Z


def col_x(c):          # c = 0..6 (column 1..7), world offset from board centre
    return (c - (NCOL - 1) / 2) * PITCH


def row_z(r):          # r = 0 bottom row
    return z_rel(ROW0_Z + r * PITCH)


def geom(parent, name, typ, pos, size, rgba, solid=True, **extra):
    attrs = {"name": name, "type": typ,
             "pos": " ".join(f"{v:.6f}" for v in pos),
             "size": " ".join(f"{v:.6f}" for v in size),
             "rgba": rgba}
    if solid:
        attrs.update(contype="1", conaffinity="1",
                     solref=SOLREF, solimp=SOLIMP,
                     friction="1 0.005 0.0001")
    else:
        attrs.update(contype="0", conaffinity="0")
    attrs.update({k: str(v) for k, v in extra.items()})
    return ET.SubElement(parent, "geom", attrs)


def face_board(root):
    """Turn the robot 180 deg about its vertical axis.

    The UR12e scenes carry the Menagerie base orientation (quat 0 0 0 -1),
    whose pan zero is rotated pi from the real UR12e / ROS frame. Turning the
    base by pi makes the scene's joint angles EQUAL the real robot's joint
    angles (no pan offset anywhere), and puts the real Home pose
    (pan -0.5, lift -90, elbow -90, wrist 1 -90, wrist 2 90, wrist 3 0)
    facing the board. That is an ASSUMPTION about how the real arm is
    mounted: pan = 0 points toward the board (sheet row A5).
    """
    base = root.find(".//body[@name='base']")
    base.set("quat", "1 0 0 0")


# The Menagerie UR10e model mounts tools 100 mm from the wrist-3 origin, but
# the real UR10e/UR12e flange is d6 = 116.55 mm out. Measured on 2026-12-12:
# the robot's own TCP pose (tcp_pose_broadcaster, pendant TCP offset = 0)
# matches the wrist-3 frame + 115.6 mm along the tool axis (residual under
# 1 mm), so ROS reports the FLANGE. Without this shift the sim gripper sat
# 16.55 mm closer to the wrist than the real one, and every generated pose
# would put the real gripper about 16.5 mm lower than planned.
D6 = 0.11655
MENAGERIE_TOOL_Y = 0.100
# Hande length, measured with a ruler on 2026-12-12 (sheet row D4): flange
# face to the bottom of the fingertips is "like 168" mm, so +-3 mm. The scene
# fingers end 130 mm from the Hande body origin (pad centre 115, half height
# 15), so the whole Hande is moved out by the difference. Without this the old
# poses would have driven the real fingertips about 13 mm into the table at
# the token pickup.
FINGERTIP_FROM_FLANGE = 0.168
SCENE_PAD_BOTTOM = 0.130


def fix_flange(root):
    """Put the flange and the Hande where they really are.

    attachment_site goes to the real flange (116.55 mm from the wrist-3
    origin). The Hande body, and the tool site that marks its TCP, go further
    out so the fingertips end 168 mm from the flange.
    """
    flange = D6 - MENAGERIE_TOOL_Y
    hande = flange + (FINGERTIP_FROM_FLANGE - SCENE_PAD_BOTTOM)
    for sel, shift in ((".//site[@name='attachment_site']", flange),
                       (".//site[@name='tool_site']", hande),
                       (".//body[@name='hande']", hande)):
        e = root.find(sel)
        x, y, z = (float(v) for v in e.get("pos").split())
        e.set("pos", f"{x:.6f} {y + shift:.6f} {z:.6f}")


def retable(root):
    """Resize and raise the table (A1, A2); the robot base rides with it."""
    cx, cy = TABLE_CENTER_XY
    top = root.find(".//geom[@name='tabletop']")
    top.set("pos", f"{cx:.4f} {cy:.4f} {TABLE_TOP_Z - TABLE_THICK / 2:.4f}")
    top.set("size", f"{TABLE_LEN / 2:.4f} {TABLE_WID / 2:.4f} "
                    f"{TABLE_THICK / 2:.4f}")
    leg_h = TABLE_TOP_Z - TABLE_THICK
    inset = 0.06
    for n, sx, sy in (("front_left_leg", -1, -1), ("front_right_leg", 1, -1),
                      ("back_left_leg", -1, 1), ("back_right_leg", 1, 1)):
        g = root.find(f".//geom[@name='{n}']")
        g.set("pos", f"{cx + sx * (TABLE_LEN / 2 - inset):.4f} "
                     f"{cy + sy * (TABLE_WID / 2 - inset):.4f} "
                     f"{leg_h / 2:.4f}")
        g.set("size", f"0.025 0.025 {leg_h / 2:.4f}")
    rm = root.find(".//frame[@name='robot_mount']")
    x, y, _ = rm.get("pos").split()
    rm.set("pos", f"{x} {y} {TABLE_TOP_Z:.4f}")


def build_board(root, funnel):
    mount = root.find(".//frame[@name='board_mount']")
    board = root.find(".//body[@name='connect4_board']")
    # drop the simulated board: every geom, the sites body, and the legs
    for g in list(board):
        board.remove(g)
    for g in mount.findall("geom"):
        mount.remove(g)

    mount.set("pos", f"{BOARD_MOUNT_XY[0]:.6f} {BOARD_MOUNT_XY[1]:.6f} "
                     f"{TABLE_TOP_Z:.6f}")
    board.set("pos", f"0 0 {BODY_Z:.6f}")

    blue, dark = "0.02 0.18 0.55 1", "0.08 0.12 0.20 1"
    glass = "0.2 0.5 0.9 0.18"
    wall_zc = z_rel((BASE_H + GUIDE_TOP) / 2)
    wall_hz = (GUIDE_TOP - BASE_H) / 2
    half_d = SLOT_D / 2
    plate = FACE_PLATE_T                       # see note at the constant

    geom(board, "base_block", "box", (0, 0, z_rel(BASE_H / 2)),
         (BASE_W / 2, BASE_D / 2, BASE_H / 2), blue)
    # slot floor: the token rests 30.8 mm up, 7.8 mm above the base top
    geom(board, "slot_floor", "box",
         (0, 0, z_rel((BASE_H + FLOOR_TOP) / 2)),
         (NCOL * PITCH / 2, half_d, (FLOOR_TOP - BASE_H) / 2), dark)
    # side posts, flush with the outer slot edges
    post = (GRID_W - NCOL * PITCH) / 2
    for s, n in ((-1, "left_frame"), (1, "right_frame")):
        geom(board, n, "box",
             (s * (NCOL * PITCH / 2 + post / 2), 0, wall_zc),
             (post / 2, BOARD_T / 2, wall_hz), blue)
    # dividers between slots (outer edges are the side posts)
    # B9 = B5 = 35 mm leaves no divider thickness. With none, tokens roll
    # along the trough and leave their column in the sim, so dividers get a
    # minimum solid thickness of 1 mm: the effective opening is 34 mm, 1 mm
    # under the measured 35. Remeasure B9 between the divider faces if the
    # difference matters.
    div_w = max(PITCH - SLOT_W, MIN_DIVIDER_T)
    solid_div = True
    for k in range(1, NCOL):
        geom(board, f"column_divider_{k - 1}", "box",
             ((k - NCOL / 2) * PITCH, 0, wall_zc),
             (div_w / 2, half_d, wall_hz), "0.2 0.4 0.8 0.8",
             solid=solid_div)
    # front/back faces, translucent so tokens show
    for s, n in ((-1, "channel_front"), (1, "channel_back")):
        geom(board, n, "box", (0, s * (half_d + plate / 2), wall_zc),
             (GRID_W / 2, plate / 2, wall_hz), glass)

    # the 42 visual token markers keep their old names
    for r in range(NROW):
        for c in range(NCOL):
            geom(board, f"game_token_r{r}_c{c}", "cylinder",
                 (col_x(c), 0, row_z(r)), (TOKEN_D / 2 - 5e-4, TOKEN_T / 2),
                 "0.9 0.1 0.1 0", solid=False, euler="90 0 0", mass="0",
                 group="2")

    # target sites, 30 mm above the entry, centred over each slot
    ref = ET.SubElement(board, "body", {
        "name": "column_reference_origin",
        "pos": f"{col_x(0):.6f} 0 {z_rel(ENTRY_Z + 0.03):.6f}"})
    rep = ET.SubElement(ref, "replicate", {
        "count": str(NCOL), "sep": "_", "offset": f"{PITCH:.6f} 0 0"})
    ET.SubElement(rep, "site", {"name": "column_target", "type": "sphere",
                                "size": "0.004", "rgba": "0 1 0 1"})

    if funnel:
        # two inclined plates, 8 mm gap at the entry opening to 22 mm at top
        h, top_half = 0.015, 0.011
        tilt = ((top_half - half_d) / h)
        import math
        ang = math.degrees(math.atan(tilt))
        for s, n in ((-1, "funnel_front"), (1, "funnel_back")):
            yc = s * (half_d + top_half) / 2
            ET.SubElement(board, "geom", {
                "name": n, "type": "box",
                "pos": f"0 {yc:.6f} {z_rel(ENTRY_Z + h / 2):.6f}",
                "size": f"{GRID_W / 2:.6f} 0.0005 "
                        f"{math.hypot(h, top_half - half_d) / 2:.6f}",
                "euler": f"{-s * ang:.4f} 0 0",
                "rgba": "0.9 0.6 0.1 0.6", "contype": "1",
                "conaffinity": "1", "friction": "0.2 0.005 0.0001"})


def retune_tokens(root):
    for body in root.iter("body"):
        for g in body.findall("geom"):
            if (g.get("name") or "").startswith("red_token_geom"):
                g.set("size", f"{TOKEN_D / 2:.6f} {TOKEN_T / 2:.6f}")
                g.set("mass", f"{TOKEN_MASS_KG:.6g}")
                g.set("solref", SOLREF)
                g.set("solimp", SOLIMP)
    # holder: slot just wider than the real token, resting height follows
    rest_z = HOLDER_BASE_H + TOKEN_D / 2
    tok = root.find(".//body[@name='red_token']")
    hold = root.find(".//body[@name='token_holder']")
    tok.set("pos", f"{PICKUP_XY[0]} {PICKUP_XY[1]} "
                   f"{TABLE_TOP_Z + rest_z:.6f}")
    hold.set("pos", f"{PICKUP_XY[0]} {PICKUP_XY[1]} {TABLE_TOP_Z}")
    gap = TOKEN_T + 2e-3
    for n, s in (("holder_front", -1), ("holder_back", 1)):
        g = hold.find(f"./geom[@name='{n}']")
        g.set("pos", f"0 {s * (gap / 2 + 0.003):.6f} "
                     f"{HOLDER_BASE_H + 0.004:.6f}")


def build(src, dst, funnel):
    tree = ET.parse(src)
    root = tree.getroot()
    root.set("model", Path(dst).stem)
    face_board(root)
    fix_flange(root)
    retable(root)
    build_board(root, funnel)
    retune_tokens(root)
    ET.indent(tree)
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    print(f"{src} -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--funnel", action="store_true")
    a = ap.parse_args()
    sfx = "_funnel" if a.funnel else ""
    for s, d in (("final_board", "final_board"),
                 ("physical_game", "physical_game")):
        build(f"models/connect4_ur12e_{s}.xml",
              f"models/connect4_real_{d}{sfx}.xml", a.funnel)
