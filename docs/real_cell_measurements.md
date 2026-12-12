# Real cell measurement sheet (UR12e + Connect-4)

Fill in the **Your value** column. Send it back and I will re-solve the poses,
set `pan_offset`, and update the scene. Rows marked **(R)** are required;
**(N)** are nice to have.

**Safety.** Everything marked "ruler" needs only a tape measure and no robot
power. Anything marked "pendant" moves or reads the arm: do it with Nivii
present, a spotter at the emergency stop, speed slider at 10 percent, and
fingertips never between the arm and the table. If unsure, measure with the
ruler and skip the pendant rows.

**Reference point.** Measure everything from the **robot base axis**: the
vertical centreline of the round base, at the table surface. Call that point
the *origin*. Horizontal distances are along the table surface. "Toward the
board" is the direction from the origin to the board's centre.

Units: millimetres. The sim value is in brackets after the description.

Measured 2026-12-11 by the team: the filled values below marked "measured".
Still open: everything in sections A, C (pickup), D, E, F, G and H, plus B1 to B4.

---

## Differences from the simulation (from the measurements so far)

| Quantity | Sim | Real | Effect |
|----------|-----|------|--------|
| Token diameter | 40 | 30.32 | grasp width and slot fit change |
| Token thickness | 8 | 5.1 | |
| Column / row spacing | 45 / 40 | 33 / 33 | every release pose moves |
| Top entry height above table | 545 | 243 | board is about 300 lower, so all column poses are wrong |
| Slot opening width | about 43 | 31 | clearance for the token is only 0.68 mm (31 - 30.32) |
| Slot depth | about 14 | 8 | |

**Consequences.** The poses in `results/` and every `connect4_*` scene use the
simulated board, so none of them can be sent to the real robot. The simulated
board stands on legs at 260 mm and is about 325 mm wide; the real one sits on
a 23 mm base and is 253 mm wide. The scene needs to be rebuilt from these
numbers. Also, a token only 0.68 mm narrower than its opening has to be
placed to well under half a millimetre across the slot, which is tighter than
the board position can be measured by ruler. Expect to need a funnel or
lead-in guide on top of the board, or a drop-from-height routine that lets
the board guide the token.

---

## A. Robot and table

| # | What | Sim assumes | Your value |
|---|------|-------------|------------|
| A1 (R) | Table top height above floor | 750 | |
| A2 (R) | Table top size: length x width | 1200 x 700 | |
| A3 (R) | Origin position on the table: distance to the table edge **away from** the board, and to the edge **toward** the board; also distance to the front and back edges | 280 away, 920 toward, centred on the width | |
| A4 (R) | Is the robot base bolted/clamped to the table, or free-standing on the floor? | table-mounted | |
| A5 (R) | Direction the arm points when **shoulder_pan = 0**: toward the board, away from it, or sideways (left/right looking from behind the robot). Read it from the pendant's Move tab, Joint position, only at Home, no jogging needed | sim frame is rotated 180 deg from ROS | |
| A6 (N) | Nearest wall or fixed obstacle to the robot, and its distance | none | |

## B. Board (the Connect-4 frame)

| # | What | Sim assumes | Your value |
|---|------|-------------|------------|
| B1 (R) | Horizontal distance, origin to **column 1** slot centre, along the table | 755 | |
| B2 (R) | Same for **column 7** | 485 | |
| B3 (R) | Sideways offset of the slot line from the origin (0 = directly in line) | 0 | |
| B4 (R) | Which way do the columns run: column 1 is nearest to or farthest from the robot? | col 1 farthest, col 7 nearest | |
| B5 (R) | Column spacing (centre to centre) | 45 | **33** (measured) |
| B6 (R) | Height of the **top of the board** above the table top | 545 | **243** (measured: top entry height above tabletop) |
| B7 (R) | Height of the **bottom row's token centre** above the table top | 288 | about 46 (derived: 23 base + 7 margin + 16.5; please confirm) |
| B8 (R) | Row spacing (centre to centre) | 40 | **33** (measured) |
| B9 (R) | Slot opening width between the dividers (the gap a token falls through) | about 43 | **31** (measured: top entry width) |
| B10 (R) | Slot depth front to back (the space the token sits in) | about 14 | **8** (measured: top entry depth); board is 9 thick |
| B11 (R) | Board tilt: does it stand vertical on a flat base? Any lean or wobble? | vertical, rigid | |
| B12 (N) | Is the board fixed to the table, or can a robot touch move it? | fixed | |
| B13 (N) | Photo of the board from the robot side and from above | | |
| B14 (R) | Playing grid size: width x height x thickness | about 325 x 290 x 24 | **253 x 212 x 9** (measured) |
| B15 (R) | Supporting base: width x depth x height | stand legs, board bottom 260 above table | **256 x 252 x 23** (measured) |

## C. Tokens and pickup

| # | What | Sim assumes | Your value |
|---|------|-------------|------------|
| C1 (R) | Token diameter | 40 | **30.32** (measured) |
| C2 (R) | Token thickness | 8 | **5.1** (measured) |
| C3 (R) | Token mass (one) | 10 g | |
| C4 (R) | Pickup spot: horizontal distance from origin, toward the board | 370 | |
| C5 (R) | Pickup spot: sideways offset (left or right of the line to the board) | 200 | |
| C6 (R) | Token resting height above the table (centre) | 33 | |
| C7 (R) | How are tokens presented: lying flat, standing on edge, stacked, in a holder? | one token in a holder | |
| C8 (R) | Do you need to pick several tokens in turn? Where does the next one come from? | single | |

## D. Gripper (Hande-E)

| # | What | Sim assumes | Your value |
|---|------|-------------|------------|
| D1 (R) | Gripper opening that grips the token (edge grip) | token 40, max opening 50 | |
| D2 (R) | Does a token slip with the gripper's low force setting? | n/a | |
| D3 (R) | Camera and cable positions on the gripper (side, how far they stick out) | not modelled | |
| D4 (N) | Tool centre point offset set on the pendant (Installation, read only) | 150 beyond flange in my tool site | |
| D5 (N) | Does the gripper activate and open/close from the pendant (UR+)? | n/a | |

## E. Clearance and no-go zones

| # | What | Sim assumes | Your value |
|---|------|-------------|------------|
| E1 (R) | Anything else on the table or in the reach zone (cables, clamps, monitors, bags) | nothing | |
| E2 (R) | Lowest safe height for the gripper above the table away from the board (the lab guide uses 150 for Activity 2; the sim has no rule) | none set | |
| E3 (R) | Is there a ceiling light, shelf or cable overhead within 1.5 m of the base? | nothing | |
| E4 (N) | Places the arm must never go (human standing spot, door) | none | |

## F. Robot facts to confirm (pendant, read only)

| # | What | Lab guide says | Your value |
|---|------|----------------|------------|
| F1 (R) | Safety checksum at top right | 0308 AC38 | |
| F2 (R) | Payload on the Initialize screen | 1.370 kg | |
| F3 (R) | Robot IP (Menu, About) | 10.18.1.106 | |
| F4 (R) | Joint angles at the **Home** pose in degrees (Move tab, Home button) | pan -0.5, lift -90, elbow -90, wrist 1 -90, wrist 2 90, wrist 3 0 | |
| F5 (N) | Joint angles at the **park** pose | not recorded | |

## G. Best option: Base-frame readings with the pendant (optional)

If Nivii is present and you can safely jog, these give me the exact numbers
and let me skip most ruler rows. Use the Move tab with **Feature = Base**.
Move the gripper tip (do not touch anything hard) to each point and write down
the TCP **X, Y, Z in mm**.

| # | Point | X | Y | Z |
|---|-------|---|---|---|
| G1 | Directly above **column 1** slot centre, 2 cm above the board top | | | |
| G2 | Directly above **column 7** slot centre, 2 cm above the board top | | | |
| G3 | Directly above the pickup token, 5 cm above it | | | |
| G4 | Table surface, directly under the robot base axis (tip just above the table) | | | |

## H. Logistics

| # | Question | Your answer |
|---|----------|-------------|
| H1 | When is Nivii next available for a first ROS run? | |
| H2 | Can you use URSim (Option B, Docker) on the lab PC? | |
| H3 | Which deadline or demo date should I plan against? | |

---

**How I will use this.** B1 to B7 and A5 give the board position and the
`pan_offset` that ties the sim frame to the real one. C4 to C7 give the pickup
pose. D and E set the safe heights and the gripper widths. G (if you have it)
replaces all of that with direct readings. I will then update the scene,
re-solve `results/`, and run the dry-run bridge before anything moves.
