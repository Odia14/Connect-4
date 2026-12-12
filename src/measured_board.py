"""Board geometry read from the compiled MuJoCo scene.

Replaces the legacy hardcoded constants (X_CENTER = -0.435,
SPACING = 0.045, BOTTOM_Z = 1.038, ...) so the controller, game
loop and pose generator all agree with whatever board is loaded.
"""

import json
from pathlib import Path

import mujoco

CONFIG = Path("config/physical_connect4_board.json")


class MeasuredBoard:
    def __init__(self, m, d, config=CONFIG):
        cfg = json.loads(Path(config).read_text())
        mujoco.mj_forward(m, d)

        board = m.body("connect4_board").id
        self.center = d.xpos[board].copy()
        self.y = float(self.center[1])
        self.pitch = cfg["board"]["column_spacing"] / 1000
        self.radius = cfg["token"]["diameter"] / 2000

        def top(name):
            g = m.geom(name).id
            return float(d.geom_xpos[g, 2] + m.geom_size[g, 2])

        # Highest collidable board surface the token must clear.
        self.top_z = max(
            top(m.geom(i).name)
            for i in range(m.ngeom)
            if m.geom_bodyid[i] == board
            and m.geom_contype[i]
            and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX
        )
        self.floor_z = top("bottom_frame")

        # Tokens rest on one another, so they stack at one token
        # diameter, not at the board's 33 mm hole spacing.
        self.stack_pitch = 2 * self.radius
        self.bottom_z = self.floor_z + self.radius

        # Robot release: token bottom edge level with the board top.
        self.release_z = self.top_z + self.radius
        # Human drop: a little higher so it never starts in contact.
        self.drop_z = self.top_z + self.radius + 0.010

    def column_x(self, column):
        """World X of a 1-based column centre."""
        return float(self.center[0] + (column - 4) * self.pitch)

    def row_z(self, row):
        """World Z of a resting token in a 0-based row."""
        return self.bottom_z + row * self.stack_pitch
