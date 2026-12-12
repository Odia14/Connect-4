"""Shared helpers for the Connect-4 / UR12e project.

Robot-agnostic: switching to the UR10e only means changing JOINTS (and the
numbers below). Everything is looked up by NAME, never by qpos[:6].
"""
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

# Real UR12e home pose, from /joint_states. That topic lists joints
# alphabetically (elbow, shoulder_lift, shoulder_pan, wrist_1, wrist_2,
# wrist_3); reordered here into JOINTS order.
UR12E_HOME = np.array([-0.0092066, -1.5708109, -1.5707928,
                       -1.5707741, 1.5707896, 0.0])
HOME = UR12E_HOME.copy()
if os.environ.get("ARM", "ur12e").lower() == "ur10e":
    # Menagerie UR10e: its pan zero is rotated 180 deg from the URDF-imported
    # UR12e, so use Menagerie's own home keyframe (arm facing sideways).
    HOME = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])

# UR12e effort limits, matching models/ur12e.urdf (330/330/150/54/54/54 N*m).
TORQUE_LIMITS = np.array([330., 330., 150., 54., 54., 54.])

# Reflected rotor inertia (kg*m^2). Imported model has ZERO armature, which is
# unphysical and is what made the wrists so touchy. Tunable starting values.
ARMATURE = np.array([0.50, 0.50, 0.25, 0.05, 0.05, 0.03])


class Arm:
    """Name-based index bookkeeping for the six arm joints."""

    def __init__(self, model):
        self.joint_ids = []
        for name in JOINTS:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise KeyError(f"joint '{name}' not found in model")
            self.joint_ids.append(jid)
        self.qidx = np.array([model.jnt_qposadr[j] for j in self.joint_ids])
        self.vidx = np.array([model.jnt_dofadr[j] for j in self.joint_ids])

        # actuator driving each joint (do not assume data.ctrl order)
        self.aidx = []
        for jid in self.joint_ids:
            found = [a for a in range(model.nu)
                     if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                     and model.actuator_trnid[a, 0] == jid]
            if len(found) != 1:
                raise RuntimeError(
                    f"expected 1 actuator on joint id {jid}, found {found}")
            self.aidx.append(found[0])
        self.aidx = np.array(self.aidx)
        if not np.allclose(model.actuator_gear[self.aidx, 0], 1.0):
            print("WARNING: actuator gear != 1; torque commands are scaled.")

        lo = np.full(6, -np.inf)
        hi = np.full(6, np.inf)
        for i, jid in enumerate(self.joint_ids):
            if model.jnt_limited[jid]:
                lo[i], hi[i] = model.jnt_range[jid]
        self.lo, self.hi = lo, hi

    def q(self, data):
        return data.qpos[self.qidx].copy()

    def dq(self, data):
        return data.qvel[self.vidx].copy()

    def set_q(self, data, q, dq=None):
        data.qpos[self.qidx] = q
        data.qvel[self.vidx] = 0.0 if dq is None else dq


def configure_dynamics(model, data, arm, armature=ARMATURE,
                       torque_limits=TORQUE_LIMITS):
    """Runtime overrides. Move these into the MJCF once you are happy."""
    current = model.dof_armature[arm.vidx].copy()
    # keep armature the model already defines (Menagerie); fill zeros only
    model.dof_armature[arm.vidx] = np.where(current > 0, current, armature)
    print(f"[dynamics] armature in use: {np.round(model.dof_armature[arm.vidx], 4)}")
    print(f"[dynamics] joint damping   : {np.round(model.dof_damping[arm.vidx], 4)}")
    print(f"[dynamics] joint frictionl.: {np.round(model.dof_frictionloss[arm.vidx], 4)}")
    model.actuator_ctrllimited[arm.aidx] = 1
    model.actuator_ctrlrange[arm.aidx, 0] = -torque_limits
    model.actuator_ctrlrange[arm.aidx, 1] = torque_limits
    model.actuator_forcelimited[arm.aidx] = 1
    model.actuator_forcerange[arm.aidx, 0] = -torque_limits
    model.actuator_forcerange[arm.aidx, 1] = torque_limits
    mujoco.mj_setConst(model, data)  # refresh derived constants


def min_jerk(q0, q1, t, T):
    """Quintic rest-to-rest trajectory. Returns q, dq, ddq at time t."""
    s = float(np.clip(t / T, 0.0, 1.0))
    d = q1 - q0
    pos = q0 + d * (10 * s**3 - 15 * s**4 + 6 * s**5)
    vel = d * (30 * s**2 - 60 * s**3 + 30 * s**4) / T
    acc = d * (60 * s - 180 * s**2 + 120 * s**3) / T**2
    return pos, vel, acc


def ensure_tool_site(xml_path, tool_length=0.15, site_name="tool_site",
                     flange_t=None, sign=None):
    """Make sure the model has a tool site on wrist_3_link.

    The URDF import fused the fixed flange/tool0 links away, so there is no
    attachment site. The tool axis of a UR is the wrist_3 joint axis, and the
    flange is the far end of the wrist_3 mesh along that axis, so we find both
    from the compiled model. `tool_length` extends beyond the flange to
    where a token would sit (gripper stand-in).

    Returns (path_to_xml_with_site, site_name). Writes <stem>_tool.xml next
    to the input so relative mesh paths keep working.
    """
    xml_path = Path(xml_path)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name) >= 0:
        return xml_path, site_name

    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_3_joint")
    bid = int(model.jnt_bodyid[jid])
    body_name = model.body(bid).name
    axis = np.array(model.jnt_axis[jid], dtype=float)
    axis /= np.linalg.norm(axis)
    anchor = np.array(model.jnt_pos[jid], dtype=float)

    extents = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != bid:
            continue
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = int(model.geom_dataid[g])
        adr = int(model.mesh_vertadr[mid])
        num = int(model.mesh_vertnum[mid])
        verts = np.array(model.mesh_vert[adr:adr + num]).reshape(-1, 3)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, model.geom_quat[g])
        R = R.reshape(3, 3)
        verts_body = verts @ R.T + model.geom_pos[g]
        extents.append((verts_body - anchor) @ axis)
    if not extents:
        raise RuntimeError("no mesh geoms on wrist_3_link; cannot place site")
    t = np.concatenate(extents)
    print(f"[tool site] wrist_3 mesh spans {t.min():+.4f} .. {t.max():+.4f} m "
          f"along the joint axis {np.round(axis, 3)}")
    if flange_t is None or sign is None:
        # GUESS (known to be unreliable): flange = far end from the origin.
        t_far = t.max() if t.max() > -t.min() else t.min()
        flange_t = t_far if flange_t is None else flange_t
        sign = (1.0 if t_far >= 0 else -1.0) if sign is None else sign
        print("[tool site] WARNING: flange position/direction GUESSED from "
              "mesh extent. Verify against tool0 in models/ur12e.urdf and "
              "pass flange_t / sign explicitly.")
    sign = 1.0 if sign >= 0 else -1.0
    pos = anchor + axis * (flange_t + sign * tool_length)
    zaxis = axis * sign
    print(f"[tool site] body={body_name} flange_t={flange_t:+.4f} m, "
          f"tool direction = {'+' if sign > 0 else '-'}axis, "
          f"tool_length={tool_length} m")

    tree = ET.parse(xml_path)
    root = tree.getroot()
    body = next(b for b in root.iter("body") if b.get("name") == body_name)
    ET.SubElement(body, "site", {
        "name": site_name,
        "pos": " ".join(f"{v:.6f}" for v in pos),
        "zaxis": " ".join(f"{v:.6f}" for v in zaxis),
        "size": "0.01", "rgba": "1 0 0 1"})
    out = xml_path.with_name(xml_path.stem + "_tool.xml")
    tree.write(out, encoding="unicode", xml_declaration=True)
    print(f"[tool site] wrote {out}")
    return out, site_name
