"""Unitree G1 (29 DoF) with two Dex3-1 hands: 43 actuated joints.

mjlab's G1 MJCF with its rubber hands swapped for the Dex3 hands in
``assets/g1_dex3/dex3_hands.xml`` (extracted from SIMPLE's
``g1_29dof_with_hand.xml`` by ``scripts/build_g1_dex3_hands.py``). The body
keeps mjlab's model, actuators, collisions and keyframe; the joint order is
mjlab's depth-first one, the same as simple-rsi's ``g1_dex3`` embodiment:
legs, waist, left arm, left hand (thumb 0-2, middle 0-1, index 0-1), right arm,
right hand.

Finger drives follow simple-rsi (``rsi/real2sim/rl/embodiments/g1_dex3.py``),
which matches GR00T-WholeBodyControl's deployed Dex3 controller: kp 1.5, kd 0.1,
armature 0.01, joint damping 0.05, frictionloss 0.1, torque clip 0.7 N m
(2.45 for thumb_0).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
  FULL_COLLISION,
  G1_ARTICULATION,
  KNEES_BENT_KEYFRAME,
)
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec as get_g1_spec
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

DEX3_XML: Path = (
  Path(__file__).resolve().parents[1] / "assets" / "g1_dex3" / "dex3_hands.xml"
)

SIDES = ("left", "right")
DEX3_FINGERS = (
  "thumb_0",
  "thumb_1",
  "thumb_2",
  "middle_0",
  "middle_1",
  "index_0",
  "index_1",
)

# Wrist yaw link + palm, lumped as in SIMPLE's g1_29dof_with_hand.xml (mjlab's
# wrist inertial instead carries the rubber hand).
_WRIST_INERTIAL = {
  "left": dict(
    mass=0.457415,
    ipos=(0.0885506, 0.00212216, -0.000374562),
    iquat=(0.487149, 0.493844, 0.513241, 0.505358),
    inertia=(0.00105989, 0.000895419, 0.000323842),
  ),
  "right": dict(
    mass=0.457415,
    ipos=(0.0885506, -0.00212216, 0.000573742),
    iquat=(0.507224, 0.511377, 0.494292, 0.486717),
    inertia=(0.0010598, 0.000895373, 0.0003238),
  ),
}


def get_spec() -> mujoco.MjSpec:
  spec = get_g1_spec()
  hands = mujoco.MjSpec.from_file(str(DEX3_XML))
  for mesh in hands.meshes:  # absolute, so the G1 spec's meshdir does not apply
    mesh.file = str(DEX3_XML.parent / hands.meshdir / mesh.file)
  for side in SIDES:
    wrist = spec.body(f"{side}_wrist_yaw_link")
    for geom in list(wrist.geoms):
      if (
        geom.meshname == f"{side}_rubber_hand" or geom.name == f"{side}_hand_collision"
      ):
        spec.delete(geom)
    spec.delete(spec.site(f"{side}_palm"))  # re-added on the palm link, same world pose
    for key, value in _WRIST_INERTIAL[side].items():
      setattr(wrist, key, value)
    wrist.explicitinertial = True
    wrist.add_frame().attach_body(hands.body(f"{side}_hand_palm_link"), _PREFIX, "")
  # Attaching with an empty prefix warns that the model may not save; attach
  # under a prefix and strip it so names match SIMPLE / simple-rsi.
  for kind in (
    spec.bodies,
    spec.joints,
    spec.geoms,
    spec.sites,
    spec.meshes,
    spec.materials,
  ):
    for el in kind:
      el.name = el.name.removeprefix(_PREFIX)
  for geom in spec.geoms:
    geom.meshname = geom.meshname.removeprefix(_PREFIX)
    geom.material = geom.material.removeprefix(_PREFIX)
  # The palm box is the palm mesh's bounding box; the thumb folds across it.
  for side in SIDES:
    for link in ("thumb_1", "thumb_2"):
      spec.add_exclude(
        bodyname1=f"{side}_hand_palm_link", bodyname2=f"{side}_hand_{link}_link"
      )
  return spec


_PREFIX = "dex3/"


# Fingers: kp 1.5, kd 0.1, armature 0.01 (simple-rsi / gear_sonic_deploy dex3_hands.hpp).
DEX3_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=(r".*_hand_(thumb_[12]|middle_[01]|index_[01])_joint",),
  stiffness=1.5,
  damping=0.1,
  effort_limit=0.7,
  armature=0.01,
)
DEX3_ACTUATOR_THUMB_0 = BuiltinPositionActuatorCfg(
  target_names_expr=(r".*_hand_thumb_0_joint",),
  stiffness=1.5,
  damping=0.1,
  effort_limit=2.45,
  armature=0.01,
)

G1_DEX3_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(*G1_ARTICULATION.actuators, DEX3_ACTUATOR, DEX3_ACTUATOR_THUMB_0),
  soft_joint_pos_limit_factor=G1_ARTICULATION.soft_joint_pos_limit_factor,
)


def get_g1_dex3_robot_cfg() -> EntityCfg:
  """A fresh G1 + Dex3 entity config; fingers start at 0 (open)."""
  return EntityCfg(
    init_state=KNEES_BENT_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=G1_DEX3_ARTICULATION,
  )


# mjlab's rule: 0.25 * effort / stiffness per actuator group.
G1_DEX3_ACTION_SCALE: dict[str, float] = {}
for _a in G1_DEX3_ARTICULATION.actuators:
  assert isinstance(_a, BuiltinPositionActuatorCfg) and _a.effort_limit is not None
  for _expr in _a.target_names_expr:
    G1_DEX3_ACTION_SCALE[_expr] = 0.25 * _a.effort_limit / _a.stiffness
