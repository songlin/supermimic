"""Hand-object contact reward from the contacts recorded in a motion file.

``scripts/lerobot_to_motion.py --contacts`` stores, per frame, which robot bodies
touch the object in the demonstration and where: the point in the object's frame
(``contact_pos_o``) and in the body's frame (``contact_pos_b``). The reward pulls
each body's contact point, ``p_body + R_body contact_pos_b``, to where the
demonstration touched the object, ``p_obj + R_obj contact_pos_o`` with the
recorded object pose. Both points are in the world frame and are not re-anchored
to the robot's root, unlike the body-tracking terms: the object sits at its
recorded pose until it is grasped, so a hand that tracks its reference relative
to a drifted root still misses it.

At frame t, over the bodies in contact in the demonstration,

  r_t = mean_l exp(-|x_l - x*_l|^2 / std^2),

and ``r_t = 1`` at frames without contact, so the term only discriminates while
the demonstration touches the object and the normalized return keeps its maximum
of 1. The simulator term (``motion_contact_exp``) and the world-model reward
(``ContactReference.wm_reward``) compute the same value, from the simulated and
the predicted robot state.

The finger-command term rewards the grip itself. A finger's squeeze is its PD
gain times (commanded target - joint angle), and the commanded target is the
policy's action, which the world model knows exactly. While the demonstration
touches the object, the term scores the joint targets of the touching hands'
fingers against the reference joints, which ``lerobot_to_motion.py --hand-key
action`` makes the demonstration's commanded targets:

  r_t = exp(-mean_j (target_j - ref_j(t))^2 / std^2),  1 at frames without contact.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand, resolve_motion_file
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply

from supermimic.utils.gencoord_helpers import decompose_rep_state

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ATTR = "_supermimic_contact_reference"


class ContactReference:
  """The contact targets of every frame of the motion command's clips.

  Frames follow the motion loader's: clips concatenated in its file order. A clip
  without contact fields contributes frames without contact.
  """

  def __init__(self, env: ManagerBasedRlEnv, command_name: str = "motion") -> None:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    device = env.device
    clips = []
    for path in resolve_motion_file(command.cfg.motion_file):
      with np.load(path) as data:
        n = data["joint_pos"].shape[0]
        if "contact_mask" not in data.files:
          clips.append((n, [], None))
          continue
        obj = list(map(str, data["object_names"])).index(str(data["contact_object"]))
        clips.append(
          (
            n,
            list(map(str, data["contact_body_names"])),
            {
              "mask": data["contact_mask"],
              "pos_o": data["contact_pos_o"],
              "pos_b": data["contact_pos_b"],
              "obj_pos": data["object_pos_w"][:, obj],
              "obj_quat": data["object_quat_w"][:, obj],
            },
          )
        )
    self.body_names = sorted({b for _, bodies, _ in clips for b in bodies})
    if not self.body_names:
      raise ValueError(
        f"no contacts in {command.cfg.motion_file}: convert it with "
        "scripts/lerobot_to_motion.py --contacts"
      )
    num_frames, num_bodies = sum(n for n, _, _ in clips), len(self.body_names)
    if num_frames != command.motion.time_step_total:
      raise ValueError(
        f"contacts cover {num_frames} frames, the motion {command.motion.time_step_total}"
      )
    mask = np.zeros((num_frames, num_bodies), dtype=bool)
    pos_b = np.zeros((num_frames, num_bodies, 3), dtype=np.float32)
    target = np.zeros((num_frames, num_bodies, 3), dtype=np.float32)
    start = 0
    for n, bodies, fields in clips:
      if fields is not None:
        cols = [self.body_names.index(b) for b in bodies]
        mask[start : start + n, cols] = fields["mask"]
        pos_b[start : start + n, cols] = fields["pos_b"]
        q = torch.as_tensor(fields["obj_quat"])[:, None].expand(-1, len(cols), -1)
        world = torch.as_tensor(fields["obj_pos"])[:, None] + quat_apply(
          q.reshape(-1, 4), torch.as_tensor(fields["pos_o"]).reshape(-1, 3)
        ).reshape(n, len(cols), 3)
        target[start : start + n, cols] = world.numpy()
      start += n
    self.mask = torch.as_tensor(mask, dtype=torch.float32, device=device)
    self.any_contact = self.mask.any(-1)
    self.pos_b = torch.as_tensor(pos_b, device=device)
    self.target_w = torch.as_tensor(target, device=device)

    robot = env.scene[command.cfg.entity_name]
    self.robot_name = command.cfg.entity_name
    # The finger joints of the hands that touch the object ("right_hand_..." bodies).
    sides = sorted({b.split("_hand_")[0] for b in self.body_names if "_hand_" in b})
    self.finger_joint_ids = torch.tensor(
      [
        i
        for i, n in enumerate(robot.joint_names)
        if any(n.startswith(f"{s}_hand_") for s in sides)
      ],
      dtype=torch.long,
      device=device,
    )
    self.finger_ref = command.motion.joint_pos[:, self.finger_joint_ids]
    body_ids = robot.find_bodies(self.body_names, preserve_order=True)[0]
    self.sim_body_ids = torch.tensor(body_ids, dtype=torch.long, device=device)
    self.fk = ForwardKinematics(
      env.sim.mj_model,
      robot.indexing.body_ids,
      robot.indexing.joint_q_adr,
      self.sim_body_ids,
      device=device,
    )
    print(
      f"[INFO] Contact reward: {num_bodies} bodies {self.body_names}, "
      f"{int((mask.any(1)).sum())} of {num_frames} frames in contact"
    )

  def reward(
    self,
    body_pos_w: torch.Tensor,
    body_quat_w: torch.Tensor,
    frames: torch.Tensor,
    std: float,
  ) -> torch.Tensor:
    """``r_t`` (module doc) for the contact bodies' world poses ``(N, L, 3/4)``
    at reference frames ``frames (N,)``."""
    points = body_pos_w + quat_apply(body_quat_w, self.pos_b[frames])
    err = (points - self.target_w[frames]).square().sum(-1)
    mask = self.mask[frames]
    active = mask.sum(-1)
    score = (mask * torch.exp(-err / std**2)).sum(-1) / active.clamp(min=1.0)
    return torch.where(active > 0, score, torch.ones_like(score))

  def finger_reward(
    self, joint_targets: torch.Tensor, frames: torch.Tensor, std: float
  ) -> torch.Tensor:
    """Finger-command ``r_t`` (module doc) for joint targets ``(N, num_joints)``."""
    err = (joint_targets[:, self.finger_joint_ids] - self.finger_ref[frames]).square()
    score = torch.exp(-err.mean(-1) / std**2)
    return torch.where(self.any_contact[frames], score, torch.ones_like(score))

  def wm_reward(
    self,
    aux_state: torch.Tensor,
    rep_state: torch.Tensor,
    frames: torch.Tensor,
    std: float,
  ) -> torch.Tensor:
    """``r_t`` from a gencoord world-model state (env-origin-free, like the targets)."""
    _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    pos, quat, _, _ = self.fk(
      root_pos,
      root_quat,
      qj,
      quat_apply(root_quat, v_b),
      quat_apply(root_quat, w_b),
      vj,
    )
    return self.reward(pos, quat, frames, std)


def contact_reference(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> ContactReference:
  """The env's contact reference, built on first use."""
  ref = getattr(env, _ATTR, None)
  if ref is None:
    ref = ContactReference(env, command_name)
    setattr(env, _ATTR, ref)
  return ref


def motion_contact_exp(
  env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.05
) -> torch.Tensor:
  """Simulator reward term: ``r_t`` from the simulated robot (module doc)."""
  ref = contact_reference(env, command_name)
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  robot = env.scene[ref.robot_name]
  pos = robot.data.body_link_pos_w[:, ref.sim_body_ids] - env.scene.env_origins[:, None]
  quat = robot.data.body_link_quat_w[:, ref.sim_body_ids]
  return ref.reward(pos, quat, command.time_steps, std)


def motion_finger_command_exp(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  action_name: str = "joint_pos",
  std: float = 0.2,
) -> torch.Tensor:
  """Simulator reward term: finger-command ``r_t`` from the applied joint targets."""
  ref = contact_reference(env, command_name)
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  term = env.action_manager.get_term(action_name)
  targets = term.raw_action * term.scale + term.offset
  return ref.finger_reward(targets, command.time_steps, std)
