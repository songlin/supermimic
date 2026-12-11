"""Free scene objects (the basket and the banana) in the world model.

Each object's world pose and twist follow the robot's in ``full_state``, one
``object_<entity>`` term per object (``object_state``); the gencoord
representation carries them relative to the robot root and the world model
predicts them (``GenCoordRepresentation(num_objects=K)``). A reward tracks an
object's recorded position, frame by frame, so in imagination a loosening grip
loses reward when the predicted object falls.

The recorded poses come from the motion file's object fields
(``scripts/lerobot_to_motion.py --contacts``). ``ObjectMotionCommand`` puts the
objects on their recorded poses at every reset; at a start frame where the
demonstration touches an object, it moves with the robot root's reset offset so
the hand still holds it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
import torch.nn as nn
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand, resolve_motion_file
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
)

from supermimic.utils.gencoord_helpers import decompose_rep_state
from supermimic.utils.helpers import quat_integrate, quat_to_rot6d

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

  from supermimic.scene_features import BoxObstacleFeatures

# Per-object widths. full: world pos 3, quat 4, lin vel 3, ang vel 3. aux: world
# pos 3, quat 4. rep (root frame): pos 3, rot6d 6, lin vel 3, ang vel 3.
# prediction: Δ lin vel 3, Δ ang vel 3 in the current root frame.
FULL_DIM, AUX_DIM, REP_DIM, PRED_DIM = 13, 7, 15, 6
# full_state term name prefix: one ``object_<entity>`` term per object.
TERM_PREFIX = "object_"


def object_names_in(full_state_terms) -> list[str]:
  """Entity names of the object terms of a ``full_state`` group, in order."""
  return [n[len(TERM_PREFIX) :] for n in full_state_terms if n.startswith(TERM_PREFIX)]


def object_state(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """``full_state`` term: world pos (env-origin relative), quat, lin vel, ang vel."""
  data = env.scene[asset_cfg.name].data
  return torch.cat(
    [
      data.root_link_pos_w - env.scene.env_origins,
      data.root_link_quat_w,
      data.root_link_lin_vel_w,
      data.root_link_ang_vel_w,
    ],
    dim=-1,
  )


def object_rep(
  pos: torch.Tensor,
  quat: torch.Tensor,
  lin_vel_w: torch.Tensor,
  ang_vel_w: torch.Tensor,
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
) -> torch.Tensor:
  """Object rep blocks ``(..., K, 15)``: pose and twist in the robot root frame.

  Object inputs are ``(..., K, d)``, root inputs ``(..., d)``.
  """
  root_pos, root_quat = root_pos.unsqueeze(-2), _per_object(root_quat, pos)
  return torch.cat(
    [
      quat_apply_inverse(root_quat, pos - root_pos),
      quat_to_rot6d(quat_mul(quat_inv(root_quat), quat)),
      quat_apply_inverse(root_quat, lin_vel_w),
      quat_apply_inverse(root_quat, ang_vel_w),
    ],
    dim=-1,
  )


def _per_object(quat: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
  """A root quaternion ``(..., 4)`` repeated for each object of ``like``."""
  return quat.unsqueeze(-2).expand(*like.shape[:-1], 4).contiguous()


def integrate_object(
  obj_aux: torch.Tensor,
  obj_rep: torch.Tensor,
  obj_pred: torch.Tensor,
  root_quat: torch.Tensor,
  next_root_pos: torch.Tensor,
  next_root_quat: torch.Tensor,
  c: float,
  dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Next object aux ``(..., K, 7)`` and rep ``(..., K, 15)`` blocks, integrated
  like the root: the predicted twist deltas are in the current root frame."""
  root_quat = _per_object(root_quat, obj_aux)
  v_r, w_r = obj_rep[..., 9:12], obj_rep[..., 12:15]
  dv, dw = obj_pred[..., 0:3], obj_pred[..., 3:6]
  next_v = quat_apply(root_quat, v_r + dv)
  next_w = quat_apply(root_quat, w_r + dw)
  next_pos = obj_aux[..., 0:3] + quat_apply(root_quat, v_r + c * dv) * dt
  next_quat = quat_integrate(obj_aux[..., 3:7], quat_apply(root_quat, w_r + c * dw), dt)
  next_rep = object_rep(
    next_pos, next_quat, next_v, next_w, next_root_pos, next_root_quat
  )
  return torch.cat([next_pos, next_quat], dim=-1), next_rep


def object_pos_reward(
  pos: torch.Tensor, ref_pos: torch.Tensor, std: float
) -> torch.Tensor:
  """``exp(-|p - p_ref|^2 / std^2)``."""
  return torch.exp(-(pos - ref_pos).square().sum(-1) / std**2)


class ObjectMotionCommand(MotionCommand):
  """``MotionCommand`` that also resets the objects to their recorded poses.

  ``object_pos (T, K, 3)``, ``object_quat (T, K, 4)`` and ``object_held (T, K)``
  follow ``cfg.object_names``.
  """

  cfg: ObjectMotionCommandCfg

  def __init__(self, cfg: ObjectMotionCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    pos, quat, held = [], [], []
    for path in resolve_motion_file(cfg.motion_file):
      with np.load(path) as data:
        if "object_pos_w" not in data.files:
          raise ValueError(
            f"{path} has no object poses: convert it with "
            "scripts/lerobot_to_motion.py --contacts"
          )
        names = list(map(str, data["object_names"]))
        cols = [names.index(r) for r in cfg.recorded_objects]
        pos.append(data["object_pos_w"][:, cols])
        quat.append(data["object_quat_w"][:, cols])
        n = data["joint_pos"].shape[0]
        touched = data["contact_mask"].any(-1) if "contact_mask" in data.files else None
        held.append(
          np.stack(
            [
              touched
              if touched is not None and str(data["contact_object"]) == r
              else np.zeros(n, bool)
              for r in cfg.recorded_objects
            ],
            axis=-1,
          )
        )

    def tensor(parts):
      return torch.as_tensor(np.concatenate(parts), device=self.device)

    self.object_pos = tensor(pos).float()
    self.object_quat = tensor(quat).float()
    self.object_held = tensor(held)
    if len(self.object_pos) != self.motion.time_step_total:
      raise ValueError("the object poses and the motion cover different frames")

  def object_index(self, name: str) -> int:
    return list(self.cfg.object_names).index(name)

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    """The reference ghost: the robot and the objects at their recorded poses."""
    if self.cfg.viz.mode != "ghost":
      return super()._debug_vis_impl(visualizer)
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return
    scene = self._env.scene
    robot = scene[self.cfg.entity_name]
    if self._ghost_model is None:
      # Visual geoms only (contype = conaffinity = 0), of the robot and the
      # objects; everything else (collision geoms, table, floor) gets alpha 0.
      # The robot is tinted; the objects keep their colour at the ghost alpha.
      model = self._ghost_model = copy.deepcopy(self._env.sim.mj_model)
      robot_geoms = set(robot.indexing.geom_ids.tolist())
      object_geoms = {
        g
        for name in self.cfg.object_names
        for g in scene[name].indexing.geom_ids.tolist()
      }
      for gi in range(model.ngeom):
        visual = model.geom_contype[gi] == 0 and model.geom_conaffinity[gi] == 0
        if visual and gi in robot_geoms:
          model.geom_rgba[gi] = self._ghost_color
        elif visual and gi in object_geoms:
          model.geom_rgba[gi, 3] = self._ghost_color[3]
        else:
          model.geom_rgba[gi, 3] = 0

    free_q = robot.indexing.free_joint_q_adr.cpu().numpy()
    joint_q = robot.indexing.joint_q_adr.cpu().numpy()
    object_q = [
      scene[n].indexing.free_joint_q_adr.cpu().numpy() for n in self.cfg.object_names
    ]
    frames = self.time_steps.cpu().numpy()
    origins = scene.env_origins.cpu().numpy()
    object_pos = self.object_pos.cpu().numpy()
    object_quat = self.object_quat.cpu().numpy()
    for batch in env_indices:
      qpos = np.zeros(self._env.sim.mj_model.nq)
      qpos[free_q[0:3]] = self.body_pos_w[batch, 0].cpu().numpy()
      qpos[free_q[3:7]] = self.body_quat_w[batch, 0].cpu().numpy()
      qpos[joint_q] = self.joint_pos[batch].cpu().numpy()
      # The recorded object poses at this frame, like the reference robot's
      # (no reset offset: the ghost robot is the unshifted reference too).
      t = frames[batch]
      for k, adr in enumerate(object_q):
        qpos[adr[0:3]] = object_pos[t, k] + origins[batch]
        qpos[adr[3:7]] = object_quat[t, k]
      visualizer.add_ghost_entity(qpos, model=self._ghost_model, label=f"ghost_{batch}")

  def _write_reference_state_to_sim(
    self,
    env_ids: torch.Tensor,
    root_pos: torch.Tensor,
    root_ori: torch.Tensor,
    *args: torch.Tensor,
  ) -> None:
    super()._write_reference_state_to_sim(env_ids, root_pos, root_ori, *args)
    frames = self.time_steps[env_ids]
    origins = self._env.scene.env_origins[env_ids]
    # Held at the start frame: apply the root's reset offset from the reference.
    ref_pos, ref_quat = self.body_pos_w[env_ids, 0], self.body_quat_w[env_ids, 0]
    dq = quat_mul(root_ori, quat_inv(ref_quat))
    for k, name in enumerate(self.cfg.object_names):
      pos = self.object_pos[frames, k] + origins
      quat = self.object_quat[frames, k]
      held = self.object_held[frames, k, None]
      pos = torch.where(held, root_pos + quat_apply(dq, pos - ref_pos), pos)
      quat = torch.where(held, quat_mul(dq, quat), quat)
      zero = torch.zeros_like(pos)
      state = torch.cat([pos, quat, zero, zero], -1)
      self._env.scene[name].write_root_state_to_sim(state, env_ids)


@dataclass(kw_only=True)
class ObjectMotionCommandCfg(MotionCommandCfg):
  object_names: tuple[str, ...] = ("banana",)
  """The objects' scene entities, in ``full_state`` order."""
  recorded_objects: tuple[str, ...] = ("banana_01",)
  """Their names in the motion file's ``object_names``."""

  def build(self, env: ManagerBasedRlEnv) -> ObjectMotionCommand:
    return ObjectMotionCommand(self, env)


def motion_object_pos_exp(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  object_name: str = "banana",
  std: float = 0.1,
) -> torch.Tensor:
  """Simulator reward term: an object's position against its recorded one."""
  command = cast(ObjectMotionCommand, env.command_manager.get_term(command_name))
  pos = env.scene[object_name].data.root_link_pos_w - env.scene.env_origins
  ref = command.object_pos[command.time_steps, command.object_index(object_name)]
  return object_pos_reward(pos, ref, std)


HAND_BODIES = tuple(
  f"{side}_hand_{link}_link"
  for side in ("left", "right")
  for link in ("palm", "thumb_2", "index_1", "middle_1")
)
"""The hand bodies whose positions ``ObjectFeatures`` gives in each object's frame."""


class ObjectFeatures(nn.Module):
  """Geometry the world model needs to predict the objects' contacts.

  The object rep block holds each object's pose relative to the root only, so
  the dynamics would have to learn the hand's forward kinematics, and the table
  and the other objects, to tell whether an object is touched or resting. These
  inputs give it directly, per object ``k``:

  - the hand bodies (``HAND_BODIES``) in object ``k``'s frame, by forward
    kinematics of the predicted joints, ``/ 0.2`` m;
  - object ``k``'s pose in the table's frame: position ``/ 0.5`` m, rot6d;
  - every other object's position in object ``k``'s frame, ``/ 0.5`` m.

  Output ``(..., K * (3 * len(HAND_BODIES) + 9) + 3 * K * (K - 1))``.
  """

  def __init__(
    self,
    fk: ForwardKinematics,
    table_center: torch.Tensor,
    table_rot: torch.Tensor,
    num_objects: int,
    robot_rep_dim: int,
  ) -> None:
    super().__init__()
    self.fk = fk
    self.register_buffer("center", table_center.float().clone())
    self.register_buffer("rot", table_rot.float().clone())  # columns: table axes
    self.num_objects = num_objects
    self.robot_rep_dim = robot_rep_dim
    k, b = num_objects, len(HAND_BODIES)
    self.output_dim = k * (3 * b + 9) + 3 * k * (k - 1)
    # The ordered object pairs (k, j != k), row-major.
    i, j = (~torch.eye(k, dtype=torch.bool)).nonzero(as_tuple=True)
    self.register_buffer("pair_i", i.to(table_center.device), persistent=False)
    self.register_buffer("pair_j", j.to(table_center.device), persistent=False)

  @classmethod
  def from_env(
    cls,
    env: ManagerBasedRlEnv,
    table: BoxObstacleFeatures,
    num_objects: int,
    robot_rep_dim: int,
  ) -> ObjectFeatures:
    robot = env.scene["robot"]
    body_ids = robot.find_bodies(list(HAND_BODIES), preserve_order=True)[0]
    fk = ForwardKinematics(
      env.sim.mj_model,
      robot.indexing.body_ids,
      robot.indexing.joint_q_adr,
      torch.tensor(body_ids, dtype=torch.long, device=env.device),
      device=env.device,
    )
    return cls(fk, table.center, table.rot, num_objects, robot_rep_dim)

  def forward(self, aux_state: torch.Tensor, rep_state: torch.Tensor) -> torch.Tensor:
    _, _, _, _, qj, _ = decompose_rep_state(rep_state[..., : self.robot_rep_dim])
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    zero = torch.zeros_like(root_pos)
    hands, _, _, _ = self.fk(root_pos, root_quat, qj, zero, zero, torch.zeros_like(qj))
    obj = aux_state[..., 7:].unflatten(-1, (self.num_objects, AUX_DIM))
    pos, quat = obj[..., 0:3], obj[..., 3:7]
    # Hand bodies in each object's frame: (..., K, B, 3).
    rel = hands.unsqueeze(-3) - pos.unsqueeze(-2)
    q = quat.unsqueeze(-2).expand(*rel.shape[:-1], 4).contiguous()
    hand_local = quat_apply_inverse(q, rel) / 0.2
    # Object pose in the table frame.
    table_pos = (pos - self.center) @ self.rot / 0.5
    table_rot = (self.rot.T @ matrix_from_quat(quat))[..., :2].flatten(-2)
    parts = [hand_local.flatten(-2), table_pos, table_rot]
    # Every other object in object k's frame.
    k = self.num_objects
    if k > 1:
      others = pos.unsqueeze(-3) - pos.unsqueeze(-2)  # [..., k, j] = p_j - p_k
      qk = quat.unsqueeze(-2).expand(*others.shape[:-1], 4).contiguous()
      local = quat_apply_inverse(qk, others) / 0.5
      pairs = local[..., self.pair_i, self.pair_j, :]
      parts.append(pairs.unflatten(-2, (k, k - 1)).flatten(-2))
    return torch.cat(parts, dim=-1).flatten(-2)
