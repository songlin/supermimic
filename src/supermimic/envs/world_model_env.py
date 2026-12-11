"""Differentiable world model environment for motion tracking.

Replaces the physics simulator with a learned ``Dynamics`` + ``StateRepresentation``
while a reference motion clip supplies per-frame goals. The env holds state only
after ``reset()``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from supermimic.scene_object import object_pos_reward
from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

  from supermimic.models import Dynamics
  from supermimic.replay_buffer import ReplayBuffer
  from supermimic.representations import StateRepresentation


class WorldModelEnv:
  """Differentiable world model env for motion tracking.

  Observations hold the sensor ``history`` (B, history_length, sensor_dim), the
  privileged ``critic`` input and one ``goal_<name>`` per task. ``task_specs[0]``
  is the motion task, whose goal is the actor half of the motion target.
  """

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    env: RslRlVecEnvWrapper,
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
  ) -> None:
    assert task_specs[0].name == "motion", "task_specs[0] must be the motion task"
    self.dynamics = dynamics
    self.representation = representation
    self.task_specs = task_specs
    self.history_length = history_length

    # Analytic per-step reward ceiling: positive tracking-reward weights, dt-scaled.
    self.max_step_reward = env.unwrapped.step_dt * sum(
      term.weight for term in env.cfg.rewards.values() if term.weight > 0.0
    )

    # Reference-motion buffers.
    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    self.motion = motion_cmd.motion
    self._anchor_index = motion_cmd.motion_anchor_body_index

    # The hand-object contact term (supermimic.contacts), when the task has it
    # with a non-zero weight; the finger-command term likewise.
    self._contact = self._finger = None
    contact_cfg = env.cfg.rewards.get("motion_contact")
    finger_cfg = env.cfg.rewards.get("motion_finger_command")
    if any(c is not None and c.weight != 0.0 for c in (contact_cfg, finger_cfg)):
      from supermimic.contacts import contact_reference

      ref = contact_reference(env.unwrapped)
      if contact_cfg is not None and contact_cfg.weight != 0.0:
        self._contact = ref
        self._contact_scale = env.unwrapped.step_dt * contact_cfg.weight
        self._contact_std = contact_cfg.params["std"]
      if finger_cfg is not None and finger_cfg.weight != 0.0:
        self._finger = ref
        self._finger_scale = env.unwrapped.step_dt * finger_cfg.weight
        self._finger_std = finger_cfg.params["std"]

    # A scene object's position term (supermimic.scene_object), on its
    # predicted position.
    self._object_ref = None
    object_cfg = env.cfg.rewards.get("motion_object_pos")
    if object_cfg is not None and object_cfg.weight != 0.0:
      k = motion_cmd.object_index(object_cfg.params["object_name"])
      self._object_ref = motion_cmd.object_pos[:, k]
      self._object_aux = slice(7 + 7 * k, 10 + 7 * k)  # its aux position
      self._object_scale = env.unwrapped.step_dt * object_cfg.weight
      self._object_std = object_cfg.params["std"]

    if termination_softness <= 0.0:
      raise ValueError(
        f"termination_softness must be positive, got {termination_softness}"
      )
    terms = env.cfg.terminations
    self._termination_softness = termination_softness
    self._anchor_pos_threshold = terms["anchor_pos"].params["threshold"]
    self._anchor_ori_threshold = terms["anchor_ori"].params["threshold"]

  def reset(self, batch: TensorDict) -> TensorDict:
    """Reset state, goals and sensor history to ``batch``."""
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    # Raw policy outputs (pre-scale/offset). Dynamics handles the transform;
    # the reward path consumes these directly.
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx = batch["sim_ctx"]
    self.motion_times = batch["motion_time"]
    self._update_goal()
    if self.history_length > 1:
      self._past_sensors = self._warmstart_past_sensors(batch)
    self._latest_sensor = self._synth_sensor()
    return self.get_observations()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    """Advance one step. Termination and reward score the post-step state against
    the pre-step reference frame, as the simulator does before advancing the clip."""
    self.aux_state, self.rep_state = self.dynamics(
      self.rep_state, actions, self.aux_state, self.sim_ctx
    )
    self.joint_state = self.representation.joint_state(self.rep_state)
    term_prob = self._compute_term_prob(self.aux_state, *self._ref_body_state[:2])
    rewards = self.representation.compute_wm_reward_from_reference(
      self.rep_state,
      self.aux_state,
      self.joint_state,
      actions,
      self.last_actions,
      *self._ref_body_state,
    )
    if self._contact is not None:
      rewards = rewards + self._contact_scale * self._contact.wm_reward(
        self.aux_state,
        self.representation.robot_rep(self.rep_state),
        self.motion_times,
        self._contact_std,
      )
    if self._finger is not None:
      rewards = rewards + self._finger_scale * self._finger.finger_reward(
        self.dynamics.proc(actions), self.motion_times, self._finger_std
      )
    if self._object_ref is not None:
      rewards = rewards + self._object_scale * object_pos_reward(
        self.aux_state[..., self._object_aux],
        self._object_ref[self.motion_times],
        self._object_std,
      )
    self.last_actions = actions

    self._compute_commands()

    if self.history_length > 1:
      self._past_sensors = torch.cat(
        [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
      )
    self._latest_sensor = self._synth_sensor()

    return self.get_observations(), rewards, term_prob

  def _synth_sensor(self) -> torch.Tensor:
    """Synthesize the actor's sensor from the current WM state."""
    return self.representation.compute_actor_sensor(
      self.rep_state,
      self.sim_ctx,
      aux_state=self.aux_state,
      joint_state=self.joint_state,
      last_action=self.last_actions,
      noisy=True,
    )

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    critic = torch.cat([self.rep_state, self._wm_goal_obs, self.sim_ctx], dim=-1)
    return build_actor_obs_td(self._task_goal_obs, history, critic)

  def _compute_term_prob(
    self,
    aux_state: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
  ) -> torch.Tensor:
    """Soft termination from the real threshold rules."""
    anchor_pos_w = ref_body_pos_w[:, self._anchor_index]
    anchor_quat_w = ref_body_quat_w[:, self._anchor_index]
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    height_error = (anchor_pos_w[..., 2] - root_pos[..., 2]).abs()
    # Gravity's z in a body frame is 2(x^2 + y^2) - 1 for a unit quaternion.
    ref_gravity_z = 2 * (anchor_quat_w[..., 1:3] ** 2).sum(-1) - 1.0
    root_gravity_z = 2 * (root_quat[..., 1:3] ** 2).sum(-1) - 1.0
    tilt_error = (ref_gravity_z - root_gravity_z).abs()
    normalized_error = torch.maximum(
      height_error / self._anchor_pos_threshold,
      tilt_error / self._anchor_ori_threshold,
    )
    return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)

  def _compute_commands(self) -> None:
    """Advance the reference clip one frame (clamped at clip ends) and refresh."""
    next_motion_times = self.motion_times + 1
    # Membership in the sorted clip ends; torch.isin syncs the host on long lists.
    ends = self.motion.motion_ends
    pos = torch.searchsorted(ends, next_motion_times).clamp(max=ends.numel() - 1)
    at_end = ends[pos] == next_motion_times
    self.motion_times = torch.where(at_end, self.motion_times, next_motion_times)
    self._update_goal()

  def _update_goal(self) -> None:
    """Compute the reference body state at ``motion_times`` and rebuild goals."""
    self._ref_body_state = self.motion.body_state(self.motion_times)
    self._wm_goal_obs, actor_goal = self.representation.compute_wm_goal(
      self.motion, self.motion_times, self.aux_state
    )
    self._task_goal_obs = {"motion": actor_goal}
    for ts in self.task_specs[1:]:
      self._task_goal_obs[ts.name] = ts.extract_training_goal(
        self.motion, self.motion_times, self.aux_state
      )

  def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
    """Noise the sampled predecessor window; clamp-padded slots (before the
    episode start) share the oldest real frame's single noise realization, the
    way the real-sim ring's reset padding does."""
    noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
    pad = batch["pad_mask"][:, :-1]  # padding is a leading run (sample_causal)
    first_real = (~pad).int().argmax(dim=1)
    shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
    return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)


def sample_start(
  buffer: ReplayBuffer, history_length: int, batch_size: int
) -> TensorDict:
  """Start states for :meth:`WorldModelEnv.reset`. With history_length > 1 each carries
  ``sensor_window``, the H frames ending at it, and ``pad_mask``, their padded slots."""
  if history_length == 1:
    return buffer.sample(1, batch_size).squeeze(1)
  window, padded = buffer.sample_causal(history_length, batch_size)
  return window[:, -1].set("sensor_window", window["actor_obs"]).set("pad_mask", padded)
