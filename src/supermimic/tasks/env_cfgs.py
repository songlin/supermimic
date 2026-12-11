"""Environment configurations for SuperMimic representations."""

from __future__ import annotations

import dataclasses
from typing import cast

import mjlab.envs.mdp as mdp
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
  EventTermCfg,
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from supermimic import scene_object
from supermimic.contacts import motion_contact_exp, motion_finger_command_exp
from supermimic.representations import (
  PROPRIO_NOISE_HALF_WIDTHS,
  assemble_anchor_window,
  motion_anchor_window,
  motion_goal_window,
)
from supermimic.robots.g1_dex3 import (
  G1_DEX3_ACTION_SCALE,
  SIDES,
  get_g1_dex3_robot_cfg,
)
from supermimic.scenes.loco_pnp_banana import OBJECT_NAMES, scene_entities

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _make_asset_obs_fn(attr_name: str, *, subtract_origins: bool = False):
  """Factory for observation terms that read a single asset data attribute."""

  def fn(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
  ) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    val = getattr(asset.data, attr_name)
    return val - env.scene.env_origins if subtract_origins else val

  return fn


root_pos = _make_asset_obs_fn("root_link_pos_w", subtract_origins=True)
root_ori = _make_asset_obs_fn("root_link_quat_w")
root_lin_vel = _make_asset_obs_fn("root_link_lin_vel_w")
root_ang_vel = _make_asset_obs_fn("root_link_ang_vel_w")
joint_pos = _make_asset_obs_fn("joint_pos")
joint_vel = _make_asset_obs_fn("joint_vel")


# ---------------------------------------------------------------------------
# Maximal coordinate observation terms
# ---------------------------------------------------------------------------


def _make_body_obs_fn(attr_name: str, *, subtract_origins: bool = False):
  """Factory for observation terms that read a MotionCommand body attribute."""

  def fn(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    val = getattr(command, attr_name)
    if subtract_origins:
      val = val - env.scene.env_origins.unsqueeze(1)
    return val.reshape(env.num_envs, -1)

  return fn


body_pos_w = _make_body_obs_fn("robot_body_pos_w", subtract_origins=True)
body_quat_w = _make_body_obs_fn("robot_body_quat_w")
body_lin_vel_w = _make_body_obs_fn("robot_body_lin_vel_w")
body_ang_vel_w = _make_body_obs_fn("robot_body_ang_vel_w")


def motion_command_window(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  """Goal command: joint targets over a future window of reference frames."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  return motion_goal_window(command.motion, command.time_steps)


def _motion_anchor_rel(
  env: ManagerBasedRlEnv, command_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
  """Windowed motion anchor as ``(rel_pos, rel_ori)`` in the robot root frame.

  ``env_origins`` is added so the motion anchor shares ``robot_anchor_pos_w``'s
  world frame before the relative transform.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  target_pos, target_quat = motion_anchor_window(command.motion, command.time_steps)
  target_pos = target_pos + env.scene.env_origins[:, None, :]
  return assemble_anchor_window(
    command.robot_anchor_pos_w, command.robot_anchor_quat_w, target_pos, target_quat
  )


def motion_anchor_pos_b(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  """Windowed anchor translation relative to the robot root (world-model only)."""
  return _motion_anchor_rel(env, command_name)[0]


def motion_anchor_ori_b(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  """Windowed anchor orientation (rot6d) relative to the robot root."""
  return _motion_anchor_rel(env, command_name)[1]


# ---------------------------------------------------------------------------
# Configuration factories
# ---------------------------------------------------------------------------


def _add_term(terms: dict[str, ObservationTermCfg], name: str, func, **params) -> None:
  """Insert a proprio term keyed by ``name``; noise pulled from the shared spec."""
  half = PROPRIO_NOISE_HALF_WIDTHS[name]
  kwargs: dict = {"func": func}
  if params:
    kwargs["params"] = params
  if half > 0:
    kwargs["noise"] = Unoise(n_min=-half, n_max=half)
  terms[name] = ObservationTermCfg(**kwargs)


def _sensor_actor_group() -> ObservationGroupCfg:
  """Sensor-only proprio for the actor — what the deployed robot reads.

  Layout: ``[projected_gravity(3), base_ang_vel(3), joint_pos_rel(N),
  joint_vel(N), actions(A)]``. Motion targets live in the ``goal`` group.
  ``enable_corruption=False``: noise is owned by
  ``representations.proprio_noise_bounds`` so train and BPTT rollout
  share one noise spec.
  """
  terms: dict[str, ObservationTermCfg] = {}
  _add_term(terms, "projected_gravity", mdp.projected_gravity)
  _add_term(terms, "base_ang_vel", mdp.builtin_sensor, sensor_name="robot/imu_ang_vel")
  _add_term(terms, "joint_pos", mdp.joint_pos_rel, biased=True)
  _add_term(terms, "joint_vel", mdp.joint_vel_rel)
  _add_term(terms, "actions", mdp.last_action)
  return ObservationGroupCfg(
    terms=terms, concatenate_terms=True, enable_corruption=False
  )


def _goal_obs_group() -> ObservationGroupCfg:
  """Goal group, layout ``[command, rel_pos, rel_ori]`` matching wm_goal.

  ``motion_anchor_pos_b`` (rel_pos) is world-model only; the deployed actor drops
  it by name (see the exporter), so pos and ori stay separate terms.
  """
  return ObservationGroupCfg(
    terms={
      "command": ObservationTermCfg(func=motion_command_window),
      "motion_anchor_pos_b": ObservationTermCfg(func=motion_anchor_pos_b),
      "motion_anchor_ori_b": ObservationTermCfg(func=motion_anchor_ori_b),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create generalized-coordinate world model environment configuration based on G1 tracking."""
  cfg = unitree_g1_flat_tracking_env_cfg(play=play)

  cfg.commands["motion"].anchor_body_name = "pelvis"

  cfg.observations["actor"] = _sensor_actor_group()

  # Add full state observation group
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=root_pos),
      "root_ori": ObservationTermCfg(func=root_ori),
      "joint_pos": ObservationTermCfg(func=joint_pos),
      "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
      "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
      "joint_vel": ObservationTermCfg(func=joint_vel),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  # Add goal observation group
  cfg.observations["goal"] = _goal_obs_group()

  cfg.events = {
    name: term
    for name, term in cfg.events.items()
    if name in {"foot_friction", "base_com", "encoder_bias"}
  }

  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0
  # cfg.rewards.pop("motion_global_root_pos", None)
  # cfg.rewards.pop("motion_global_root_ori", None)

  cfg.terminations.pop("ee_body_pos", None)

  # mjlab's tracking caps (iterations=10, ls_iterations=20) leave the solver
  # unconverged in some worlds every step. 20/50 converges everywhere with the
  # trained policy at no measured throughput cost (4096 envs: 79k vs 73k
  # env steps/s).
  cfg.sim.mujoco.iterations = 20
  cfg.sim.mujoco.ls_iterations = 50

  return cfg


# Distal links of each Dex3 finger. The tracking reward scores bodies only, so
# these carry the finger joints into it.
DEX3_TRACKED_BODIES = tuple(
  f"{side}_hand_{link}_link"
  for side in SIDES
  for link in ("thumb_2", "middle_1", "index_1")
)


def gencoord_dex3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """``gencoord_env_cfg`` on the G1 with Dex3 hands (43 joints, 43 actions).

  Motions must hold the 43 joints in the robot's order
  (``scripts/lerobot_to_motion.py --hands``).
  """
  cfg = gencoord_env_cfg(play=play)
  cfg.scene.entities = {"robot": get_g1_dex3_robot_cfg()}
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = G1_DEX3_ACTION_SCALE
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.body_names = (*motion_cmd.body_names, *DEX3_TRACKED_BODIES)
  return cfg


def gencoord_dex3_banana_visual_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """``gencoord_dex3_banana_env_cfg`` with the scene objects as display only.

  Table, basket and banana are fixed and collide with nothing: the only contact
  is robot-ground, as in ``gencoord_dex3_env_cfg``.
  """
  cfg = gencoord_dex3_env_cfg(play=play)
  cfg.scene.entities.update(scene_entities(collide=False))
  cfg.scene.env_spacing = 0.0
  return cfg


def gencoord_dex3_banana_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """``gencoord_dex3_env_cfg`` in SIMPLE's banana pick-and-place scene.

  Adds the table (fixed) and the basket and banana (free) at episode 14's layout.
  The objects are scene only: they are not in the world-model state, goal or
  reward. See readme.scene.md.
  """
  cfg = gencoord_dex3_env_cfg(play=play)
  cfg.scene.entities.update(scene_entities())
  # The layout is in world coordinates: every env shares the world frame. Worlds
  # are separate simulations, so envs cannot touch each other.
  cfg.scene.env_spacing = 0.0

  # The tracking task has no scene reset: put the free objects back on their
  # layout pose, at rest, at every reset.
  for name in OBJECT_NAMES:
    cfg.events[f"reset_{name}"] = EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={"pose_range": {}, "asset_cfg": SceneEntityCfg(name)},
    )

  # Basket boxes and banana spheres on the table add many contacts per world.
  cfg.sim.nconmax = 160
  cfg.sim.njmax = 800

  # Pull the hand bodies' contact points to where the demonstration touched the
  # banana (supermimic.contacts). Needs a motion file with contacts
  # (scripts/lerobot_to_motion.py --contacts).
  cfg.rewards["motion_contact"] = RewardTermCfg(
    func=motion_contact_exp, weight=1.0, params={"command_name": "motion", "std": 0.05}
  )
  # Score the touching hand's finger targets against the reference while the
  # demonstration grasps: the squeeze (supermimic.contacts). Off by default: it
  # needs a reference with commanded finger targets (lerobot_to_motion.py
  # --hand-key action). Enable with --env.rewards.motion-finger-command.weight 1.
  cfg.rewards["motion_finger_command"] = RewardTermCfg(
    func=motion_finger_command_exp,
    weight=0.0,
    params={"command_name": "motion", "action_name": "joint_pos", "std": 0.2},
  )
  return cfg


def _objects_in_world_model(
  cfg: ManagerBasedRlEnvCfg, objects: dict[str, str]
) -> ManagerBasedRlEnvCfg:
  """Put scene objects ``{entity: recorded name}`` in the world model.

  Their states follow the robot's in ``full_state``, they reset to their
  recorded poses (moved with the robot when held), and a reward tracks the
  banana's recorded position (``supermimic.scene_object``). The contact and
  finger-command terms are off. Needs a motion file with object poses
  (``lerobot_to_motion.py --contacts``).
  """
  motion = cfg.commands["motion"]
  cfg.commands["motion"] = scene_object.ObjectMotionCommandCfg(
    **{f.name: getattr(motion, f.name) for f in dataclasses.fields(motion)},
    object_names=tuple(objects),
    recorded_objects=tuple(objects.values()),
  )
  terms = cfg.observations["full_state"].terms
  for name in objects:
    del cfg.events[f"reset_{name}"]  # the command places it
    terms[f"{scene_object.TERM_PREFIX}{name}"] = ObservationTermCfg(
      func=scene_object.object_state, params={"asset_cfg": SceneEntityCfg(name)}
    )
  cfg.rewards["motion_contact"].weight = 0.0
  cfg.rewards["motion_object_pos"] = RewardTermCfg(
    func=scene_object.motion_object_pos_exp,
    weight=1.0,
    params={"command_name": "motion", "object_name": "banana", "std": 0.1},
  )
  return cfg


def gencoord_dex3_banana_object_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """``gencoord_dex3_banana_env_cfg`` with the banana in the world model."""
  return _objects_in_world_model(
    gencoord_dex3_banana_env_cfg(play=play), {"banana": "banana_01"}
  )


def gencoord_dex3_banana_objects_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """``gencoord_dex3_banana_env_cfg`` with the basket and banana in the world model."""
  return _objects_in_world_model(
    gencoord_dex3_banana_env_cfg(play=play),
    {"basket": "basket_01", "banana": "banana_01"},
  )


def maxcoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create maximal-coordinate world model environment configuration.

  Extends the base gencoord_env_cfg by replacing the full_state and goal
  observation groups with per-body maximal coordinate versions.
  """
  cfg = gencoord_env_cfg(play=play)

  # Override full state: per-body maximal coordinates
  # Layout: [body_pos(B*3), body_quat(B*4), body_lin_vel(B*3), body_ang_vel(B*3)]
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "body_pos_w": ObservationTermCfg(
        func=body_pos_w,
        params={"command_name": "motion"},
      ),
      "body_quat_w": ObservationTermCfg(
        func=body_quat_w,
        params={"command_name": "motion"},
      ),
      "body_lin_vel_w": ObservationTermCfg(
        func=body_lin_vel_w,
        params={"command_name": "motion"},
      ),
      "body_ang_vel_w": ObservationTermCfg(
        func=body_ang_vel_w,
        params={"command_name": "motion"},
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  cfg.observations["goal"] = _goal_obs_group()

  return cfg
