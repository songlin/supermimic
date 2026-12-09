"""Score a SuperMimic checkpoint's normalized return on motion clips.

Normalized return (paper §4): the undiscounted sum of the per-step reward over
the full episode, divided by the largest value this sum can take. Steps after an
early termination count as 0.

Two protocols:

- ``eval`` (Fig. 3(a), 4(a); App. F.1): each clip plays once from its first
  frame. Foot friction 1.0, no domain randomization, no observation noise, no
  reset-state randomization. Deterministic policy.
- ``train``: the training env's randomization (foot friction, base COM, encoder
  bias, reset pose/velocity/joint noise, observation corruption) on many envs,
  each from frame 0 and scored over the full clip. This is not the paper's
  training return (Fig. 4(b)), which averages training episodes whose starts
  follow return-based reset sampling; it is the same clip under training
  conditions.

  uv run src/supermimic/scripts/evaluate.py SuperMimic-GenCoord-G1 \
    --wandb-path ent/proj/run_id --motion-file clip.npz
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.representations import extract_actor_goal
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.env_file import load_env_file
from supermimic.utils.wandb_artifacts import download_model_dir


@dataclass
class EvalConfig:
  wandb_path: str
  motion_file: str
  protocol: Literal["eval", "train"] = "eval"
  num_envs: int = 1
  """Rollouts per clip. Only useful with ``protocol=train``."""
  model_version: str = "latest"
  device: str | None = None
  seed: int = 0


def _env_cfg(task_id: str, cfg: EvalConfig, files: list[str]):
  if cfg.protocol == "eval":
    env_cfg = load_env_cfg(task_id, play=True)
    env_cfg.observations["actor"].enable_corruption = False
    # No domain randomization; foot friction fixed at 1.0. The randomization
    # events stay with zero ranges: the world model's sim context is built from
    # them, so removing one changes its input size.
    env_cfg.events.pop("push_robot", None)
    ev = env_cfg.events
    if "foot_friction" in ev:
      ev["foot_friction"].params["ranges"] = (1.0, 1.0)
    if "base_com" in ev:
      ev["base_com"].params["ranges"] = {
        k: (0.0, 0.0) for k in ev["base_com"].params["ranges"]
      }
    if "encoder_bias" in ev:
      ev["encoder_bias"].params["bias_range"] = (0.0, 0.0)
  else:
    env_cfg = load_env_cfg(task_id, play=False)
    env_cfg.episode_length_s = int(1e9)  # score the whole clip
  motion_cmd = env_cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = files
  motion_cmd.sampling_mode = "start"
  if cfg.protocol == "eval":
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.joint_position_range = (0.0, 0.0)
  env_cfg.scene.num_envs = cfg.num_envs
  env_cfg.seed = cfg.seed
  if env_cfg.sim.nconmax is not None and cfg.num_envs < 64:
    env_cfg.sim.nconmax = max(env_cfg.sim.nconmax, 256)
  return env_cfg


def evaluate(task_id: str, cfg: EvalConfig) -> None:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  files = sorted(glob.glob(os.path.expanduser(cfg.motion_file)))
  if len(files) != 1:
    raise ValueError(f"Expected one motion file, matched {len(files)}")

  import wandb

  run = wandb.Api().run(cfg.wandb_path)
  runner_cfg = load_runner_cfg(run.config)
  check_representation_matches(task_id, runner_cfg.representation)

  env_cfg = _env_cfg(task_id, cfg, files)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  base = env.unwrapped

  wm = build_world_model(runner_cfg, env, device)
  model_dir = download_model_dir(run, cfg.model_version)
  wm.load_bundle(torch.load(model_dir / "world_model.pt", map_location=device))
  wm.dynamics.eval()
  actor = build_actor(runner_cfg, wm, device)
  actor.load_state_dict(torch.load(model_dir / "actor.pt", map_location=device))
  actor.eval()
  actor.set_slot_mix({"motion": 1.0})
  representation = wm.representation
  proprio = representation.actor_obs_mode == "proprio"

  max_step_reward = base.step_dt * sum(
    t.weight for t in env_cfg.rewards.values() if t.weight > 0.0
  )
  motion = base.command_manager.get_term("motion").motion
  clip_steps = int(motion.time_step_total) - 1  # frame 0 -> last frame

  n = cfg.num_envs
  ret = torch.zeros(n, device=device)
  terms = {k: torch.zeros(n, device=device) for k in base.reward_manager.active_terms}
  alive = torch.ones(n, dtype=torch.bool, device=device)
  failed = torch.zeros(n, dtype=torch.bool, device=device)
  steps_done = torch.zeros(n, dtype=torch.long, device=device)

  obs, _ = env.reset()
  sim_ctx = wm.sim_context.read(base)
  history = None
  with torch.inference_mode():
    for _ in range(clip_steps):
      rep_state = representation.represent(obs["full_state"])
      sensor = representation.compute_actor_sensor(
        rep_state, sim_ctx, sim_actor_obs=obs["actor"] if proprio else None
      )
      h = runner_cfg.history_length
      if history is None or h == 1:
        history = sensor.unsqueeze(1).repeat(1, h, 1)
      else:
        history = torch.cat([history[:, 1:], sensor.unsqueeze(1)], dim=1)
      actor_obs = build_actor_obs_td({"motion": extract_actor_goal(obs["goal"])}, history)
      actions = actor(actor_obs)
      obs, rewards, dones, _ = env.step(actions)

      ret += rewards * alive
      rm = base.reward_manager
      for i, k in enumerate(rm.active_terms):
        terms[k] += rm.term_rewards[:, i] * alive
      steps_done += alive
      terminated = base.termination_manager.terminated.bool()
      failed |= alive & terminated
      alive &= ~dones.bool()
      if not alive.any():
        break

  denom = max_step_reward * clip_steps
  norm = ret / denom
  name = Path(files[0]).stem
  print("\n" + "=" * 72)
  print(f"Run {cfg.wandb_path} ({cfg.model_version}), task {task_id}")
  print(f"Clip {name}: {clip_steps} control steps, protocol={cfg.protocol}, envs={n}")
  print(f"Per-step ceiling {max_step_reward:.4f}; max return {denom:.3f}")
  print(f"Return            mean {ret.mean():.3f}  (min {ret.min():.3f}, max {ret.max():.3f})")
  print(f"Normalized return mean {norm.mean():.4f}  (min {norm.min():.4f}, max {norm.max():.4f})")
  print(f"Failed            {int(failed.sum())}/{n}; mean steps survived {steps_done.float().mean():.1f}")
  print("Per-term share of max return (weighted, dt-scaled):")
  for k, v in terms.items():
    print(f"  {k:<26} {float(v.mean()) / denom:+.4f}")
  print("=" * 72)
  env.close()


def main() -> None:
  load_env_file()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(list_tasks()),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  evaluate(chosen_task, tyro.cli(EvalConfig, args=remaining_args, config=mjlab.TYRO_FLAGS))


if __name__ == "__main__":
  main()
