"""Register SuperMimic tasks."""

from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from .env_cfgs import (
  gencoord_dex3_banana_env_cfg,
  gencoord_dex3_banana_object_env_cfg,
  gencoord_dex3_banana_objects_env_cfg,
  gencoord_dex3_banana_visual_env_cfg,
  gencoord_dex3_env_cfg,
  gencoord_env_cfg,
  maxcoord_env_cfg,
)

# We reuse the RL config from the base tracking task
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1",
    env_cfg=gencoord_env_cfg(),
    play_env_cfg=gencoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-MaxCoord-G1",
    env_cfg=maxcoord_env_cfg(),
    play_env_cfg=maxcoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1-Dex3",
    env_cfg=gencoord_dex3_env_cfg(),
    play_env_cfg=gencoord_dex3_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1-Dex3-Banana",
    env_cfg=gencoord_dex3_banana_env_cfg(),
    play_env_cfg=gencoord_dex3_banana_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1-Dex3-Banana-Object",
    env_cfg=gencoord_dex3_banana_object_env_cfg(),
    play_env_cfg=gencoord_dex3_banana_object_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1-Dex3-Banana-Objects",
    env_cfg=gencoord_dex3_banana_objects_env_cfg(),
    play_env_cfg=gencoord_dex3_banana_objects_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1-Dex3-Banana-Visual",
    env_cfg=gencoord_dex3_banana_visual_env_cfg(),
    play_env_cfg=gencoord_dex3_banana_visual_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass
