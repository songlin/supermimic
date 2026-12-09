"""Table, basket and banana of SIMPLE's banana pick-and-place scene as mjlab
entities, at episode 14's recorded layout (``assets/loco_pnp_banana``, written by
``scripts/build_loco_pnp_banana_scene.py``)."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "loco_pnp_banana"
# The free objects.
OBJECT_NAMES = ("basket", "banana")


def _layout() -> dict[str, dict[str, list[float]]]:
  return json.loads((ASSET_DIR / "layout.json").read_text())


def _entity(name: str, collide: bool = True) -> EntityCfg:
  pose = _layout()[name]

  def spec_fn() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ASSET_DIR / f"{name}.xml"))
    if not collide:
      # Visual only: no geom collides with anything, and the free bodies are
      # fixed at their layout pose so they do not fall through the table.
      for geom in spec.geoms:
        geom.contype = 0
        geom.conaffinity = 0
      for joint in list(spec.body(name).joints):
        spec.delete(joint)
    # A free body's model pose (qpos0) is its body pose: without this the
    # objects start inside the robot at the origin until the first reset.
    body = spec.body(name)
    if body.joints:  # mjlab places fixed bodies from init_state itself
      body.pos, body.quat = pose["pos"], pose["quat"]
    return spec

  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=tuple(pose["pos"]), rot=tuple(pose["quat"])
    ),
    spec_fn=spec_fn,
  )


def scene_entities(collide: bool = True) -> dict[str, EntityCfg]:
  """Entity configs of the table (fixed) and the basket and banana (free).

  With ``collide=False`` all three are fixed, non-colliding display bodies: only
  the robot-ground contact remains.
  """
  return {name: _entity(name, collide) for name in ("table", *OBJECT_NAMES)}
