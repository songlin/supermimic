"""Scene-geometry inputs for the world model.

The dynamics input (rep state, action, sim context) is invariant to the root's
world xy and yaw, so the model cannot know where a fixed obstacle is: a contact
with it is a force the model cannot explain. It then fits the average over
touching and non-touching transitions. The model loss grows everywhere, and the
policy gradient through it ignores the obstacle. These features place the root
relative to a fixed box, so the model can predict the contact.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_POS_SCALE = 0.5
"""Local positions are divided by this (m): a root near the box reads O(1)."""


class BoxObstacleFeatures(nn.Module):
  """The root's pose in a fixed box's frame: ``[local_xyz / 0.5, heading_xy]``.

  ``heading_xy`` is the root's x-axis in the box frame, projected on the box's
  xy plane and normalized. With the joint state already in the dynamics input,
  this fixes where every body is relative to the box. Computing the bodies by
  forward kinematics here instead makes ``torch.compile`` of the world-model
  rollout take tens of minutes. Output ``(..., 5)``.
  """

  output_dim = 5

  def __init__(self, center: torch.Tensor, rot: torch.Tensor) -> None:
    super().__init__()
    self.register_buffer("center", center.float().clone())
    self.register_buffer("rot", rot.float().clone())  # columns: box axes in world

  @classmethod
  def from_env(cls, env: ManagerBasedRlEnv, geom_suffix: str) -> BoxObstacleFeatures:
    """Read the box geom ``*geom_suffix`` from world 0 of ``env``.

    The obstacle must be fixed and at the same pose in every world (the scene
    tasks use ``env_spacing = 0``). Call after a reset, so the poses are current.
    """
    model = env.sim.mj_model
    names = [model.geom(i).name for i in range(model.ngeom)]
    matches = [i for i, n in enumerate(names) if n.endswith(geom_suffix)]
    if len(matches) != 1:
      raise ValueError(f"expected one geom ending in {geom_suffix!r}, got {matches}")
    gid = matches[0]
    if int(model.geom_type[gid]) != 6:  # mjGEOM_BOX
      raise ValueError(f"geom {names[gid]!r} is not a box")
    data = env.sim.data
    center = data.geom_xpos[0, gid]
    rot = data.geom_xmat[0, gid].reshape(3, 3)
    if env.num_envs > 1:
      spread = (data.geom_xpos[:, gid] - center).abs().max()
      if spread > 1e-5:
        raise ValueError(f"box {names[gid]!r} differs across worlds by {spread:.3g} m")
    print(
      f"[INFO] Scene features: box {names[gid]!r} at {center.tolist()}, "
      f"half size {model.geom_size[gid].tolist()}"
    )
    return cls(center, rot)

  def forward(self, aux_state: torch.Tensor) -> torch.Tensor:
    """``aux_state``: ``(..., 7)`` root ``[pos(3), quat wxyz(4)]`` in the world."""
    pos, quat = aux_state[..., :3], aux_state[..., 3:7]
    local = (pos - self.center) @ self.rot  # R^T (p - c), row vectors
    w, x, y, z = quat.unbind(-1)
    # Root x-axis in the world (first column of the rotation matrix).
    fwd = torch.stack(
      [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1
    )
    head = (fwd @ self.rot)[..., :2]
    head = head / torch.sqrt(head.square().sum(-1, keepdim=True) + 1e-8)
    return torch.cat([local / _POS_SCALE, head], -1)
