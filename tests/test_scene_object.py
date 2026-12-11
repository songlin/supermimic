"""Tests for the scene object block of the gencoord representation."""

import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from supermimic.representations import GenCoordRepresentation
from supermimic.scene_object import AUX_DIM, FULL_DIM, PRED_DIM, REP_DIM

NUM_JOINTS = 5
BATCH = 4


K = 2  # objects


def _rep(num_objects: int = K) -> GenCoordRepresentation:
  return GenCoordRepresentation(NUM_JOINTS, torch.zeros(NUM_JOINTS), num_objects)


def _full_state() -> torch.Tensor:
  gen = torch.Generator().manual_seed(0)

  def rand(*shape):
    return torch.randn(*shape, generator=gen)

  def quat():
    return quat_from_euler_xyz(rand(BATCH), rand(BATCH), rand(BATCH))

  robot = [rand(BATCH, 3), quat(), rand(BATCH, NUM_JOINTS), rand(BATCH, 3)]
  robot += [rand(BATCH, 3), rand(BATCH, NUM_JOINTS)]
  obj = [
    t
    for _ in range(K)
    for t in (rand(BATCH, 3), quat(), rand(BATCH, 3), rand(BATCH, 3))
  ]
  return torch.cat(robot + obj, dim=-1)


def test_dims_grow_by_the_object_blocks():
  base, rep = _rep(0), _rep()
  assert rep.full_state_dim == base.full_state_dim + K * FULL_DIM
  assert rep.rep_state_dim == base.rep_state_dim + K * REP_DIM
  assert rep.prediction_dim == base.prediction_dim + K * PRED_DIM
  full = _full_state()
  assert rep.extract_aux_state(full).shape[-1] == 7 + K * AUX_DIM
  assert set(rep.loss_blocks(rep.represent(full), rep.extract_aux_state(full))) >= {
    "object_pos",
    "object_ori",
    "object_vel",
    "object_avel",
  }


def test_full_rep_full_round_trip():
  rep = _rep()
  full = _full_state()
  back = rep.reconstruct_full_state(rep.extract_aux_state(full), rep.represent(full))
  # Root z comes back from the rep state: equal here.
  torch.testing.assert_close(back, full, atol=1e-5, rtol=1e-5)


def test_object_integrates_its_world_velocity():
  rep = _rep()
  rep.substep_coeff = 1.0
  full = _full_state()
  aux, state = rep.extract_aux_state(full), rep.represent(full)
  next_aux, next_state = rep.apply_prediction(
    aux, state, torch.zeros(BATCH, rep.prediction_dim), 0.02
  )
  obj = full[:, -K * FULL_DIM :].unflatten(-1, (K, FULL_DIM))
  aux_obj = next_aux[:, 7:].unflatten(-1, (K, AUX_DIM))
  torch.testing.assert_close(aux_obj[..., 0:3], obj[..., 0:3] + obj[..., 7:10] * 0.02)
  # The world twist is unchanged by a zero prediction, whatever the root does.
  full_next = rep.reconstruct_full_state(next_aux, next_state)
  full_obj = full_next[:, -K * FULL_DIM :].unflatten(-1, (K, FULL_DIM))
  torch.testing.assert_close(full_obj[..., 7:13], obj[..., 7:13], atol=1e-5, rtol=1e-5)


def test_object_features_place_hands_and_objects():
  from supermimic.scene_object import HAND_BODIES, ObjectFeatures

  class _FK:  # every hand body at the root
    def __call__(self, root_pos, root_quat, qj, *_):
      b = len(HAND_BODIES)
      return root_pos.unsqueeze(-2).expand(*root_pos.shape[:-1], b, 3), None, None, None

  rep = _rep()
  feats = ObjectFeatures(_FK(), torch.zeros(3), torch.eye(3), K, rep.robot_rep_dim)
  full = _full_state()
  aux, state = rep.extract_aux_state(full), rep.represent(full)
  out = feats(aux, state)
  assert out.shape == (BATCH, feats.output_dim)
  # Object 0 at the root, identity orientation: hands read zero in its frame.
  aux = aux.clone()
  aux[:, 7:10] = aux[:, :3]
  aux[:, 10:14] = torch.tensor([1.0, 0, 0, 0])
  out = feats(aux, state)
  torch.testing.assert_close(out[:, : 3 * len(HAND_BODIES)], torch.zeros(BATCH, 24))
  # Object 1 relative to object 0: the last 3 values of object 0's block.
  block = 3 * len(HAND_BODIES) + 9 + 3 * (K - 1)
  torch.testing.assert_close(
    out[:, block - 3 : block], (aux[:, 14:17] - aux[:, 7:10]) / 0.5
  )
