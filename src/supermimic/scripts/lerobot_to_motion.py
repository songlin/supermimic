# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pyarrow", "scipy", "tyro"]
# ///
"""Convert a LeRobot G1 dataset's episodes to mjlab motion ``.npz`` files.

One ``.npz`` per episode, in the format mjlab's ``csv_to_npz`` writes and
SuperMimic trains on (``--motion-file``): ``fps``, ``joint_names`` and per-frame
``root_pos_w``, ``root_quat_w`` (wxyz), ``root_lin_vel_w``, ``root_ang_vel_w``,
``joint_pos``, ``joint_vel`` (float32, world frame, m / rad).

Frames are taken as recorded, at the dataset rate (``meta/info.json`` fps,
50 Hz for the teleop sets, which is also the policy's control rate), so nothing
is interpolated. The root is ``observation.base_pose`` (pelvis); the 29 G1 body
joints (43 with the Dex3 fingers, ``--hands``) are picked from
``observation.state`` by name, in the robot's joint order. Velocities follow
``csv_to_npz``: central differences (one-sided at the ends) for the root
position and joints, and the SO(3) central difference of the root orientation
for the angular velocity, its end samples repeated.

  uv run src/supermimic/scripts/lerobot_to_motion.py \
    /hfm/data/simple/rsi/teleop_wbc/G1WholebodyLocoPnpBananaSonic-v0

writes ``<dataset>/motion/chunk-XXX/episode_XXXXXX.npz``; with ``--hands``,
``<dataset>/motion_dex3/chunk-XXX/episode_XXXXXX.npz``.

With ``--contacts``, each file also holds the hand-object contacts of the
episode, read from ``<dataset>/contacts/episode_XXXXXX.npz``, which simple-rsi's
physics replay writes (frame t is the dataset's row t)::

  ./simple.sh replay rsi/G1WholebodyLocoPnpBananaSonic-v0 \
    --data-dir data/rsi/teleop_wbc/G1WholebodyLocoPnpBananaSonic-v0 --episodes 14 \
    --no-stop-on-success \
    --contacts-dir data/rsi/teleop_wbc/G1WholebodyLocoPnpBananaSonic-v0/contacts

The added fields (mjlab's motion loader ignores them; ``supermimic.contacts``
reads them):

- ``object_names (O,)``, ``object_pos_w (T, O, 3)``, ``object_quat_w (T, O, 4)``
  (wxyz): the scene objects' world poses in the replay.
- ``contact_object``: the object whose contacts are kept (``--contact-object``).
- ``contact_body_names (L,)``: the robot bodies that ever touch it.
- ``contact_mask (T, L)``: whether body l touches it at frame t.
- ``contact_pos_o (T, L, 3)``: the contact point in the object's frame, the
  force-weighted mean of body l's contacts (zero without contact).
- ``contact_pos_b (T, L, 3)``: the same point in body l's frame.
- ``contact_force (T, L)``: body l's total normal force (N).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pyarrow.parquet as pq
import tyro
from scipy.spatial.transform import Rotation

# G1 29-DoF body joints in mjlab's (and the LAFAN1 retargeting) order.
G1_JOINTS = [
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
  "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
  "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
  "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
  "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
]  # fmt: skip
# The 43 joints of the G1 with Dex3 hands, in the robot's order
# (``SuperMimic-GenCoord-G1-Dex3``, simple-rsi's ``g1_dex3``): each hand follows
# its arm.
DEX3_LINKS = [
  "thumb_0",
  "thumb_1",
  "thumb_2",
  "middle_0",
  "middle_1",
  "index_0",
  "index_1",
]
G1_DEX3_JOINTS = [
  *G1_JOINTS[:22],
  *(f"left_hand_{link}_joint" for link in DEX3_LINKS),
  *G1_JOINTS[22:],
  *(f"right_hand_{link}_joint" for link in DEX3_LINKS),
]
POSE_FIELDS = ["pos_x", "pos_y", "pos_z", "quat_w", "quat_x", "quat_y", "quat_z"]


def _columns(names: list[str], wanted: list[str], key: str) -> list[int]:
  missing = [n for n in wanted if n not in names]
  if missing:
    raise KeyError(f"{key} lacks {missing}")
  return [names.index(n) for n in wanted]


def _continuous(quat_wxyz: np.ndarray) -> np.ndarray:
  """Unit quaternions with the first w >= 0 and no sign flip between rows."""
  q = quat_wxyz / np.linalg.norm(quat_wxyz, axis=1, keepdims=True)
  sign = np.ones(len(q))
  sign[0] = -1.0 if q[0, 0] < 0 else 1.0
  dots = np.einsum("ij,ij->i", q[1:], q[:-1])
  sign[1:] = sign[0] * np.cumprod(np.where(dots < 0, -1.0, 1.0))
  return q * sign[:, None]


def _angular_velocity(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
  """World-frame angular velocity: rotvec(q[t+1] q[t-1]^-1) / 2dt, ends repeated."""
  rot = Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]])  # scipy is xyzw
  omega = (rot[2:] * rot[:-2].inv()).as_rotvec() / (2.0 * dt)
  return np.concatenate([omega[:1], omega, omega[-1:]])


def main(
  dataset: Annotated[Path, tyro.conf.Positional],
  output_dir: Path | None = None,
  episodes: list[int] | None = None,
  state_key: str = "observation.state",
  pose_key: str = "observation.base_pose",
  hands: bool = False,
  contacts: bool = False,
  contact_object: str = "banana_01",
  hand_key: str | None = None,
  hand_squeeze: float = 1.0,
) -> None:
  """Write one mjlab motion ``.npz`` per episode of ``dataset``.

  Args:
    dataset: LeRobot dataset root (holds meta/info.json and data/).
    output_dir: Defaults to ``<dataset>/motion``, or ``<dataset>/motion_dex3``
      with ``hands``.
    episodes: Episode indices to convert; default all.
    state_key: Feature holding the joint positions, with per-joint names.
    pose_key: Feature holding the root pose as pos xyz + quat wxyz.
    hands: Also write the 14 Dex3 finger joints (43 joints, for
      ``SuperMimic-GenCoord-G1-Dex3``) instead of the 29 body joints.
    contacts: Also write the object poses and the robot's contacts with
      ``contact_object``, from ``<dataset>/contacts/episode_XXXXXX.npz``.
    contact_object: The object (MuJoCo body name) whose contacts are kept.
    hand_key: Take the 14 Dex3 finger joints from this feature instead of
      ``state_key`` (with ``hands``). ``action`` holds the commanded finger
      targets: equal to the measured joints while the hand is free, but closed
      past the object while it grasps, which is what squeezes the object.
    hand_squeeze: With ``hand_key``, scale the commanded fingers' offset from
      the measured ones: ``state + hand_squeeze * (command - state)``. Above 1
      grips harder than the demonstration; the free hand is unchanged.
  """
  joints = G1_DEX3_JOINTS if hands else G1_JOINTS
  info = json.loads((dataset / "meta" / "info.json").read_text())
  fps = float(info["fps"])
  dt = 1.0 / fps
  chunk_size = int(info["chunks_size"])
  features = info["features"]
  hand_joints = [j for j in joints if "_hand_" in j] if hand_key else []
  if hand_key and not hands:
    raise ValueError("hand_key needs hands")
  body_joints = [j for j in joints if j not in hand_joints]
  joint_cols = _columns(features[state_key]["names"], body_joints, state_key)
  hand_cols = (
    _columns(features[hand_key]["names"], hand_joints, hand_key) if hand_key else []
  )
  pose_cols = _columns(features[pose_key]["names"], POSE_FIELDS, pose_key)
  out_root = output_dir or dataset / ("motion_dex3" if hands else "motion")
  ids = episodes if episodes is not None else range(int(info["total_episodes"]))

  for ep in ids:
    chunk = ep // chunk_size
    src = dataset / info["data_path"].format(episode_chunk=chunk, episode_index=ep)
    keys = [state_key, pose_key, "frame_index"] + ([hand_key] if hand_key else [])
    table = pq.read_table(src, columns=keys)
    frames = table["frame_index"].to_numpy()
    if not np.array_equal(frames, np.arange(len(frames))):
      raise ValueError(f"{src}: frame_index is not 0..{len(frames) - 1}")
    if len(frames) < 3:
      raise ValueError(f"{src}: {len(frames)} frames; velocities need at least 3")
    state = np.stack(table[state_key].to_numpy(zero_copy_only=False))
    pose = np.stack(table[pose_key].to_numpy(zero_copy_only=False))[:, pose_cols]

    root_pos = pose[:, :3]
    root_quat = _continuous(pose[:, 3:7])
    joint_pos = np.empty((len(frames), len(joints)))
    body_idx = [joints.index(j) for j in body_joints]
    joint_pos[:, body_idx] = state[:, joint_cols]
    if hand_key:
      hand = np.stack(table[hand_key].to_numpy(zero_copy_only=False))[:, hand_cols]
      measured = state[
        :, _columns(features[state_key]["names"], hand_joints, state_key)
      ]
      hand = measured + hand_squeeze * (hand - measured)
      joint_pos[:, [joints.index(j) for j in hand_joints]] = hand
    arrays = {
      "root_pos_w": root_pos,
      "root_quat_w": root_quat,
      "root_lin_vel_w": np.gradient(root_pos, dt, axis=0),
      "root_ang_vel_w": _angular_velocity(root_quat, dt),
      "joint_pos": joint_pos,
      "joint_vel": np.gradient(joint_pos, dt, axis=0),
    }

    extra: dict[str, np.ndarray] = {}
    if contacts:
      extra = _contact_fields(
        dataset / "contacts" / f"episode_{ep:06d}.npz", len(frames), contact_object
      )

    dst = out_root / f"chunk-{chunk:03d}" / f"episode_{ep:06d}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
      dst,
      fps=np.array([fps]),
      joint_names=np.array(joints),
      **{k: v.astype(np.float32) for k, v in arrays.items()},
      **extra,
    )
    note = ""
    if contacts:
      touching = extra["contact_mask"].any(1)
      note = (
        f", {int(touching.sum())} frames in contact with {contact_object} "
        f"({', '.join(extra['contact_body_names'])})"
      )
    print(f"episode {ep}: {len(frames)} frames @ {fps:g} Hz{note} -> {dst}")


def _contact_fields(path: Path, num_frames: int, obj: str) -> dict[str, np.ndarray]:
  """The motion-file contact fields from a replay's contact file (see the module doc)."""
  if not path.exists():
    raise FileNotFoundError(f"{path}: replay the episode with --contacts-dir first")
  src = np.load(path)
  names = [str(n) for n in src["object_names"]]
  if obj not in names:
    raise KeyError(f"{path}: no object {obj!r}; objects are {names}")
  if src["object_pos_w"].shape[0] != num_frames:
    raise ValueError(
      f"{path}: {src['object_pos_w'].shape[0]} frames, the episode has {num_frames} "
      "(replay with --no-stop-on-success)"
    )
  keep = src["object"] == names.index(obj)
  frame, body, force = src["frame"][keep], src["robot_body"][keep], src["force"][keep]
  pos_o, pos_b = src["pos_obj"][keep], src["pos_link"][keep]
  bodies = sorted(set(body.tolist()))
  col = {b: i for i, b in enumerate(bodies)}
  weight = np.zeros((num_frames, len(bodies)))
  sum_o = np.zeros((num_frames, len(bodies), 3))
  sum_b = np.zeros((num_frames, len(bodies), 3))
  for t, b, f, po, pb in zip(frame, body, force, pos_o, pos_b, strict=True):
    weight[t, col[b]] += f
    sum_o[t, col[b]] += f * po
    sum_b[t, col[b]] += f * pb
  mask = weight > 0
  denom = np.where(mask, weight, 1.0)[..., None]
  quat = np.stack(
    [_continuous(src["object_quat_w"][:, k]) for k in range(len(names))], 1
  )
  return {
    "object_names": np.array(names),
    "object_pos_w": src["object_pos_w"].astype(np.float32),
    "object_quat_w": quat.astype(np.float32),
    "contact_object": np.array(obj),
    "contact_body_names": np.array(bodies),
    "contact_mask": mask,
    "contact_pos_o": (sum_o / denom).astype(np.float32),
    "contact_pos_b": (sum_b / denom).astype(np.float32),
    "contact_force": weight.astype(np.float32),
  }


if __name__ == "__main__":
  tyro.cli(main)
