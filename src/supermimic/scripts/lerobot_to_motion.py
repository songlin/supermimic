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
  """
  joints = G1_DEX3_JOINTS if hands else G1_JOINTS
  info = json.loads((dataset / "meta" / "info.json").read_text())
  fps = float(info["fps"])
  dt = 1.0 / fps
  chunk_size = int(info["chunks_size"])
  features = info["features"]
  joint_cols = _columns(features[state_key]["names"], joints, state_key)
  pose_cols = _columns(features[pose_key]["names"], POSE_FIELDS, pose_key)
  out_root = output_dir or dataset / ("motion_dex3" if hands else "motion")
  ids = episodes if episodes is not None else range(int(info["total_episodes"]))

  for ep in ids:
    chunk = ep // chunk_size
    src = dataset / info["data_path"].format(episode_chunk=chunk, episode_index=ep)
    table = pq.read_table(src, columns=[state_key, pose_key, "frame_index"])
    frames = table["frame_index"].to_numpy()
    if not np.array_equal(frames, np.arange(len(frames))):
      raise ValueError(f"{src}: frame_index is not 0..{len(frames) - 1}")
    if len(frames) < 3:
      raise ValueError(f"{src}: {len(frames)} frames; velocities need at least 3")
    state = np.stack(table[state_key].to_numpy(zero_copy_only=False))
    pose = np.stack(table[pose_key].to_numpy(zero_copy_only=False))[:, pose_cols]

    root_pos = pose[:, :3]
    root_quat = _continuous(pose[:, 3:7])
    joint_pos = state[:, joint_cols]
    arrays = {
      "root_pos_w": root_pos,
      "root_quat_w": root_quat,
      "root_lin_vel_w": np.gradient(root_pos, dt, axis=0),
      "root_ang_vel_w": _angular_velocity(root_quat, dt),
      "joint_pos": joint_pos,
      "joint_vel": np.gradient(joint_pos, dt, axis=0),
    }

    dst = out_root / f"chunk-{chunk:03d}" / f"episode_{ep:06d}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
      dst,
      fps=np.array([fps]),
      joint_names=np.array(joints),
      **{k: v.astype(np.float32) for k, v in arrays.items()},
    )
    print(f"episode {ep}: {len(frames)} frames @ {fps:g} Hz -> {dst}")


if __name__ == "__main__":
  tyro.cli(main)
