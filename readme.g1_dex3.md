# SuperMimic: adapting to G1 + Dex3

2026-12-08

## Goal

SuperMimic now trains the same world-model motion tracking on a Unitree G1 with two Dex3-1
hands: 43 actuated joints instead of 29. The new task is `SuperMimic-GenCoord-G1-Dex3`. Hand
hardware and finger drives follow simple-rsi's `g1_dex3` embodiment
(`rsi/real2sim/rl/embodiments/g1_dex3.py`); everything else matches the body-only
`SuperMimic-GenCoord-G1` task.

## Robot model

The robot is mjlab's G1 MJCF with its rubber hands replaced by the Dex3 hands from SIMPLE's
`g1_29dof_with_hand.xml`. mjlab's body model, actuators, foot collisions, IMU and keyframe stay
unchanged.

- **Hand fragment:** `src/supermimic/scripts/build_g1_dex3_hands.py` extracts both hands into
  `src/supermimic/assets/g1_dex3/dex3_hands.xml`, plus 16 hand meshes (about 16 MB). Bodies,
  inertials and joint ranges are copied as is.
- **Grafting:** `src/supermimic/robots/g1_dex3.py` attaches each hand to `<side>_wrist_yaw_link`
  through a welded `<side>_hand_palm_link`. It sets the wrist inertial to SIMPLE's (wrist plus
  palm, 0.457 kg) and removes mjlab's rubber-hand mesh and hand capsule.
- **Joint order:** mjlab's depth-first order, the same as simple-rsi: legs, waist, left arm,
  left hand, right arm, right hand. Each hand is thumb 0–2, middle 0–1, index 0–1.
- **Collisions:** each finger link gets a capsule (a sphere for thumb_0) fitted to its mesh,
  and the palm a box, all named `*_collision`. mjlab's existing collision config then applies,
  including self-collision. Palm–thumb_1/thumb_2 contacts are excluded, because the palm box
  overlaps the thumb at the open pose.

Finger drives, from simple-rsi (which matches GR00T-WholeBodyControl's deployed Dex3
controller):

| Parameter | Value |
| --- | --- |
| kp / kd | 1.5 / 0.1 |
| Armature | 0.01 |
| Joint damping / frictionloss | 0.05 / 0.1 |
| Torque limit (N·m) | 0.7; 2.45 for thumb_0 |
| Action scale (rad) | 0.25 × limit / kp: 0.117; 0.408 for thumb_0 |

## Task and reward

`gencoord_dex3_env_cfg()` in `src/supermimic/tasks/env_cfgs.py` is `gencoord_env_cfg()` with
three changes; it is registered as `SuperMimic-GenCoord-G1-Dex3` in
`src/supermimic/tasks/__init__.py`.

- **Robot:** the G1 + Dex3 entity, so the policy outputs 43 actions and the world-model state
  carries 43 joint positions and velocities. The representation code was already generic in
  the joint count.
- **Action scale:** the finger values above, added to mjlab's G1 scales.
- **Tracked bodies:** the six distal finger links (`thumb_2`, `middle_1`, `index_1` per hand)
  join mjlab's 14 tracked bodies. The tracking reward scores body poses only, with no
  joint-angle term, so this is what makes finger motion count.

## Motion data

`src/supermimic/scripts/lerobot_to_motion.py --hands` writes 43-joint clips to
`<dataset>/motion_dex3/chunk-XXX/episode_XXXXXX.npz`. The finger joints come from
`observation.state[29:43]`, picked by name and reordered to the robot's order, because mjlab's
motion loader checks the clip's joints against the robot.

- Rate, root pose and velocities are the same as the 29-joint clips: 50 Hz, no resampling.
- All 15 episodes of `G1WholebodyLocoPnpBananaSonic-v0` are converted. Their 29 body joints are
  identical to the `motion/` clips.
- `motion_dex3/README.md` documents the joint order and the commands. It is local only, not yet
  on HF.

```bash
uv run src/supermimic/scripts/lerobot_to_motion.py \
  /hfm/data/simple/rsi/teleop_wbc/G1WholebodyLocoPnpBananaSonic-v0 --hands
```

## Verification and current run

A 40-iteration offline test on episode 14 trained normally, and the full run is now training.

- **Model:** compiles with 43 joints and 43 actuators; no hand contacts at the open pose.
- **Training test:** `Loss/state` 0.013 and mean episode length 48 at iteration 40, with no
  MuJoCo overflow or solver warnings. Speed was 2.39 s per iteration (17.1k env steps/s), about
  13% slower than the 29-joint run.
- **Run:** W&B `banana_ep14_dex3`, https://wandb.ai/ggsonglin/simple/runs/fucjiueh, on GPU 0,
  tmux `supermimic-1` window 8.

```bash
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1-Dex3 \
  --motion-file /hfm/data/simple/rsi/teleop_wbc/G1WholebodyLocoPnpBananaSonic-v0/motion_dex3/chunk-000/episode_000014.npz
```

In episode 14 the reference left palm sits up to 1.8 cm inside mjlab's hip capsule, which is
thicker than SIMPLE's hip; the policy has to keep the hand slightly off the reference there.
The code changes are not committed yet.
