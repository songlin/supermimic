# Banana pick-and-place scene

2026-12-08. Status: **implemented**; the task is `SuperMimic-GenCoord-G1-Dex3-Banana`.

`SuperMimic-GenCoord-G1-Dex3` trains on an empty scene with only a ground plane. The new task
adds the scene of SIMPLE's `rsi/G1WholebodyLocoPnpBananaSonic-v0`, which
`./simple.sh real2sim preview rsi/G1WholebodyLocoPnpBananaSonic-v0` shows from
`/hfm/songlin/simple-rsi`. The objects are scene only: they are not in the world model's state,
goal or reward. Only the bodies in the contact chain are imported: ground, robot, table, basket
and banana. The room, the furniture and the other static background are left out.

See [readme.g1.md](readme.g1.md) for the robot model and [readme.g1_dex3.md](readme.g1_dex3.md)
for the Dex3 task.

```bash
# Once: scene assets
uv run src/supermimic/scripts/build_loco_pnp_banana_scene.py

# Train (the last flag makes the world model table-aware, see section 3 below)
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1-Dex3-Banana \
  --motion-file /hfm/data/simple/rsi/teleop_wbc/G1WholebodyLocoPnpBananaSonic-v0/motion_dex3/chunk-000/episode_000014.npz \
  --runner.scene-obstacle-geom table_collision_0
```

## Target layout: episode 14

The scene must match the starting layout of the motion we train on:
`/hfm/data/simple/rsi/teleop_wbc/G1WholebodyLocoPnpBananaSonic-v0/motion_dex3/chunk-000/episode_000014.npz`.
That is episode 14 of the dataset: 955 frames at 50 Hz. The `.npz` root pose at frame 0 is equal
to the parquet's `observation.base_pose` at frame 0.

**Episode 14 uses SIMPLE's fixed layout**, the recorded, centered layout that `--seed 0` gives.
Its `dr_state_dict["spatial"]`, in `meta/episodes.jsonl`, has these values:

| | Position (m) | Quaternion (wxyz) | Source of the same values |
|---|---|---|---|
| Robot spawn | (−0.44936, −0.34962, −0.0287) | (0.98567, 0, 0, 0.16869), yaw ≈ 19.4° | `robot_region` / `robot_orientation_region`, the centre of the range |
| Basket | (0.57421, 0.50383, 0.79393) | (0.88788, 0, 0, −0.46008) | `basket_01` in `scene.xml`, exact |
| Banana | (0.67539, 0.27297, 0.80219) | (0.87427, −0.13734, 0.07226, −0.45997) | `banana_01` in `scene.xml`, exact |

At frame 0 of the recording, the robot root is at (−0.44432, −0.34412, 0.76373), and SONIC has
already run its settle steps. The basket is exactly at its layout pose. The banana is within
0.04 mm, with its tilt slightly changed by the settle.

So **the default poses in `scene.xml` are episode 14's layout**, and the static scene needs no
pose remapping. Other episodes randomize the robot (±20 cm, ±15°), the banana (±10 cm, ±90°) and
the basket (±5 cm, ±10°). Supporting them would mean reading each episode's `dr_state_dict`, which
is not needed for episode 14.

## Sources

### Scene: `/hfm/data/simple/rsi/real2sim/loco_pnp_banana/scene/scene.xml`

The file has 17 top-level bodies. SIMPLE's task config (`simple-rsi/src/rsi/real2sim/task/loco_pnp_banana.py:110`)
names the contact chain as the table and the floor, plus the banana and the basket. It treats
everything else as visual background (`real2sim:scene`).

| Body | In scene.xml | What SIMPLE's preview does with it | What we import |
|---|---|---|---|
| `ground_01` | 3×3 m plane at z = 0, plus a visual mesh | Replaces it with SIMPLE's ground plane at z = 0 | **Nothing new.** mjlab's plane is already at z = 0 with friction 1 |
| `table_01` | Fixed, 9 kg: 9 collision boxes (top and legs) + 9 visual meshes | Uses **only the top box** as a collider; the legs are visual only (`scene_dr.table_surface`) | Fixed body: top box as the collider, meshes for display |
| `basket_01` | 0.3 kg: 32 boxes + 1 convex mesh collider + a visual mesh | Welded in the preview, per simple-rsi's `rl/README.md`. Static in episode 14 | Free body (free joint), so the banana and the hands can push it |
| `banana_01` | Free joint, 0.12 kg: 8 collision spheres with declared masses + a visual mesh | Free body | Free body |

These bodies are left out: `cabinet_*`, `waste_bin_01`, `pole_01`, `overhead_fixture_01`,
`foreground_basket_01`, `table_device_01`, `room_dividers_01` and `room_shell_01`.

**Physics settings match ours.** SIMPLE uses a 0.005 s physics step and 50 Hz control, the same as
mjlab's tracking task (timestep 0.005, decimation 4). The scene's geoms use friction 1 and condim 3.
The scene file's `gravity="0 0 0"` doesn't matter, because only its bodies are imported.

### Motion: episode 14 of `/hfm/data/simple/rsi/teleop_wbc/G1WholebodyLocoPnpBananaSonic-v0`

The dataset has 15 episodes at 50 Hz, and we train on episode 14 only (955 frames). Each frame's
`observation.object_poses` holds 14 values: the basket's position and quaternion (wxyz), then the
banana's. They are in the same world frame as `observation.base_pose`, which
`lerobot_to_motion.py` already uses for the robot's root. In episode 14:

- **The robot** starts at (−0.444, −0.344, 0.764) and walks about 1.0 m to the table, ending at
  (0.444, 0.109, 0.789).
- **The banana** stays on the table until the hand reaches it. It is first nudged at frame 623 and
  is within 1 cm of its start until frame 669. It is lifted from frame 716, peaks at z 1.04 at
  frame 832, and is dropped into the basket by frame 903. It ends at z 0.811, 3.1 cm from the
  basket's centre: 0.227 m and 36.6° from where it started.
- **The basket does not move.** Over all 955 frames its position varies by under 4 µm and its
  orientation by 0.0°. It stays at its `scene.xml` pose, (0.57421, 0.50383, 0.79393).

The basket is still a free body. The banana lands in it and the hands work next to it, so in the
sim a knock should move it rather than meet a welded wall. Episode 14 is not typical here: the
basket moves more than 1 mm in 10 of the other 14 episodes, by up to 4.6 cm and 23°, always in the
last ~50 frames when the banana is placed.

## What was built

### 1. Scene assets: `scripts/build_loco_pnp_banana_scene.py`

Reads `scene.xml` with `MjSpec` and writes `src/supermimic/assets/loco_pnp_banana/`: `table.xml`,
`basket.xml`, `banana.xml`, 12 `.obj` meshes (128 KB) and `layout.json`, the world pose of each
body.

- **Table:** fixed. Only the top box collides, as in SIMPLE's `scene_dr.table_surface`; the legs
  are display meshes only.
- **Basket and banana:** free bodies. The basket is welded in `scene.xml` and static in episode 14,
  but it gets a free joint so that contacts can move it (see above). Masses match SIMPLE: basket 0.300 kg, banana 0.120 kg.
- **Collision geoms** keep the scene's shapes, declared masses, condim, friction and solref.
  Visual meshes are `group=2`, non-colliding and `density=0`.
- **Collision bits.** Two geoms collide when `ct_a & ca_b or ct_b & ca_a`; the robot and the
  ground are (1, 1).

  | Geoms | (contype, conaffinity) | Collides with |
  |---|---|---|
  | Table top | (2, 1) | robot, banana, basket base |
  | Basket's 32 wall boxes | (4, 1) | robot, banana; not the table |
  | Basket base plate, banana spheres | (1, 7) | everything |

  The basket rests on its base plate (z 0–9 mm). Without the filter its wall boxes also touch the
  table top and add about 130 contacts per world.
- **Layout check:** the script fails if a pose differs from episode 14's
  `dr_state_dict["spatial"]` by more than 1e-4.

`src/supermimic/scenes/loco_pnp_banana.py` turns the files into mjlab entities at the layout
poses. A free body's model pose (`qpos0`) is also set to the layout. Without it, mujoco_warp
counts contacts at `qpos0` when it allocates buffers, with the objects at the origin inside the
robot (191 contacts, which overflows `nconmax`).

### 2. Env config: `gencoord_dex3_banana_env_cfg` (`tasks/env_cfgs.py`)

`gencoord_dex3_env_cfg` plus the following. Observations, goal, rewards and the world model are
unchanged.

- **Entities:** `table`, `basket` and `banana`. `scene.env_spacing = 0`, so every env shares the
  world frame of the layout. Each mujoco_warp world is its own simulation, so envs can't touch
  each other; in the viewer they draw on top of each other.
- **Object reset:** the tracking task has no scene reset, so `reset_basket` and `reset_banana`
  (`mdp.reset_root_state_uniform` with an empty range) put both objects back on their layout
  pose, at rest, at every reset.
- **Contact buffers:** `nconmax = 160` and `njmax = 800` per world. The robot-only task uses 35 and
  250.

### 3. Table-aware world model: `--runner.scene-obstacle-geom` (`scene_features.py`)

**Problem.** The dynamics input (rep state, action, sim context) does not depend on the root's
world xy or yaw. So the model can't tell where the table is, and a hand-table contact is a
force it cannot explain. Run `sa5tqshi`, trained without this fix:

- The world-model state loss is ~15× that of the same task without collisions (`i1pol43p`), and
  the root-position loss ~55×.
- The policy gradient through the model ignores the table. The hands press on it (10–20 N, in up
  to 83% of envs over frames 350–600), and the robot then slides away: root error grows from
  0.17 m to 1.7 m by the end of the clip.

**Fix.** `BoxObstacleFeatures` appends 5 numbers to the dynamics input, computed from the
predicted root pose (`aux_state`): the root position in the table-top box's frame (divided by
0.5 m), and the root heading in that frame (unit xy). With the joint state already in the input,
this places every body relative to the table, so the model can learn the contact forces. The
features are differentiable, so the policy gradient now sees the contacts as well. The box pose
is read from the sim at build time and saved in `world_model.pt`. When
`scene_obstacle_geom` is `None` (the default), the model is unchanged.

Feeding the hand positions from forward kinematics instead kept the first `torch.compile` of
the world-model rollout running for over 20 min without finishing, so the root pose is used.

**Result** (run `1mwiy9dq`, same settings as `sa5tqshi` plus the flag):

- Training return (max 50): 46.9 at W&B step 600, where `sa5tqshi` needed ~2,400 steps to reach
  46.5. It is ~48 by step 2,000 (checkpoint `v20`) and 48.6 at step 26,500.
- World-model state loss: 0.0004, against 0.0025 for `sa5tqshi`.
- Replay from frame 0, 256 envs under training randomization: up to 91% of envs touch the table
  between frames 400 and 750. The root error stays at 0.02–0.05 m, the body error is ~1 cm, and
  there are no falls.

## Checks done

- The existing 205 unit tests pass.
- **Env smoke test (16 envs):** at reset both objects are exactly on the layout. After they are
  knocked or moved away, the next reset puts them back exactly.

## Limitations

1. **Mid-clip starts.** The objects always reset to the frame-0 layout. A start after frame ~669
   has the hand reaching for or holding a banana that is still on the table.
2. **Other episodes.** Only episode 14 matches the scene layout. Training on the others needs each
   episode's layout at reset, from its `dr_state_dict`.
3. **Motion files.** The `motion_dex3/*.npz` files on disk still have the object fields
   (`object_pos_w` and the others) from an earlier `--objects` run. mjlab's loader ignores them.
4. **Table features assume a fixed table.** The box pose is read once and must be the same in
   every world (`env_spacing = 0`). Per-episode layouts would need the box pose in the sim
   context instead.

## Useful references in simple-rsi

- `src/rsi/real2sim/task/loco_pnp_banana.py`: the task, its spatial randomization and the
  contact-chain comment.
- `src/rsi/real2sim/task/scene_dr.py`: `export_body` (per-body collision and visual export) and
  `table_surface` (the top-box-only table).
- `src/rsi/real2sim/rl/README.md`: the Newton port of the same contact chain (humanoid, banana,
  basket, table), with the basket free.
