# mjlab `Entity.indexing` cheat sheet

Source: `../mjlab_research/src/mjlab/entity/entity.py` (`EntityIndexing`, built in `Entity._compute_indexing`).

The scene compiles all entities into **one** `MjModel`/`Data`. `entity.indexing` maps
**entity-local index → global index** into those shared arrays.

## Fields

| Group | Fields | Meaning / indexes into |
|---|---|---|
| Elements | `bodies, joints, geoms, sites, tendons, cameras, lights, materials, textures, pairs, actuators` | `MjsXxx` spec handles (names, attrs); `.id` = global id. `bodies` skips worldbody; `joints` excludes the free joint; `actuators` is `None` if unactuated. |
| IDs | `body_ids` | `xpos, xquat, xipos, cvel, xfrc_applied, model.body_*` |
| | `geom_ids` / `site_ids` | `geom_xpos/xmat` / `site_xpos/xmat` |
| | `joint_ids` | `model.jnt_*` (e.g. `jnt_range`), **not** qpos |
| | `ctrl_ids` | `ctrl, actuator_force` (empty if unactuated) |
| | `tendon_ids, cam_ids, light_ids, mat_ids, tex_ids, pair_ids` | matching per-element arrays |
| | `mocap_id` | `mocap_pos/quat`; `None` unless fixed-base mocap |
| Addresses | `joint_q_adr` / `joint_v_adr` | non-free joint columns of `qpos` / `qvel, qacc` |
| | `free_joint_q_adr` (7) / `free_joint_v_adr` (6) | floating base; q = `[xyz, wxyz]`, `[3:7]` is the quat |
| Property | `root_body_id` | `bodies[0].id` |

IDs ≠ addresses because joints have different widths: free 7q/6v, ball 4q/3v, hinge/slide 1q/1v.

## Example (robot with a floating base + 29 hinges, then a table)

```
qpos:   [ free(7) | hinges(29) | ... ]   free_joint_q_adr=[0..6], joint_q_adr=[7..35]
qvel:   [ free(6) | hinges(29) | ... ]   free_joint_v_adr=[0..5], joint_v_adr=[6..34]
bodies: [ world | pelvis ... ankle | table ]   body_ids=[1..30]
```
Actual numbers depend on scene order — never hard-code.

## Usage

```python
data.qpos[:, idx.joint_q_adr]          # (N, nq_joint)
data.xpos[:, idx.body_ids]             # (N, nb, 3)
# local subset (find_bodies / motion.body_indexes) -> global:
data.xpos[:, idx.body_ids[local_ids]]  # e.g. scripts/viewers.py:94
```

## Gotchas
1. `joint_ids` → `model.jnt_*`; `joint_q_adr`/`joint_v_adr` → `qpos`/`qvel`.
2. Never index global arrays with local ids; compose through `idx.*_ids[local]` first.
3. Worldbody and free joint are excluded from `bodies`/`joints`.
4. Writes with two index tensors: use `data[env_ids[:, None], ids]` (see `_outer_index`), else you get a diagonal.
5. Free-joint-only object → empty `joint_q_adr`; fixed-base → empty `free_joint_q_adr`.
