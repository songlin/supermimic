# G1 model resources: SIMPLE vs mjlab vs MuJoCo Menagerie

2026-12-08

This note compares the three G1 MJCF sources that this repo touches and records which one each
part of our `G1 + Dex3` robot (`src/supermimic/robots/g1_dex3.py`) follows. See
[readme.g1_dex3.md](readme.g1_dex3.md) for how the Dex3 task itself is built.

| Name below | File | Origin |
|---|---|---|
| **SIMPLE** | `/hfm/data/simple/robots/g1_sonic/g1_29dof_with_hand.xml` | SIMPLE's G1 + Dex3 (43 DoF) |
| **mjlab** | `mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml` | mjlab's G1 (29 DoF, rubber hands) |
| **Menagerie** | `unitree_g1/g1_with_hands.xml`, `g1.xml`, `g1_mjlab.xml` in [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1), commit `526cc49` (2026-12-03) | Unitree's official `g1_29dof_rev_1_0` / `g1_29dof_with_hand_rev_1_0` |
| **Ours** | `get_g1_dex3_robot_cfg()`: mjlab's G1 + `src/supermimic/assets/g1_dex3/dex3_hands.xml` | Body from mjlab, hands from SIMPLE |

## Summary

- **mjlab's `g1.xml` is Menagerie's `g1_mjlab.xml`.** They differ only in line wrapping and one
  light, which Menagerie has since moved to its scene file.
- **The Dex3 hands are physically identical in SIMPLE, Menagerie and ours.** That covers
  kinematics, the masses and inertias of the wrist plus hand, and the finger joint ranges. Our 16
  hand STLs are byte-for-byte identical to Menagerie's.
- **SIMPLE is the outlier for the body.** It uses the older torso (`torso_link.STL`, 9.598 kg).
  Menagerie and ours use the rev 1.0 torso (`torso_link_rev_1_0.STL`, 7.818 kg).
- **Joint friction, damping and actuators differ by design** in each source (see below). They
  aren't geometry or mass errors.

## Masses

| | SIMPLE | Ours | Menagerie with hands | Menagerie / mjlab without hands |
|---|---|---|---|---|
| Total mass | 36.165 | **34.394** | 34.394 | 33.341 |
| `torso_link` | **9.598** | 7.818 | 7.818 | 7.818 |
| `waist_yaw_link` | **0.244** | 0.214 | 0.214 | 0.214 |
| `waist_roll_link` | **0.047** | 0.086 | 0.086 | 0.086 |
| `<side>_wrist_yaw_link` | 0.4574 | 0.4574 | 0.4574 | 0.2546 (rubber hand) |
| Wrist + hand subtree, per side | 0.7811 | 0.7811 | 0.7811 | 0.2546 |

All masses are in kg. Every other body has the same mass in all four models.

- **Which torso to use** depends on the hardware revision. Ours follows rev 1.0. Switch only if
  the robot is the older revision, or to match SIMPLE exactly.
- **The wrist inertial** in Dex3 models includes the palm, because the source models have no
  palm body. `_WRIST_INERTIAL` in `g1_dex3.py` copies that value, and our separate
  `<side>_hand_palm_link` is massless.

## Hands (left side; the right is mirrored)

| | SIMPLE | Menagerie with hands | Ours |
|---|---|---|---|
| Wrist + hand CoM in wrist frame (m) | (0.0988, −0.0044, 0) | same | same |
| `index_1` position in wrist frame (m) | (0.165, 0.0046, 0.0285) | same | same |
| Finger joint ranges | — | same in all three | — |
| Body tree | Palm is a geom on `wrist_yaw_link` | Same as SIMPLE | Palm is its own welded, massless body; finger roots are its children |
| Collision geoms | 8 meshes + a box on thumb_1 | Same as SIMPLE | Fitted primitives: palm box, 6 capsules, thumb_0 sphere, all `*_collision` |
| Contact settings | condim 3, friction 1 | Same | mjlab `FULL_COLLISION`: condim 1 (self-contacts frictionless), contype/conaffinity 1 |
| Palm–thumb contacts | Possible | Possible | `thumb_1` and `thumb_2` excluded, because the palm box overlaps the folded thumb |

## Joints and actuators

| | SIMPLE | Menagerie with hands | Ours (built entity) |
|---|---|---|---|
| Body joint armature | 0.01 | 0.01 | From mjlab's actuator config, e.g. hip pitch 0.0102, wrist yaw 0.0043 |
| Body joint damping | 0.05 | 0 | 0 |
| Body joint friction loss | 0.2 (0.1 on wrist pitch/yaw) | 0.3 | 0 |
| Finger armature / damping / friction loss | 0.01 / 0.05 / 0.1 | 0.01 / 0 / 0.3 | 0.01 / 0.05 / 0.1 |
| Actuator type | `<motor>` (torque); PD computed outside MuJoCo (simple-rsi) | `position`, kp 500, on every joint | MuJoCo `position` actuators from mjlab configs |
| Body gains | External | kp 500 | mjlab's G1 gains, e.g. hip pitch kp 40.18 / kv 2.56 |
| Finger gains | External (simple-rsi: kp 1.5, kd 0.1) | kp 500 | kp 1.5, kv 0.1 |
| Finger torque limit | ±1.4 (±2.45 thumb_0) | ±1.4 (±2.45 thumb_0) | **±0.7** (±2.45 thumb_0), the deployed controller's limit |
| Integrator in the XML | Euler | implicitfast | Euler in the XML; mjlab's sim config sets the one actually used |
| Timestep in the XML | 0.002 | 0.002 | 0.002 in the XML; the task sets the one actually used (tracking uses 0.005) |

- **Our fingers follow the deployed Dex3 controller** (simple-rsi / GR00T-WholeBodyControl).
- **Our body follows mjlab's G1**, which has no joint damping or friction loss.
- **Menagerie's kp 500 is a generic placeholder**, not a deployed gain.

## Fix applied: phantom palm mass (2026-12-08)

`build_g1_dex3_hands.py` gave the palm `mass = 0`, so the written `<side>_hand_palm_link` had no
`<inertial>` element, and MuJoCo (`inertiafromgeom="auto"`) computed its mass from its geoms.
The palm's collision box had the default density of 1000 kg/m³, which made the palm weigh
**0.318 kg**. That made each hand 1.099 kg instead of 0.781 kg and moved the hand's centre of mass
by about 4 mm.

The script now sets `density=0` on every collision geom, and `dex3_hands.xml` has been
regenerated. Only `density="0"` attributes changed. The hand subtree and total mass now match
SIMPLE and Menagerie exactly. Checkpoints trained before this fix used a heavier hand.

## Reproducing the comparison

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
(cd mujoco_menagerie && git sparse-checkout set unitree_g1)
```

```python
import mujoco
from supermimic.robots.g1_dex3 import get_spec
ours = get_spec().compile()            # hands + body, before actuators are added
men  = mujoco.MjModel.from_xml_path("mujoco_menagerie/unitree_g1/g1_with_hands.xml")
simp = mujoco.MjModel.from_xml_path("/hfm/data/simple/robots/g1_sonic/g1_29dof_with_hand.xml")
for n in ("torso_link", "left_wrist_yaw_link", "left_hand_palm_link"):
    print(n, *(m.body_mass[m.body(n).id] if n in [m.body(i).name for i in range(m.nbody)] else None
               for m in (simp, ours, men)))
print("total", simp.body_mass.sum(), ours.body_mass.sum(), men.body_mass.sum())
```

Use `Entity(get_g1_dex3_robot_cfg()).spec.compile()` (from `mjlab.entity`) to check the
fully built robot, including actuator gains, armature and contact settings.
