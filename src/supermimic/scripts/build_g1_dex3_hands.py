"""Extract the Dex3 hands of SIMPLE's G1 MJCF into ``assets/g1_dex3``.

Writes ``dex3_hands.xml`` and copies the hand meshes next to it. The fragment
holds one ``<side>_hand_palm_link`` subtree per side, welded to the wrist yaw
link at the palm mesh's offset; ``supermimic.robots.g1_dex3`` attaches it to
mjlab's G1. Bodies, inertials, joints and meshes are copied from the source;
finger joints keep its ``finger_motor`` class (damping 0.05, frictionloss 0.1;
armature comes from the actuator config). Collision geoms are primitives fitted
to each link's collision mesh (a capsule along the mesh's principal axis, a box
for the palm) and named ``*_collision`` so mjlab's collision config picks them up. Every
geom has ``density=0``: masses come only from the copied inertials (the palm
body has none, so a dense geom there would give it mass from its volume).

  uv run src/supermimic/scripts/build_g1_dex3_hands.py \
    --source /hfm/data/simple/robots/g1_sonic/g1_29dof_with_hand.xml
"""

from __future__ import annotations

import shutil
from pathlib import Path

import mujoco
import numpy as np
import tyro

OUT_DIR = Path(__file__).resolve().parents[1] / "assets" / "g1_dex3"
SIDES = ("left", "right")
FINGERS = (
  "thumb_0",
  "thumb_1",
  "thumb_2",
  "middle_0",
  "middle_1",
  "index_0",
  "index_1",
)
RADIUS_PERCENTILE = 95.0  # capsule radius covers this share of the mesh's vertices


def _body_frame_verts(model: mujoco.MjModel, geom: int) -> np.ndarray:
  mesh = model.geom_dataid[geom]
  adr, num = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
  verts = model.mesh_vert[adr : adr + num].astype(np.float64)
  rot = np.zeros(9)
  mujoco.mju_quat2Mat(rot, model.geom_quat[geom])
  return verts @ rot.reshape(3, 3).T + model.geom_pos[geom]


# As mjlab's G1 ``collision`` class: group 3, hidden by the viewers by default.
_COLLISION_STYLE = {"group": 3, "rgba": (0.2, 0.6, 0.2, 0.3)}


def _collision_mesh_geom(model: mujoco.MjModel, body: str, mesh: str) -> int:
  """The geom of ``body`` that renders ``mesh``, a colliding one if there is one
  (thumb_1 collides through a box in the source; its visual mesh is fitted)."""
  bid, mid = model.body(body).id, model.mesh(mesh).id
  geoms = [
    g for g in range(model.ngeom)
    if model.geom_bodyid[g] == bid and model.geom_dataid[g] == mid
    and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
  ]  # fmt: skip
  return max(geoms, key=lambda g: model.geom_contype[g])


def _fit_capsule(verts: np.ndarray) -> tuple[np.ndarray, float]:
  """``fromto`` (6,) and radius of a capsule around ``verts``."""
  center = verts.mean(0)
  axis = np.linalg.svd(verts - center, full_matrices=False)[2][0]
  t = (verts - center) @ axis
  perp = np.linalg.norm((verts - center) - t[:, None] * axis, axis=1)
  radius = float(np.percentile(perp, RADIUS_PERCENTILE))
  lo, hi = t.min() + radius, t.max() - radius
  if hi < lo:
    lo = hi = 0.5 * (t.min() + t.max())
  return np.concatenate([center + lo * axis, center + hi * axis]), radius


def main(
  source: Path = Path("/hfm/data/simple/robots/g1_sonic/g1_29dof_with_hand.xml"),
) -> None:
  src_spec = mujoco.MjSpec.from_file(str(source))
  model = src_spec.compile()
  mesh_dir = source.parent / src_spec.meshdir

  frag = mujoco.MjSpec()
  frag.modelname = "g1_dex3_hands"
  frag.compiler.degree = False
  frag.meshdir = "meshes"
  frag.add_material(name="dex3_silver", rgba=[0.7, 0.7, 0.7, 1])
  (OUT_DIR / "meshes").mkdir(parents=True, exist_ok=True)

  def add_mesh(name: str) -> None:
    file = Path(src_spec.mesh(name).file).name
    shutil.copy2(mesh_dir / file, OUT_DIR / "meshes" / file)
    frag.add_mesh(name=name, file=file)

  def add_geoms(dst: mujoco.MjsBody, link: str, mesh: str, pos, quat) -> None:
    add_mesh(mesh)
    dst.add_geom(
      type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, pos=pos, quat=quat, group=2,
      contype=0, conaffinity=0, density=0, material="dex3_silver",
    )  # fmt: skip
    src_body = link.replace("_hand_palm_link", "_wrist_yaw_link")
    g = _collision_mesh_geom(model, src_body, mesh)
    verts = _body_frame_verts(model, g) - np.asarray(dst_offset[link])
    name = f"{link.removesuffix('_link')}_collision"
    if link.endswith("palm_link"):
      lo, hi = verts.min(0), verts.max(0)
      dst.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(lo + hi) / 2,
        size=(hi - lo) / 2,
        density=0,
        **_COLLISION_STYLE,
      )
    else:
      fromto, radius = _fit_capsule(verts)
      if np.linalg.norm(fromto[3:] - fromto[:3]) < 1e-3:  # stubby link: a sphere
        dst.add_geom(
          name=name,
          type=mujoco.mjtGeom.mjGEOM_SPHERE,
          pos=fromto[:3],
          size=[radius, 0, 0],
          density=0,
          **_COLLISION_STYLE,
        )
      else:
        dst.add_geom(
          name=name,
          type=mujoco.mjtGeom.mjGEOM_CAPSULE,
          fromto=fromto,
          size=[radius, 0, 0],
          density=0,
          **_COLLISION_STYLE,
        )
    print(f"  {name}: {'box' if link.endswith('palm_link') else f'r={radius:.4f}'}")

  for side in SIDES:
    wrist = f"{side}_wrist_yaw_link"
    palm_mesh = f"{side}_hand_palm_link"
    # The authored palm geom pose (compiled geom poses are in the mesh's own frame).
    palm_spec = next(
      g for g in src_spec.body(wrist).geoms if g.meshname == palm_mesh and g.contype
    )
    palm_pos = np.array(palm_spec.pos)
    dst_offset = {f"{side}_hand_palm_link": palm_pos}

    palm = frag.worldbody.add_body(name=f"{side}_hand_palm_link", pos=palm_pos)
    palm.explicitinertial = True
    palm.mass = (
      0.0  # the source lumps the palm into the wrist inertial (see robots/g1_dex3.py)
    )
    add_geoms(palm, f"{side}_hand_palm_link", palm_mesh, [0, 0, 0], palm_spec.quat)
    palm.add_site(
      name=f"{side}_palm", pos=[0.08 - palm_pos[0], -palm_pos[1], 0], size=[0.01, 0, 0]
    )

    parents = {f"{side}_hand_palm_link": palm}
    for finger in FINGERS:
      name = f"{side}_hand_{finger}_link"
      src = src_spec.body(name)
      parent_name = src.parent.name
      parent_name = f"{side}_hand_palm_link" if parent_name == wrist else parent_name
      pos = np.array(src.pos) - (palm_pos if src.parent.name == wrist else 0)
      body = parents[parent_name].add_body(name=name, pos=pos, quat=src.quat)
      body.explicitinertial = True
      body.mass, body.ipos, body.iquat = src.mass, src.ipos, src.iquat
      body.inertia = src.inertia
      j = src.joints[0]
      body.add_joint(
        name=j.name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=j.axis, range=j.range,
        damping=0.05, frictionloss=0.1,
      )  # fmt: skip
      dst_offset[name] = np.zeros(3)
      add_geoms(body, name, name, [0, 0, 0], [1, 0, 0, 0])
      parents[name] = body

  frag.meshdir = str(OUT_DIR / "meshes")  # absolute while compiling here
  frag.compile()
  xml = frag.to_xml().replace(f'meshdir="{frag.meshdir}/"', 'meshdir="meshes/"')
  xml = xml.replace(f'meshdir="{frag.meshdir}"', 'meshdir="meshes"')
  header = (
    "<!-- Generated by src/supermimic/scripts/build_g1_dex3_hands.py from\n"
    f"     {source.name} (SIMPLE's G1 + Dex3 model). Do not edit by hand. -->\n"
  )
  (OUT_DIR / "dex3_hands.xml").write_text(header + xml)
  out = OUT_DIR / "dex3_hands.xml"
  mujoco.MjSpec.from_file(str(out)).compile()  # the written file loads on its own
  print(f"wrote {out}")


if __name__ == "__main__":
  tyro.cli(main)
