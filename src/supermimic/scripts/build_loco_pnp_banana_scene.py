"""Extract the contact chain of SIMPLE's banana pick-and-place scene into
``assets/loco_pnp_banana``.

Writes ``table.xml``, ``basket.xml`` and ``banana.xml``, one body each in its own
frame, the visual meshes they use, and ``layout.json`` with each body's world pose
in ``scene.xml`` (the recorded layout of episode 14, which the script checks).
``supermimic.scenes.loco_pnp_banana`` turns them into mjlab entities.

- ``table``: fixed. Only the top box collides, as in SIMPLE's
  ``scene_dr.table_surface``; the legs are left out.
- ``basket`` and ``banana``: free bodies. The basket is welded in ``scene.xml``
  but moves in the teleop data, so it gets a free joint here.
- Collision geoms keep the scene's shapes, declared masses and contact settings.
  Visual meshes are ``group=2``, non-colliding and ``density=0``.
- Collision bits (``CONTACT_BITS``) keep the basket's 32 wall boxes off the
  table: the basket rests on its base plate. The walls still touch the robot
  (bit 1) and the banana. Without this, the walls add ~130 contacts per world.

  uv run src/supermimic/scripts/build_loco_pnp_banana_scene.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
import tyro

OUT_DIR = Path(__file__).resolve().parents[1] / "assets" / "loco_pnp_banana"
SCENE = Path("/hfm/data/simple/rsi/real2sim/loco_pnp_banana/scene/scene.xml")
EPISODES = Path(
  "/hfm/data/simple/rsi/teleop_wbc/G1WholebodyLocoPnpBananaSonic-v0/meta/episodes.jsonl"
)
# Output name -> (scene body, free joint, collision geoms kept or None for all,
# key in the episode's dr_state_dict["spatial"]).
BODIES = {
  "table": ("table_01", False, ("table_01_0",), None),
  "basket": ("basket_01", True, None, "container_basket_01"),
  "banana": ("banana_01", True, None, "banana_01"),
}
LAYOUT_TOL = 1e-4
# (contype, conaffinity) per collision geom kind. Two geoms collide when
# ``ct_a & ca_b or ct_b & ca_a``; the robot and the ground plane are (1, 1).
# table (2, 1): robot, banana, basket base. Basket walls (4, 1): robot, banana.
# Basket base and banana (1, 7): everything.
CONTACT_BITS = {
  "table": (2, 1),
  "basket_wall": (4, 1),
  "default": (1, 7),
}


def _check_layout(layout: dict, episode: int) -> None:
  lines = EPISODES.read_text().splitlines()
  meta = json.loads(lines[episode])
  config = meta["environment_config"]
  config = json.loads(config) if isinstance(config, str) else config
  spatial = config["dr_state_dict"]["spatial"]
  for name, (_, _, _, key) in BODIES.items():
    if key is None:
      continue
    want_pos = np.asarray(spatial[key]["position"])
    want_quat = np.asarray(spatial[key]["quaternion"])
    pos, quat = np.asarray(layout[name]["pos"]), np.asarray(layout[name]["quat"])
    err = max(np.abs(pos - want_pos).max(), 1 - abs(float(quat @ want_quat)))
    if err > LAYOUT_TOL:
      raise ValueError(
        f"{name}: scene.xml pose differs from episode {episode}'s layout by {err}"
      )


def main(scene: Path = SCENE, episode: int = 14) -> None:
  """Write the table, basket and banana of ``scene`` and check the layout against
  ``episode`` of the teleop dataset."""
  src = mujoco.MjSpec.from_file(str(scene))
  mesh_dir = OUT_DIR / "meshes"
  shutil.rmtree(OUT_DIR, ignore_errors=True)
  mesh_dir.mkdir(parents=True)
  layout: dict[str, dict[str, list[float]]] = {}

  for name, (body_name, free, keep, _) in BODIES.items():
    body = src.body(body_name)
    layout[name] = {"pos": list(body.pos), "quat": list(body.quat)}

    out = mujoco.MjSpec()
    out.modelname = name
    out.meshdir = str(mesh_dir)  # absolute while compiling here
    dst = out.worldbody.add_body(name=name)
    if free:
      dst.add_freejoint(name=f"{name}_freejoint")
    for g in body.geoms:
      if g.contype or g.conaffinity:
        if keep is not None and g.name not in keep:
          continue
        mesh = ""
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
          mesh = _copy_mesh(src, out, g.meshname, mesh_dir)
        kind = "default"
        if name == "table":
          kind = "table"
        elif name == "basket" and g.type == mujoco.mjtGeom.mjGEOM_BOX:
          kind = "basket_wall"
        contype, conaffinity = CONTACT_BITS[kind]
        dst.add_geom(
          name=f"{name}_collision_{len(dst.geoms)}",
          type=g.type, size=g.size, pos=g.pos, quat=g.quat, meshname=mesh,
          mass=g.mass, contype=contype, conaffinity=conaffinity, condim=g.condim,
          friction=g.friction, solref=g.solref, solimp=g.solimp, group=3,
          rgba=(0.5, 0.5, 0.5, 0.0),
        )  # fmt: skip
      else:
        mesh = _copy_mesh(src, out, g.meshname, mesh_dir)
        dst.add_geom(
          name=f"{name}_visual_{len(dst.geoms)}",
          type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, pos=g.pos, quat=g.quat,
          contype=0, conaffinity=0, density=0, group=2, rgba=g.rgba,
        )  # fmt: skip

    model = out.compile()
    xml = out.to_xml().replace(f'meshdir="{mesh_dir}/"', 'meshdir="meshes/"')
    xml = xml.replace(f'meshdir="{mesh_dir}"', 'meshdir="meshes"')
    header = (
      "<!-- Generated by src/supermimic/scripts/build_loco_pnp_banana_scene.py from\n"
      f"     {scene} ({body_name}). Do not edit by hand. -->\n"
    )
    path = OUT_DIR / f"{name}.xml"
    path.write_text(header + xml)
    mujoco.MjSpec.from_file(str(path)).compile()  # the written file loads on its own
    print(f"wrote {path}: mass {model.body_mass[1]:.4f} kg, {model.ngeom} geoms")

_check_layout(layout, episode)
  (OUT_DIR / "layout.json").write_text(json.dumps(layout, indent=2) + "\n")
  print(f"wrote {OUT_DIR / 'layout.json'} (matches episode {episode})")


def _copy_mesh(
  src: mujoco.MjSpec, out: mujoco.MjSpec, mesh_name: str, mesh_dir: Path
) -> str:
  """Copy the source mesh's file next to the output; return its name in ``out``."""
  if out.mesh(mesh_name) is not None:
    return mesh_name
  src_mesh = src.mesh(mesh_name)
  file = (Path(src.modelfiledir) / src.meshdir / src_mesh.file).resolve()
  if not file.exists():
    file = (SCENE.parent / src_mesh.file).resolve()
  shutil.copy2(file, mesh_dir / file.name)
  out.add_mesh(name=mesh_name, file=file.name, scale=src_mesh.scale)
  return mesh_name


if __name__ == "__main__":
  tyro.cli(main)
