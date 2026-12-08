"""View mesh files (``.obj``, ``.stl``, ``.ply``, ...) in the browser with viser.

Works on a headless server: open the printed URL through VS Code's port
forwarding. Each mesh keeps its own frame, so meshes exported in a shared frame
show up in place relative to each other.

    python -m supermimic.scripts.view_mesh src/supermimic/assets/loco_pnp_banana/meshes/*.obj
"""

import argparse
import time
from pathlib import Path

import trimesh
import viser


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("meshes", nargs="+", type=Path, help="mesh files to show")
  parser.add_argument("--port", type=int, default=8080, help="first port to try")
  args = parser.parse_args()

  server = viser.ViserServer(port=args.port)
  for path in args.meshes:
    mesh = trimesh.load(path, force="mesh")
    server.scene.add_mesh_trimesh(name=f"/{path.stem}", mesh=mesh)
    print(f"{path}: {len(mesh.vertices)} verts, extents {mesh.extents.round(3)}")
  print(f"open http://localhost:{server.get_port()}", flush=True)

  while True:
    time.sleep(1.0)


if __name__ == "__main__":
  main()
