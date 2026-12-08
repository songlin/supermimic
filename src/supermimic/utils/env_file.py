"""Load local settings (e.g. W&B credentials) from a gitignored .env file."""

from __future__ import annotations

import os
from pathlib import Path


def load_env_file(path: str | Path = ".env") -> None:
  """Set KEY=VALUE lines from `path` into os.environ, without overriding.

  Variables already set in the shell win, so a one-off `WANDB_PROJECT=x uv run
  ...` still works. A missing file is not an error.
  """
  path = Path(path)
  if not path.is_file():
    return
  for line in path.read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
      continue
    key, value = line.removeprefix("export ").split("=", 1)
    os.environ.setdefault(key.strip(), value.strip().strip("'\""))
