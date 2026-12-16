"""Where the repo keeps code, data, run outputs, models and logs.

Every Python default and every Hydra config (`configs/paths/default.yaml`) takes its locations from
here, so moving a directory is a one-line change in this file plus the matching line in the YAML.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = Path(os.environ.get("EXPERIMENTS_ROOT", ROOT / "experiments")).resolve()
MODELS = EXPERIMENTS / "models"
DATA = EXPERIMENTS / "data"
OUTPUTS = EXPERIMENTS / "outputs"
WANDB = EXPERIMENTS / "wandb"
REPORTS = EXPERIMENTS / "reports"
BACKUP = EXPERIMENTS / "backup"

# Hydra configs read the root from this variable; pinning it here keeps them absolute from any cwd.
os.environ.setdefault("EXPERIMENTS_ROOT", str(EXPERIMENTS))


def wandb_dir() -> str:
    """Directory to pass as `wandb.init(dir=...)`; W&B writes its run files to `<dir>/wandb` = WANDB.

    Also exports it as WANDB_DIR so child processes and Lightning's logger agree.
    """
    WANDB.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WANDB_DIR", str(WANDB.parent))

    return str(WANDB.parent)


def resolve_data_path(stored: str | Path) -> Path:
    """Absolute path of a location stored in a dataset file (`source_episodes.json` `raw_dir`).

    Two stored forms exist: relative to DATA (`raw_demos/x`, the current form) and relative to the
    repo root (`data/raw_demos/x` or `experiments/data/raw_demos/x`, older files). Absolute paths and paths that already exist from the working directory are
    returned unchanged.

    Args:
        stored: Path as written in the file.

    Returns:
        The first candidate that exists; the DATA form when none does.
    """
    path = Path(stored)

    if path.is_absolute():
        return path

    candidates = [DATA / path, ROOT / path, path.resolve()]

    if path.parts and path.parts[0] == "data":
        candidates.insert(1, DATA.joinpath(*path.parts[1:]))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return DATA / path


def data_relative(path: str | Path) -> str:
    """Form of `path` stored in dataset files: relative to DATA when it lies inside DATA.

    Args:
        path: Directory under DATA, given relative to the working directory or absolute.

    Returns:
        Path relative to DATA; the input unchanged (as text) when it is outside DATA.
    """
    resolved = Path(path).resolve()

    if resolved.is_relative_to(DATA):
        return str(resolved.relative_to(DATA))

    return str(path)
