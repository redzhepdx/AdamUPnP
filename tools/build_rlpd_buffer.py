"""Build the RLPD offline buffer from raw shard folders (hand demos, review sessions, RL episodes).

python3 tools/build_rlpd_buffer.py --out experiments/data/rlpd/corrected.npz \
    --source manual=experiments/data/manual/batch_1 --source review=experiments/data/review/corrected
python3 tools/build_rlpd_buffer.py ... --max-shards 2 --out /tmp/subset.npz   # smoke subset

Every episode of every shard is kept, failures and re-grasps included. Each one is replayed from its
start snapshot in the target env (the task of configs/train_rlpd.yaml, plus any Hydra override given
after `--overrides`) to get observations, rewards, terminal and truncation flags under the target
reward. The npz has obs, actions, rewards, next_obs, terminals, truncations, episode_id,
step_in_episode, source_tag and source_names; the JSON report next to it has per-source counts,
success rates, replay deviations, task differences and the source folders.
"""

import argparse
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from adamu_pnp.paths import ROOT
from adamu_pnp.rlpd.offline import (
    build_offline_buffer,
    parse_sources,
    write_report,
)
from adamu_pnp.sim.randomization import Randomization
from adamu_pnp.sim.task import TaskConfig


def main() -> None:
    """Parse the CLI, replay the sources and write the npz and the JSON report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="output .npz")
    parser.add_argument(
        "--source", action="append", required=True, help="name=dir of shard_*.npz; repeatable"
    )
    parser.add_argument("--workers", type=int, default=2, help="replay processes, ~2 GB each")
    parser.add_argument("--max-shards", type=int, default=None, help="shards per source (smoke)")
    parser.add_argument(
        "--action-field", default="action", choices=("action", "command", "applied_action")
    )
    parser.add_argument("--check-fields-episodes", type=int, default=2)
    parser.add_argument("--overrides", nargs="*", default=[], help="Hydra overrides")
    args = parser.parse_args()
    config_dir = str(ROOT / "configs")

    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="train_rlpd", overrides=args.overrides)

    task = TaskConfig(**OmegaConf.to_container(cfg.task, resolve=True))
    randomization = Randomization(**OmegaConf.to_container(cfg.randomization, resolve=True))
    sources = parse_sources(args.source)

    report = build_offline_buffer(
        sources,
        task,
        randomization,
        args.out,
        args.workers,
        args.action_field,
        args.check_fields_episodes,
        args.max_shards,
    )
    report["source_dirs"] = {spec.split("=", 1)[0]: spec.split("=", 1)[1] for spec in args.source}
    write_report(report, args.out.with_suffix(".json"))
    print(f"wrote {args.out} and {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
