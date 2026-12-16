"""Build the offline image buffer of the residual RLPD agent (successes, drops and failures).

python3 tools/build_residual_buffer.py --dataset experiments/data/imitation_datasets/corrected \
    --checkpoint <diffusion run>/checkpoints/<step>/pretrained_model \
    --rlpd-buffer experiments/data/rlpd/corrected.npz \
    --failures experiments/data/review/failures/manual --out experiments/data/rlpd/residual.npz
Add --max-episodes 3 for a smoke subset.

Replays, under the training failure rules and with raw 256 px frames of the three cameras, every
episode of the state-only RLPD buffer (its source folders come from the buffer's JSON report) and
the review failures recorded with a human takeover (a success among them is left out). Stores per
policy step: privileged state, frozen-base features, base action, the stored absolute hand goal,
sparse reward, terminal flag (success or a failure rule ended the episode), truncation flag (the
stored data or the time limit ended it), outcome, source and actor. Then runs the checks (replay vs
stored states, online path vs offline path features, worker replay vs offline frames) and writes
them with the counts per source and outcome and the reach statistics to the JSON manifest.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from adamu_pnp.data.collection import read_shard
from adamu_pnp.imitation.scene import read_eval_task, split_scene
from adamu_pnp.imitation.sim_workers import make_eval_env
from adamu_pnp.rlpd.offline import parse_sources
from adamu_pnp.rlpd.residual_agent import ResidualSpec
from adamu_pnp.rlpd.residual_base import FrozenBase
from adamu_pnp.rlpd.residual_offline import (
    build_residual_offline,
    replay_demo,
    verify_online_equals_offline,
    verify_worker_replay,
    write_manifest,
)
from adamu_pnp.rlpd.residual_workers import ResidualEnvWorkers, task_with_overrides

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "train_residual_rlpd.yaml"
CHECK_SEED = 100_000
CHECK_STEPS = 40


def main() -> None:
    """Parse the CLI, build the buffer, run the checks, write the npz and the manifest."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="output .npz")
    parser.add_argument("--dataset", type=Path, required=True, help="IL dataset of the base policy")
    parser.add_argument("--checkpoint", type=Path, required=True, help="base pretrained_model dir")
    parser.add_argument(
        "--rlpd-buffer", type=Path, required=True, help="tools/build_rlpd_buffer.py npz"
    )
    parser.add_argument("--failures", type=Path, required=True, help="review folder of failures")
    parser.add_argument("--exclude-seed", type=int, action="append", default=[], help="repeatable")
    parser.add_argument("--max-episodes", type=int, default=None, help="kept episodes (smoke)")
    args = parser.parse_args()
    assert not args.out.exists(), f"{args.out} exists: this tool never overwrites a buffer"
    rules = OmegaConf.to_container(OmegaConf.load(CONFIG).rules, resolve=True)
    task = task_with_overrides(
        read_eval_task(args.dataset),
        {**rules["train"], "deterministic_render": float(rules["deterministic_render"])},
    )
    fields, scene = split_scene(task)
    keys = list(scene["camera_to_dataset_key"].values())
    base = FrozenBase(args.checkpoint, keys)
    report = json.loads(args.rlpd_buffer.with_suffix(".json").read_text())
    legacy_sources = parse_sources([f"{k}={v}" for k, v in report["source_dirs"].items()])
    manifest = build_residual_offline(
        base, args.rlpd_buffer, args.failures, task, legacy_sources, args.out,
        scene["randomization"], 256, np.array(ResidualSpec().scale, dtype=np.float32),
        rules["eval_original"], tuple(args.exclude_seed),
        args.max_episodes,
    )  # fmt: skip
    workers = ResidualEnvWorkers(1, scene["randomization"], keys, 256, task)

    try:
        manifest["checks"]["online_vs_offline_features"] = verify_online_equals_offline(
            base, workers, CHECK_SEED, CHECK_STEPS
        )
        shard = next(iter(legacy_sources.values()))[0]
        episode = read_shard(shard)[0][0]
        env = make_eval_env(
            scene["randomization"], list(scene["camera_to_dataset_key"]), 256, fields
        )
        replayed = replay_demo(env, episode, scene["camera_to_dataset_key"], keys)
        env.close()
        manifest["checks"]["worker_replay_vs_offline_frames"] = verify_worker_replay(
            workers, episode, replayed, CHECK_STEPS
        )
    finally:
        workers.close()

    manifest["base_checkpoint"] = str(args.checkpoint)
    manifest["legacy_buffer"] = str(args.rlpd_buffer)
    manifest["review_dir"] = str(args.failures)
    manifest["rules"] = rules
    write_manifest(manifest, args.out.with_suffix(".json"))
    print(f"wrote {args.out} and {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
