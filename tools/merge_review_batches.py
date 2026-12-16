"""Merge review batches into one folder and re-record them under one success rule.

python3 tools/merge_review_batches.py \
    --batch batch_1=experiments/data/review/diffusion_round1/manual \
    --batch batch_2=experiments/data/review/diffusion_round1b/manual \
    --out experiments/data/review/corrected

Every episode is replayed twice: under its stored rule (must be bit-exact) and under the target rule
(any resting pose, `--xy-tol-mm`), which gives the final shard, sidecar and success flags. The
per-episode table goes to `<out>/episodes.csv`. See `adamu_pnp.data.review_merge`.
"""

import argparse
from collections import Counter
from pathlib import Path

from adamu_pnp.data.review_merge import merge_review_batches


def main() -> None:
    """Parse the CLI, merge the batches and print the per-batch success counts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--batch", action="append", required=True, help="<tag>=<dir>, in order")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--xy-tol-mm", type=float, default=10.0)
    args = parser.parse_args()
    batches = {}

    for text in args.batch:
        tag, _, directory = text.partition("=")
        batches[tag] = Path(directory)

    rows = merge_review_batches(batches, args.out, args.xy_tol_mm, args.out / "episodes.csv")
    total, kept = (
        Counter(r["batch"] for r in rows),
        Counter(r["batch"] for r in rows if r["success_10mm"]),
    )

    for tag in batches:
        print(f"{tag}: {kept[tag]} / {total[tag]} succeed at {args.xy_tol_mm:g} mm")


if __name__ == "__main__":
    main()
