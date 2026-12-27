"""Select Qwen3 experts from your own calibration and optionally export a checkpoint."""

import argparse
from pathlib import Path

from shed import Statistics, preferences, score, select
from shed.core import mask_hash
from shed.models import budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, required=True, help="Output of shed collect")
    parser.add_argument("--ratio", type=float, choices=(0.5, 0.625), default=0.5)
    parser.add_argument("--model", type=Path, help="Local Qwen3-30B-A3B-Instruct-2507 directory")
    parser.add_argument("--output", type=Path, help="New directory for the compact checkpoint")
    args = parser.parse_args()
    if (args.model is None) != (args.output is None):
        parser.error("Supply --model and --output together")

    stats = Statistics.load(args.stats, family="qwen3")
    fractions = preferences(stats)["all"]
    print(f"QA preference {fractions['qa']:.1%}, procedural preference {fractions['proc']:.1%}")
    scores, _ = score(stats)
    mask = select(scores, budget("qwen3", args.ratio))
    print(f"Keeping {len(mask[0])} experts in each of {len(mask)} layers")
    print("Mask SHA-256", mask_hash(mask))

    if args.model is not None:
        from shed.pruning.export import export_checkpoint

        receipt = export_checkpoint(args.model, args.output, "qwen3", mask)
        print(f"Verified {receipt['tensors']} tensors in {args.output}")


if __name__ == "__main__":
    main()
