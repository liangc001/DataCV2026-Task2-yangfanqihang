from __future__ import annotations

import argparse

from .io_utils import load_mcq_data
from .runner import evaluate_mcq

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MCQ for competition - generates TXT file with index and answer columns"
    )
    parser.add_argument("--mcq-data", required=True, help="Path to MCQ JSON file")
    parser.add_argument("--image-dirs", nargs="+", required=True, help="Directories to search for images")
    parser.add_argument("--output", required=True, help="Path to save results TXT file (index answer)")
    parser.add_argument(
        "--config",
        default="vlm_config.json",
        help="Path to VLM config JSON (default: vlm_config.json)",
    )
    parser.add_argument("--random", action="store_true", help="Use random predictions instead of a model")
    parser.add_argument(
        "--max-index",
        type=int,
        default=None,
        help="If set, only evaluate samples with image_index <= max_index (useful for partial debugging runs).",
    )

    args = parser.parse_args()

    mcq_data = load_mcq_data(args.mcq_data)
    evaluate_mcq(
        mcq_data=mcq_data,
        image_dirs=args.image_dirs,
        output_path=args.output,
        use_random=args.random,
        config_path=args.config,
        max_index=args.max_index,
    )

    print(f"Results saved to: {args.output}")
