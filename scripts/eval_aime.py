#!/usr/bin/env python3
"""Evaluate LongSpec speculative decoding on AIME math reasoning tasks.

Runs inference on the AI-MO/aimo-validation-aime dataset using QwQ-32B-Preview
with the GLIDE draft model, and reports throughput and acceptance rate metrics.

Usage:
    python scripts/eval_aime.py --method tree --max_gen_len 20000
    python scripts/eval_aime.py --method seq --gamma 4 --id_min 60 --id_max 89
    python scripts/eval_aime.py --help
"""

import argparse
import logging
import os
import sys

# Allow running from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_name", default="qwq", type=str,
        choices=["qwq"],
        help="Model to evaluate (default: qwq)",
    )
    parser.add_argument(
        "--method", default="tree", type=str,
        choices=["vanilla", "seq", "tree"],
        help="Inference method (default: tree)",
    )
    parser.add_argument(
        "--id_min", default=60, type=int,
        help="Minimum AIME problem ID (default: 60, AIME 2024 starts at 60)",
    )
    parser.add_argument(
        "--id_max", default=60, type=int,
        help="Maximum AIME problem ID (default: 60)",
    )
    parser.add_argument(
        "--max_gen_len", default=200, type=int,
        help="Maximum tokens to generate (default: 200, use 20000 for full CoT)",
    )
    parser.add_argument(
        "--temperature", default=0.0, type=float,
        help="Sampling temperature, 0.0 for greedy (default: 0.0)",
    )
    parser.add_argument(
        "--gamma", default=4, type=int,
        help="Draft sequence length for sequential speculation (default: 4)",
    )
    parser.add_argument(
        "--tree_shape", nargs="+", type=int, default=[4, 16, 16, 16, 16],
        help="Tree branching factors (default: 4 16 16 16 16)",
    )
    parser.add_argument(
        "--output_dir", default="./results", type=str,
        help="Directory for output logs (default: ./results)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch

    torch.set_printoptions(threshold=200)

    from src.data.loader import load_aime_data
    from src.data.model_registry import get_model_config
    from src.inference.model_loader import load_model_and_tokenizer
    from src.inference.runner import (
        run_sequential_evaluation,
        run_tree_evaluation,
        run_vanilla_evaluation,
    )

    # Load model
    model, tokenizer, context_length = load_model_and_tokenizer(args.model_name)
    model_config = get_model_config(args.model_name)

    # Load data
    logger.info("Loading AIME problems with IDs in [%d, %d]", args.id_min, args.id_max)
    meta_prompts = load_aime_data(
        tokenizer=tokenizer,
        id_min=args.id_min,
        id_max=args.id_max,
    )

    if not meta_prompts:
        logger.error("No AIME problems found in the specified ID range.")
        sys.exit(1)

    logger.info("Evaluating %d prompts with method=%s", len(meta_prompts), args.method)

    # Run evaluation
    if args.method == "vanilla":
        metrics = run_vanilla_evaluation(
            model, meta_prompts, tokenizer, max_gen_len=args.max_gen_len,
        )
    elif args.method == "seq":
        metrics = run_sequential_evaluation(
            model, meta_prompts, tokenizer,
            max_gen_len=args.max_gen_len, gamma=args.gamma,
            temperature=args.temperature,
        )
    elif args.method == "tree":
        metrics = run_tree_evaluation(
            model, meta_prompts, tokenizer,
            max_gen_len=args.max_gen_len, tree_shape=args.tree_shape,
            temperature=args.temperature,
        )

    # Print results
    print("\n" + "=" * 60)
    print("AIME Evaluation Results")
    print(f"Model: {model_config.target}")
    print(f"Draft: {model_config.draft}")
    print(f"Method: {args.method}")
    print(f"Problem IDs: {args.id_min}~{args.id_max}")
    if args.method == "tree":
        print(f"Tree shape: {args.tree_shape}")
    elif args.method == "seq":
        print(f"Gamma: {args.gamma}")
    print("-" * 60)
    print(metrics.summary())
    print("=" * 60)

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, "output_aime.txt")
    with open(log_file, "a") as f:
        f.write(f"{model_config.draft} {args.id_min}~{args.id_max}\n")
        f.write(f"{args.method} ")
        if args.method == "tree":
            f.write(f"tree shape={args.tree_shape}\n")
        elif args.method == "seq":
            f.write(f"gamma={args.gamma}\n")
        else:
            f.write("\n")
        total_tokens = metrics.total_accepted + metrics.total_verification_rounds
        f.write(
            f"{args.model_name} {args.method} {args.temperature} "
            f"{metrics.total_accepted} {metrics.total_verification_rounds} "
            f"{metrics.acceptance_rate:.4f}\n"
        )
        f.write(
            f"{args.model_name} {args.method} {args.temperature} "
            f"{metrics.total_time:.4f} {metrics.throughput:.4f}\n"
        )

    logger.info("Results saved to %s", log_file)


if __name__ == "__main__":
    main()
