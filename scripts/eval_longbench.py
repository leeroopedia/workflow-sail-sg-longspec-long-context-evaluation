#!/usr/bin/env python3
"""Evaluate LongSpec speculative decoding on LongBench tasks.

Runs inference on long-context NLP benchmarks (gov_report, qmsum, multi_news,
lcc, repobench-p) and reports throughput and acceptance rate metrics.

Usage:
    python scripts/eval_longbench.py --model_name vicuna7b --task gov_report --method tree
    python scripts/eval_longbench.py --model_name llama8b --task lcc --method seq --gamma 4
    python scripts/eval_longbench.py --help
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
        "--model_name", default="vicuna7b", type=str,
        choices=["vicuna7b", "vicuna13b", "longchat7b", "longchat13b", "llama8b"],
        help="Model to evaluate (default: vicuna7b)",
    )
    parser.add_argument(
        "--method", default="tree", type=str,
        choices=["vanilla", "vanilla_torch", "seq", "tree", "magicdec"],
        help="Inference method (default: tree)",
    )
    parser.add_argument(
        "--task", default="gov_report", type=str,
        choices=["gov_report", "qmsum", "multi_news", "lcc", "repobench-p"],
        help="LongBench task (default: gov_report)",
    )
    parser.add_argument(
        "--data_path_prefix", type=str, required=True,
        help="Directory containing {task}.jsonl files",
    )
    parser.add_argument(
        "--test_length", default=0, type=int,
        help="Number of test samples to evaluate (0 = all, default: 0)",
    )
    parser.add_argument(
        "--max_gen_len", default=1024, type=int,
        help="Maximum tokens to generate per sample (default: 1024)",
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

    from src.data.loader import load_longbench_data
    from src.data.model_registry import get_model_config
    from src.inference.model_loader import load_model_and_tokenizer
    from src.inference.runner import (
        run_magicdec_evaluation,
        run_sequential_evaluation,
        run_tree_evaluation,
        run_vanilla_evaluation,
    )

    # Load model
    model, tokenizer, context_length = load_model_and_tokenizer(args.model_name)
    model_config = get_model_config(args.model_name)

    # Load data
    logger.info("Loading %s data from %s", args.task, args.data_path_prefix)
    meta_prompts = load_longbench_data(
        data_path_prefix=args.data_path_prefix,
        task=args.task,
        tokenizer=tokenizer,
        context_length=context_length,
        test_length=args.test_length,
    )

    if not meta_prompts:
        logger.error("No valid prompts found. Check data path and task name.")
        sys.exit(1)

    logger.info("Evaluating %d prompts with method=%s", len(meta_prompts), args.method)

    # Run evaluation
    if args.method == "vanilla":
        metrics = run_vanilla_evaluation(
            model, meta_prompts, tokenizer, max_gen_len=args.max_gen_len,
        )
    elif args.method == "vanilla_torch":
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
    elif args.method == "magicdec":
        metrics = run_magicdec_evaluation(
            model, meta_prompts, tokenizer,
            max_gen_len=args.max_gen_len, gamma=args.gamma,
            temperature=args.temperature,
        )

    # Print results
    print("\n" + "=" * 60)
    print(f"LongBench Evaluation Results: {args.task}")
    print(f"Model: {model_config.target}")
    print(f"Draft: {model_config.draft}")
    print(f"Method: {args.method}")
    if args.method == "tree":
        print(f"Tree shape: {args.tree_shape}")
    elif args.method in ("seq", "magicdec"):
        print(f"Gamma: {args.gamma}")
    print("-" * 60)
    print(metrics.summary())
    print("=" * 60)

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, f"output_{args.task}.txt")
    with open(log_file, "a") as f:
        f.write(f"{model_config.draft}\n")
        f.write(f"{args.method} ")
        if args.method == "tree":
            f.write(f"tree shape={args.tree_shape}\n")
        elif args.method in ("seq", "magicdec"):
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
