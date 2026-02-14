"""Inference runner for LongSpec evaluation benchmarks.

Dispatches to the appropriate generation method (vanilla, sequential,
tree, or MagicDec) and collects per-sample and aggregate metrics.
"""

import logging
import time
from typing import Any, Dict, List, Tuple

import torch

logger = logging.getLogger(__name__)


class EvaluationMetrics:
    """Accumulator for evaluation metrics across samples."""

    def __init__(self) -> None:
        self.total_accepted: int = 0
        self.total_verification_rounds: int = 0
        self.total_time: float = 0.0
        self.num_samples: int = 0
        self.per_sample_results: List[Dict[str, Any]] = []

    def add_vanilla_result(
        self, num_tokens: int, elapsed_time: float, decoded_text: str = ""
    ) -> None:
        """Record a vanilla generation result."""
        self.total_accepted += num_tokens
        self.total_time += elapsed_time
        self.num_samples += 1
        self.per_sample_results.append({
            "tokens": num_tokens,
            "time": elapsed_time,
            "throughput": num_tokens / elapsed_time if elapsed_time > 0 else 0,
            "decoded": decoded_text,
        })

    def add_speculative_result(
        self,
        accepted: int,
        verification_rounds: int,
        elapsed_time: float,
        decoded_text: str = "",
    ) -> None:
        """Record a speculative decoding result (seq or tree)."""
        self.total_accepted += accepted
        self.total_verification_rounds += verification_rounds
        self.total_time += elapsed_time
        self.num_samples += 1
        total_tokens = accepted + verification_rounds
        self.per_sample_results.append({
            "accepted": accepted,
            "rounds": verification_rounds,
            "total_tokens": total_tokens,
            "time": elapsed_time,
            "throughput": total_tokens / elapsed_time if elapsed_time > 0 else 0,
            "acceptance_rate": (accepted + verification_rounds) / verification_rounds
            if verification_rounds > 0
            else 0,
            "decoded": decoded_text,
        })

    @property
    def throughput(self) -> float:
        """Overall tokens per second."""
        total_tokens = self.total_accepted + self.total_verification_rounds
        return total_tokens / self.total_time if self.total_time > 0 else 0

    @property
    def acceptance_rate(self) -> float:
        """Overall acceptance rate for speculative methods."""
        if self.total_verification_rounds == 0:
            return 0
        return (
            (self.total_accepted + self.total_verification_rounds)
            / self.total_verification_rounds
        )

    def summary(self) -> str:
        """Format a summary of the evaluation metrics."""
        total_tokens = self.total_accepted + self.total_verification_rounds
        lines = [
            f"Samples evaluated: {self.num_samples}",
            f"Total tokens: {total_tokens}",
            f"Total time: {self.total_time:.2f}s",
            f"Throughput: {self.throughput:.2f} tok/s",
        ]
        if self.total_verification_rounds > 0:
            lines.append(f"Acceptance rate: {self.acceptance_rate:.2f}x")
        return "\n".join(lines)


def run_vanilla_evaluation(
    model: Any,
    meta_prompts: List[Dict[str, Any]],
    tokenizer: Any,
    max_gen_len: int = 1024,
    verbose: bool = True,
) -> EvaluationMetrics:
    """Run vanilla (autoregressive) generation on all prompts.

    Args:
        model: LlamaGlide or Qwen2Glide model instance.
        meta_prompts: List of tokenized prompt dicts.
        tokenizer: HuggingFace tokenizer for decoding.
        max_gen_len: Maximum number of tokens to generate.
        verbose: Whether to print per-sample outputs.

    Returns:
        EvaluationMetrics with results from all samples.
    """
    metrics = EvaluationMetrics()

    with torch.inference_mode():
        for i, meta_prompt in enumerate(meta_prompts):
            output_ids, num, elapsed_time = model.vanilla_generate(
                meta_prompt["input_ids"],
                prompt_length=meta_prompt["length"],
                max_gen_len=max_gen_len,
            )
            decoded = tokenizer.decode(output_ids[0])
            metrics.add_vanilla_result(num, elapsed_time, decoded)

            if verbose:
                logger.info(
                    "Sample %d/%d: %d tokens, %.2f s, %.2f tok/s",
                    i + 1, len(meta_prompts), num, elapsed_time,
                    num / elapsed_time if elapsed_time > 0 else 0,
                )

    return metrics


def run_sequential_evaluation(
    model: Any,
    meta_prompts: List[Dict[str, Any]],
    tokenizer: Any,
    max_gen_len: int = 1024,
    gamma: int = 4,
    temperature: float = 0.0,
    verbose: bool = True,
) -> EvaluationMetrics:
    """Run sequential speculative decoding on all prompts.

    Args:
        model: LlamaGlide or Qwen2Glide model instance.
        meta_prompts: List of tokenized prompt dicts.
        tokenizer: HuggingFace tokenizer for decoding.
        max_gen_len: Maximum number of tokens to generate.
        gamma: Draft sequence length for speculation.
        temperature: Sampling temperature (0.0 for greedy).
        verbose: Whether to print per-sample outputs.

    Returns:
        EvaluationMetrics with results from all samples.
    """
    metrics = EvaluationMetrics()

    with torch.inference_mode():
        for i, meta_prompt in enumerate(meta_prompts):
            output_ids, count, num, elapsed_time, spec_mask = model.spec_generate(
                meta_prompt["input_ids"],
                prompt_length=meta_prompt["length"],
                max_gen_len=max_gen_len,
                gamma=gamma,
                temperature=temperature,
            )
            decoded = tokenizer.decode(output_ids[0])
            metrics.add_speculative_result(count, num, elapsed_time, decoded)

            if verbose:
                logger.info(
                    "Sample %d/%d: accepted=%d, rounds=%d, %.2f s, %.2f tok/s",
                    i + 1, len(meta_prompts), count, num, elapsed_time,
                    (count + num) / elapsed_time if elapsed_time > 0 else 0,
                )

    return metrics


def run_tree_evaluation(
    model: Any,
    meta_prompts: List[Dict[str, Any]],
    tokenizer: Any,
    max_gen_len: int = 1024,
    tree_shape: List[int] = None,
    temperature: float = 0.0,
    verbose: bool = True,
) -> EvaluationMetrics:
    """Run tree speculative decoding on all prompts.

    Includes a warm-up pass on the first sample to compile Triton kernels
    and initialize CUDA state before the timed evaluation run.

    Args:
        model: LlamaGlide or Qwen2Glide model instance.
        meta_prompts: List of tokenized prompt dicts.
        tokenizer: HuggingFace tokenizer for decoding.
        max_gen_len: Maximum number of tokens to generate.
        tree_shape: List of branching factors per tree level.
        temperature: Sampling temperature (0.0 for greedy).
        verbose: Whether to print per-sample outputs.

    Returns:
        EvaluationMetrics with results from all samples.
    """
    if tree_shape is None:
        tree_shape = [4, 16, 16, 16, 16]

    metrics = EvaluationMetrics()

    with torch.inference_mode():
        # Warm-up pass to compile Triton kernels
        logger.info("Running warm-up pass...")
        model.tree_spec_generate(
            meta_prompts[0]["input_ids"],
            prompt_length=meta_prompts[0]["length"],
            max_gen_len=max_gen_len,
            tree_shape=tree_shape,
            temperature=temperature,
        )
        logger.info("Warm-up complete. Starting timed evaluation.")

        # Timed evaluation
        for i, meta_prompt in enumerate(meta_prompts):
            output_ids, count, num, elapsed_time, spec_mask = model.tree_spec_generate(
                meta_prompt["input_ids"],
                prompt_length=meta_prompt["length"],
                max_gen_len=max_gen_len,
                tree_shape=tree_shape,
                temperature=temperature,
            )
            decoded = tokenizer.decode(output_ids[0])
            metrics.add_speculative_result(count, num, elapsed_time, decoded)

            if verbose:
                logger.info(
                    "Sample %d/%d: accepted=%d, rounds=%d, %.2f s, %.2f tok/s",
                    i + 1, len(meta_prompts), count, num, elapsed_time,
                    (count + num) / elapsed_time if elapsed_time > 0 else 0,
                )

    return metrics


def run_magicdec_evaluation(
    model: Any,
    meta_prompts: List[Dict[str, Any]],
    tokenizer: Any,
    max_gen_len: int = 1024,
    gamma: int = 4,
    temperature: float = 0.0,
    verbose: bool = True,
) -> EvaluationMetrics:
    """Run MagicDec speculative decoding on all prompts.

    Args:
        model: LlamaGlide model instance (MagicDec is Llama-only).
        meta_prompts: List of tokenized prompt dicts.
        tokenizer: HuggingFace tokenizer for decoding.
        max_gen_len: Maximum number of tokens to generate.
        gamma: Draft sequence length.
        temperature: Sampling temperature (0.0 for greedy).
        verbose: Whether to print per-sample outputs.

    Returns:
        EvaluationMetrics with results from all samples.
    """
    metrics = EvaluationMetrics()

    with torch.inference_mode():
        for i, meta_prompt in enumerate(meta_prompts):
            output_ids, count, num, elapsed_time, spec_mask = model.magicdec_generate(
                meta_prompt["input_ids"],
                prompt_length=meta_prompt["length"],
                max_gen_len=max_gen_len,
                gamma=gamma,
                temperature=temperature,
            )
            decoded = tokenizer.decode(output_ids[0])
            metrics.add_speculative_result(count, num, elapsed_time, decoded)

            if verbose:
                logger.info(
                    "Sample %d/%d: accepted=%d, rounds=%d, %.2f s, %.2f tok/s",
                    i + 1, len(meta_prompts), count, num, elapsed_time,
                    (count + num) / elapsed_time if elapsed_time > 0 else 0,
                )

    return metrics
