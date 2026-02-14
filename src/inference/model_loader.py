"""Model and tokenizer loading for LongSpec evaluation."""

import logging
from typing import Any, Tuple

import torch
from transformers import AutoConfig, AutoTokenizer

from src.data.model_registry import GENERATION_HEADROOM, ModelConfig, get_model_config

logger = logging.getLogger(__name__)


def load_model_and_tokenizer(
    model_name: str,
) -> Tuple[Any, AutoTokenizer, int]:
    """Load target+draft model pair and tokenizer for evaluation.

    Instantiates the appropriate GLIDE model class (LlamaGlide or Qwen2Glide)
    based on the model family, loads pretrained weights, and configures
    model-specific token IDs.

    Args:
        model_name: Short name from the model registry (e.g., "vicuna7b", "qwq").

    Returns:
        Tuple of (model, tokenizer, effective_context_length).
    """
    model_config: ModelConfig = get_model_config(model_name)

    logger.info("Loading model: %s", model_name)
    logger.info("  Target: %s", model_config.target)
    logger.info("  Draft:  %s", model_config.draft)
    logger.info("  Family: %s", model_config.family)

    config = AutoConfig.from_pretrained(model_config.target)
    tokenizer = AutoTokenizer.from_pretrained(model_config.target)

    effective_context_length = model_config.context_length - GENERATION_HEADROOM

    if model_config.family == "llama":
        from src.models.llama_glide import LlamaGlide

        if model_name == "llama8b":
            config.pad_token_id = 128001
            config.eos_token_id = 128009

        model = LlamaGlide(config, model_config.target, model_config.draft)

    elif model_config.family == "qwen2":
        from src.models.qwen2_glide import Qwen2Glide

        if model_name == "qwq":
            config.pad_token_id = 151643
            config.eos_token_id = 151645

        model = Qwen2Glide(config, model_config.target, model_config.draft)

    else:
        raise ValueError(f"Unknown model family: {model_config.family}")

    logger.info(
        "Model loaded. Effective context length: %d tokens", effective_context_length
    )

    return model, tokenizer, effective_context_length
