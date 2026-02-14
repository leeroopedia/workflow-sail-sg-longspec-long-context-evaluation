"""Model definitions for LongSpec GLIDE speculative decoding."""

from src.models.llama import LlamaForCausalLM
from src.models.llama_glide import LlamaGlide
from src.models.qwen2 import Qwen2ForCausalLM
from src.models.qwen2_glide import Qwen2Glide

__all__ = [
    "LlamaForCausalLM",
    "LlamaGlide",
    "Qwen2ForCausalLM",
    "Qwen2Glide",
]
