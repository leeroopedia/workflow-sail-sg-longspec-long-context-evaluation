"""Custom Triton kernels for tree-structured attention."""

from src.kernels.triton_tree_attn import attention

__all__ = ["attention"]
