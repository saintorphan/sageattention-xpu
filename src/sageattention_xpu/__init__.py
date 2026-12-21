"""SageAttention-style INT8 attention for Intel GPUs.

The public entry point mirrors thu-ml SageAttention's `sageattn`, so callers can switch between them.
"""
from .core import sageattn, available_backends

__all__ = ["sageattn", "available_backends"]
__version__ = "0.0.1"
