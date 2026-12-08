"""Сброс памяти между фазами: PyTorch (MPS) и MLX делят одну унифицированную память."""

import gc
import sys


def free_torch() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def free_mlx() -> None:
    gc.collect()
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        mx.clear_cache()
