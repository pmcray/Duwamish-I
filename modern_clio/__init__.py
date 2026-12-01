"""modern_clio — Ab Initio 2026 High-Performance Cliodynamics Suite (CPU / GPU / Colab).

Provides vectorized NumPy + PyTorch (CUDA/MPS/CPU) implementations of:
  1. World3 (1972) — faithful 5-sector Meadows et al. model + batched Monte Carlo ensembles
  2. Deep-Time Cliodynamics (10000 BCE -> 10000 CE) — adaptive RK4 single trajectories,
     lockstep GPU-batched Monte Carlo singularity/colonization ensembles, and a 2D
     Milky Way disk galactic colonization wave simulator
  3. Side-by-side 1973 Duwamish-I (`UE-1000` `TF36` / `DYNAMO-X`) vs. 2026 IEEE-754
     (`float64` / `float32` / GPU) precision and performance comparator.
"""

from __future__ import annotations

from typing import Tuple

try:
    import torch  # type: ignore
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    HAS_TORCH = False


def select_backend(prefer_gpu: bool = True) -> Tuple[str, str]:
    """Return (backend_name, device_str): ('torch', 'cuda'|'mps'|'cpu') or ('numpy', 'cpu')."""
    if HAS_TORCH and torch is not None:
        if prefer_gpu and torch.cuda.is_available():
            return "torch", "cuda"
        if prefer_gpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "torch", "mps"
        return "torch", "cpu"
    return "numpy", "cpu"


__all__ = ["HAS_TORCH", "select_backend"]
