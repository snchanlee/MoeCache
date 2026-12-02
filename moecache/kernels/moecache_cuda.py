"""Opt-in CUDA SiLU/product kernel for packed BF16 expert projections.

Set MOECACHE_CUDA_FAST=1 and call prepare() before calibration or benchmarking.
Compilation uses the local CUDA toolkit and PyTorch's extension cache.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch

_library = None
_failure = None
_backend = {"name": "torch_bf16_silu_product", "version": 1}


def enabled():
    """Whether the optional CUDA extension has been prepared."""
    return _library is not None


def backend_identity():
    """Return a stable identity for timing-table and result provenance."""
    return dict(_backend)


def prepare():
    """Build the requested extension, raising on compilation or loading failure.

    Disabled operation returns False. The function does no CUDA tensor work.
    Build before entering measured inference and keep the same setting during
    calibration and benchmarking.
    """
    global _library, _failure, _backend
    if enabled():
        return True
    if os.environ.get("MOECACHE_CUDA_FAST", "0") != "1":
        return False
    if _failure is not None:
        raise RuntimeError("MoeCache CUDA extension preparation previously failed") from _failure
    try:
        from torch.utils.cpp_extension import CUDA_HOME, load

        if CUDA_HOME is None or not (Path(CUDA_HOME) / "bin" / "nvcc").is_file():
            raise RuntimeError("MOECACHE_CUDA_FAST=1 requires a local CUDA toolkit with nvcc")
        source = Path(__file__).with_name("fused_gate_up.cu")
        digest = hashlib.sha256(source.read_bytes() + Path(__file__).read_bytes()).hexdigest()
        _library = load(
            name=f"moecache_fused_gate_up_{digest[:16]}",
            sources=[str(source)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
        _backend = {
            "name": "cuda_fused_bf16_silu_product",
            "version": 1,
            "implementation_sha256": digest,
            "compile_options": "O3",
            "rounding": "BF16_silu_intermediate_then_BF16_product",
        }
    except Exception as exc:
        _failure = exc
        raise RuntimeError("Failed to prepare the requested MoeCache CUDA extension") from exc
    return True


def fused_gate_up(packed):
    """Compute BF16 SiLU(gate) * up from contiguous CUDA [tokens, 2I]."""
    if not enabled():
        raise RuntimeError("Call moecache_cuda.prepare() with MOECACHE_CUDA_FAST=1 first")
    if torch.is_grad_enabled() and packed.requires_grad:
        raise RuntimeError("MoeCache fused gate/up is an inference kernel")
    return _library.fused_gate_up(packed)
