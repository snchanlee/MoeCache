"""MoeCache's packed gate/up expert, with direct pinned checkpoint conversion."""
from __future__ import annotations

import torch
from torch import nn
from moecache.kernels import moecache_cpu, moecache_cuda


class PackedExpert(nn.Module):
    """Two biasless Linear layers; gate rows precede up rows, as in BaseExperts.

    Storage is intentionally uninitialized: callers copy checkpoint or synthetic
    weights before execution. Meta construction avoids random initialization and
    temporary allocations when converting an existing expert.
    """

    def __init__(self, device="cpu", *, hidden_size=2048, intermediate_size=1408,
                 dtype=torch.bfloat16):
        super().__init__()
        self.gate_up = nn.Linear(hidden_size, 2 * intermediate_size, bias=False,
                                 device="meta", dtype=dtype)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False,
                              device="meta", dtype=dtype)
        if str(device) != "meta":
            self.to_empty(device=device)
        self.requires_grad_(False)

    def hidden(self, x):
        if (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2 and moecache_cuda.enabled()
                and not torch.is_grad_enabled()):
            return moecache_cuda.fused_gate_up(self.gate_up(x))
        return moecache_cpu.hidden(x, self)

    def forward(self, x):
        if x.is_cuda and moecache_cuda.enabled():
            return self.down(self.hidden(x))
        return moecache_cpu.full(x, self)

    @classmethod
    def from_expert(cls, src, *, pin_memory=True):
        """Pack a native CPU expert directly into its final host allocation.

        An already pinned down weight shares its original storage. Otherwise only
        that weight is copied into pinned storage; no concatenated temporary or
        randomly initialized expert is created. ``pin_memory=False`` permits
        CPU-only correctness checks on builds without a pinning allocator.
        """
        gate, up, down = (src.gate_proj, src.up_proj, src.down_proj)
        if any(layer.bias is not None for layer in (gate, up, down)):
            raise ValueError("PackedExpert supports biasless experts only")
        weights = [layer.weight for layer in (gate, up, down)]
        if any(w.device.type != "cpu" for w in weights):
            raise ValueError("from_expert requires CPU source weights")
        if up.weight.shape != gate.weight.shape or down.weight.shape != gate.weight.T.shape:
            raise ValueError("incompatible expert projection shapes")
        if len({w.dtype for w in weights}) != 1:
            raise ValueError("expert projections must share a dtype")
        intermediate, hidden = gate.weight.shape
        result = cls("meta", hidden_size=hidden, intermediate_size=intermediate,
                     dtype=gate.weight.dtype)
        packed = torch.empty((2 * intermediate, hidden), dtype=gate.weight.dtype,
                             device="cpu", pin_memory=pin_memory)
        with torch.no_grad():
            packed[:intermediate].copy_(gate.weight)
            packed[intermediate:].copy_(up.weight)
        result.gate_up.weight = nn.Parameter(packed, requires_grad=False)
        down_weight = down.weight.detach()
        if pin_memory and not down_weight.is_pinned():
            down_weight = down_weight.pin_memory()
        result.down.weight = nn.Parameter(down_weight, requires_grad=False)
        return result.eval()
