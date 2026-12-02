"""Optional single-token packed BF16 CPU GEMV using torch's intraop workers.

Call ``prepare()`` explicitly before calibration/benchmarking; it builds a small
local shared library once. ``enabled()`` never compiles. ``hidden(x, expert)``
and ``full(x, expert)`` use it only for contiguous single-token CPU BF16 inputs
and weights; every other case uses native PyTorch. No weight copies are made.
Reduction order differs from torch GEMM, so equivalence is numerical, not bitwise.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import tempfile

import torch
from torch.nn import functional as F

_library = None
_error = "prepare() has not been called"
_attempted = False
_backend = {"name": "torch_packed_linear", "version": 1}


def enabled():
    """Whether a supported native library has already been prepared."""
    return _library is not None


def status():
    """Human-readable availability or fallback reason, without building."""
    return "AVX512_BF16 GEMV; ATen intraop parallel_for" if enabled() else _error


def backend_identity():
    """Stable, path-free identity of the prepared CPU implementation.

    Fallback reasons are deliberately excluded: equivalent torch execution can
    result from an absent compiler, unsupported ISA, or an explicit disable.
    """
    if not _attempted:
        raise RuntimeError("call moecache_cpu.prepare() before identifying its backend")
    return dict(_backend)


def prepare(*, cache_dir=None):
    """Compile/load locally, returning False with a reason in status on failure.

    No downloads, subprocess workers or persistent jobs are launched. Compiler
    execution is bounded to 60 seconds per stage. MOECACHE_CPU_FAST=0 disables it.
    Existing PyTorch's OpenMP runtime is linked explicitly, avoiding another
    runtime with independently placed workers. Call before any timed region.
    """
    global _library, _error, _attempted, _backend
    if _attempted:
        return enabled()
    _attempted = True
    if os.environ.get("MOECACHE_CPU_FAST", "1") == "0":
        _error = "disabled by MOECACHE_CPU_FAST=0"
        return False
    try:
        if platform.machine() not in ("x86_64", "AMD64"):
            raise RuntimeError("requires x86_64 AVX512_BF16")
        # Cheap preflight prevents compiling on machines without the ISA.
        cpuinfo = Path("/proc/cpuinfo")
        if not cpuinfo.exists() or "avx512_bf16" not in cpuinfo.read_text():
            raise RuntimeError("AVX512_BF16 not advertised by Linux")
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        if not compiler or shutil.which(compiler[0]) is None:
            raise RuntimeError("C++ compiler unavailable")
        root = Path(torch.__file__).resolve().parent
        lib = root / "lib"
        gomp = lib / "libgomp.so.1"
        if not gomp.exists() or "AT_PARALLEL_OPENMP 1" not in (root / "include/ATen/Config.h").read_text():
            raise RuntimeError("requires PyTorch OpenMP build with bundled libgomp.so.1")
        source = Path(__file__).with_suffix(".cpp")
        version = subprocess.run(compiler + ["--version"], check=True, capture_output=True,
                                 timeout=10).stdout
        identity = source.read_bytes() + version + repr((str(root), torch.__version__,
                    torch.compiled_with_cxx11_abi(), compiler)).encode()
        key = hashlib.sha256(identity).hexdigest()[:24]
        directory = Path(cache_dir) if cache_dir is not None else Path(
            os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "moecache-cpu"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"gemv-{key}.so"
        if not target.exists():
            with tempfile.TemporaryDirectory(prefix="build-", dir=directory) as work:
                obj = Path(work) / "gemv.o"
                shared = Path(work) / "gemv.so"
                abi = int(torch.compiled_with_cxx11_abi())
                compile_cmd = compiler + ["-O3", "-DNDEBUG", "-std=c++17", "-fPIC", "-fopenmp",
                        f"-D_GLIBCXX_USE_CXX11_ABI={abi}", "-I", str(root / "include"),
                        "-c", str(source), "-o", str(obj)]
                # Link separately so -fopenmp cannot silently add system libgomp.
                link_cmd = compiler + ["-shared", str(obj), str(lib / "libtorch_cpu.so"),
                        str(lib / "libc10.so"), str(gomp), f"-Wl,-rpath,{lib}", "-o", str(shared)]
                for command in (compile_cmd, link_cmd):
                    subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
                os.replace(shared, target)
        native = ctypes.CDLL(str(target))
        native.moecache_cpu_supported.restype = ctypes.c_int
        if not native.moecache_cpu_supported():
            raise RuntimeError("AVX512_BF16 unavailable to this process")
        native.moecache_cpu_gemv.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 2
        native.moecache_cpu_gemv.restype = ctypes.c_int
        native.moecache_cpu_grouped_gemv.argtypes = [ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p] + [ctypes.c_int64] * 4
        native.moecache_cpu_grouped_gemv.restype = ctypes.c_int
        _backend = {"name": "avx512_bf16_gemv", "version": 1,
                    "implementation_sha256": hashlib.sha256(
                        source.read_bytes() + Path(__file__).read_bytes()).hexdigest(),
                    "compiler_version_sha256": hashlib.sha256(version).hexdigest(),
                    "compile_options": "O3;DNDEBUG;c++17;fPIC;fopenmp;torch_cxx11_abi",
                    "parallel": "ATen_parallel_for;torch_bundled_libgomp",
                    "dispatch": "single_token_contiguous_cpu_bf16_inference",
                    "other_shapes": "torch_packed_linear",
                    "grouped_decode": "expert_rows_parallel;shared_input;two_projection_regions"}
        _library = native
        _error = ""
    except Exception as exc:
        detail = getattr(exc, "stderr", None)
        _error = f"{type(exc).__name__}: {detail[-2000:] if detail else exc}"
    return enabled()


def _eligible(x, weight):
    return (enabled() and x.device.type == "cpu" and weight.device.type == "cpu"
            and x.dtype == weight.dtype == torch.bfloat16 and x.ndim >= 1
            and weight.ndim == 2 and x.numel() == weight.shape[1]
            and x.shape[-1] == weight.shape[1] and x.is_contiguous()
            and weight.is_contiguous() and not torch.is_grad_enabled())


def _linear(x, layer):
    weight = layer.weight
    if layer.bias is not None or not _eligible(x, weight):
        return layer(x)
    out = torch.empty((*x.shape[:-1], weight.shape[0]), dtype=torch.bfloat16, device="cpu")
    result = _library.moecache_cpu_gemv(x.data_ptr(), weight.data_ptr(), out.data_ptr(),
                                   weight.shape[0], weight.shape[1])
    if result:
        raise RuntimeError(f"MoeCache CPU GEMV failed ({result})")
    return out


def hidden(x, expert):
    """Packed gate/up projection, BF16 SiLU and BF16 product."""
    gate, up = _linear(x, expert.gate_up).chunk(2, dim=-1)
    return F.silu(gate) * up


def full(x, expert):
    """Packed BF16 MLP, preserving rounding between both projections."""
    return _linear(hidden(x, expert), expert.down)


def can_group(x, experts):
    """Whether >1 packed CPU experts can share a decode input without copies."""
    if not enabled() or len(experts) < 2 or x.ndim != 2 or x.shape[0] != 1:
        return False
    first_gate = experts[0].gate_up.weight
    if first_gate.ndim != 2 or first_gate.shape[0] % 2:
        return False
    intermediate = first_gate.shape[0] // 2
    for expert in experts:
        gate, down = expert.gate_up, expert.down
        if (gate.bias is not None or down.bias is not None
                or not _eligible(x, gate.weight)
                or gate.weight.shape != first_gate.shape
                or down.weight.shape != (x.shape[1], intermediate)
                or down.weight.dtype != torch.bfloat16
                or down.weight.device.type != "cpu"
                or not down.weight.is_contiguous()):
            return False
    return True


def _grouped_linear(x, layers, *, shared_input):
    # can_group has established shape/device/layout safety. Keep layer references
    # alive across ctypes' GIL release; allocate only activation and pointer arrays.
    nrows, ncols = layers[0].weight.shape
    out = torch.empty((len(layers), nrows), dtype=torch.bfloat16, device="cpu")
    weights = (ctypes.c_void_p * len(layers))(*(layer.weight.data_ptr() for layer in layers))
    result = _library.moecache_cpu_grouped_gemv(x.data_ptr(), weights, out.data_ptr(),
                    len(layers), nrows, ncols, 0 if shared_input else ncols)
    if result:
        raise RuntimeError(f"MoeCache grouped CPU GEMV failed ({result})")
    return out


def grouped_full(x, experts):
    """Return [expert_count,H] in expert order for shared [1,H] decode input.

    Two projection parallel regions serve the entire group. Native torch SiLU
    and BF16 multiplication operate on the batched intermediates. If ineligible,
    concatenate the existing per-expert path, retaining its shapes and gradients.
    """
    if not experts:
        return x.new_empty((0, x.shape[-1]))
    if not can_group(x, experts):
        return torch.cat([full(x, expert) for expert in experts], dim=0)
    projected = _grouped_linear(x, [e.gate_up for e in experts], shared_input=True)
    gate, up = projected.chunk(2, dim=-1)
    intermediate = (F.silu(gate) * up).contiguous()
    return _grouped_linear(intermediate, [e.down for e in experts], shared_input=False)
