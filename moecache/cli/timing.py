"""Measured expert costs; no fitted coefficients or performance datasets.

Measure with one visible NVIDIA GeForce RTX 4090 or NVIDIA B200.

    python scripts/timing.py --output timing.json --threads 16 --max-tokens 64

Weights are synthetic BF16 tensors with the official checkpoint's expert shape.
Native rows measure the unfused DeepseekV2MLP (three biasless Linear layers).
MoeCache rows measure packed gate/up plus down, including the split CPU hidden path.
Use --extend existing-v2.json to retain native observations and add packed rows.
Each bucket stores medians and raw group-mean wall-clock observations.
CPU weights and resident GPU slots rotate through a pool larger than socket LLC;
GPU timing synchronizes once per group. Activation staging is measured separately
through six times --max-tokens for the checkpoint top-k fan-out.
Lookup rounds up to the next measured bucket; it never interpolates/extrapolates.
H2D includes all three expert weights, from pinned host memory to preallocated
GPU parameters, then forward with an already GPU-resident input. CPU inputs and
resident-GPU inputs are preallocated; input/output transfers are not included.
"""

from __future__ import annotations

import argparse
import bisect
import ctypes
import hashlib
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from moecache.models.moecache_expert import PackedExpert
from moecache.cli.run_gpu import SUPPORTED_GPUS
from moecache.kernels import moecache_cpu, moecache_cuda

MODEL = "deepseek-ai/DeepSeek-V2-Lite-Chat"
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 1408
SCHEMA = 4
MOECACHE_OPERATION = "down(silu(gate_up(x).gate)*gate_up(x).up);packed_gate_up_linear"
MOECACHE_KEYS = ("cpu_ms", "resident_gpu_ms", "transfer_plus_gpu_ms",
              "cpu_hidden_ms", "transfer_down_plus_gpu_ms")
TOP_K = 6
GROUP_METHOD = "shared_single_token_full_cpu_total_ms;grouped_native_ge2;scalar_torch_fallback"
GROUP_CONTEXT = {"tokens": 1, "expert_counts": list(range(1, TOP_K + 1)),
                 "native_min_experts": 2, "units": "ms_per_call_total",
                 "weights": "same_rotating_pinned_expert_pool",
                 "activation": "native_bf16_silu_product",
                 "fallback": "scalar_torch_when_native_backend_unavailable"}
MIN_EXPERTS = 16
OPERATION = "down_proj(silu(gate_proj(x))*up_proj(x));3_biasless_linear"


class Expert(nn.Module):
    """Exact native-HF expert operation, without projection fusion."""

    def __init__(self, device="cpu"):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False,
                                   dtype=torch.bfloat16, device=device)
        self.up_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False,
                                 dtype=torch.bfloat16, device=device)
        self.down_proj = nn.Linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, bias=False,
                                   dtype=torch.bfloat16, device=device)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _buckets(max_tokens):
    result = []
    n = 1
    while n < max_tokens:
        result.append(n)
        n *= 2
    return result + [max_tokens]


def _cpu_model():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor()


def _runtime(threads):
    if torch.get_num_threads() != threads:
        raise ValueError(f"PyTorch uses {torch.get_num_threads()} CPU threads; expected {threads}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("exactly one CUDA device must be visible")
    # OpenMP may bind the calling thread on its first native kernel. Capture
    # the same post-initialization context during calibration and loading.
    with torch.inference_mode():
        F.linear(torch.zeros(32, HIDDEN_SIZE, dtype=torch.bfloat16),
                 torch.zeros(INTERMEDIATE_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16))
    device = torch.cuda.get_device_properties(0)
    if device.name not in SUPPORTED_GPUS:
        raise ValueError(f"expected a supported GPU {SUPPORTED_GPUS}, found {device.name}")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA device must support BF16")
    driver_version = ctypes.c_int()
    driver = ctypes.CDLL("libcuda.so.1")
    if driver.cuDriverGetVersion(ctypes.byref(driver_version)) != 0:
        raise RuntimeError("cannot identify CUDA driver API version")
    return {
        "cpu_model": _cpu_model(),
        "machine": platform.machine(),
        "system": platform.system(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "threads": threads,
        "interop_threads": torch.get_num_interop_threads(),
        "torch": str(torch.__version__),
        "torch_build": torch.__config__.show(),
        "torch_parallel": torch.__config__.parallel_info(),
        "thread_environment": {key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES",
            "MKL_NUM_THREADS", "MKL_DYNAMIC", "KMP_AFFINITY", "KMP_BLOCKTIME", "GOMP_CPU_AFFINITY",
        )},
        "cuda_runtime": torch.version.cuda,
        "cuda_driver_api": driver_version.value,
        "cudnn": torch.backends.cudnn.version(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "device_name": device.name,
        "device_uuid": str(getattr(device, "uuid", "unavailable")),
        "device_capability": [device.major, device.minor],
        "device_memory": device.total_memory,
        "device_multiprocessors": device.multi_processor_count,
    }


class TimingTable:
    def __init__(self, rows, max_tokens, staging_rows, moecache_rows=None, moecache_group_rows=None):
        self._moecache_values = ([tuple(row[k] for k in MOECACHE_KEYS) for row in moecache_rows]
                              if moecache_rows is not None else None)
        self._split_staging_values = ([row["split_staging_ms"] for row in moecache_rows]
                                      if moecache_rows is not None else None)
        self._moecache_group_values = ([row["cpu_total_ms"] for row in moecache_group_rows]
                                   if moecache_group_rows is not None else None)
        self.max_tokens = max_tokens
        self._staging_sizes = [row["tokens"] for row in staging_rows]
        self._staging_values = [row["staging_ms"] for row in staging_rows]
        self._sizes = [row["tokens"] for row in rows]
        self._values = [tuple(row[k] for k in ("cpu_ms", "resident_gpu_ms", "transfer_plus_gpu_ms"))
                        for row in rows]

    def lookup(self, n):
        """Return (CPU, resident GPU, pinned H2D + GPU) milliseconds."""
        if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= self.max_tokens:
            raise ValueError(f"token count must be an integer in [0, {self.max_tokens}]")
        if n == 0:
            return (0.0, 0.0, 0.0)
        return self._values[bisect.bisect_left(self._sizes, n)]

    def moecache_lookup(self, n):
        """Packed (CPU full, GPU full, upload+full, CPU hidden, upload-down+down).

        The split device metric copies only down weights; hidden activations
        are already resident. Activation staging is accounted for separately.
        """
        if self._moecache_values is None:
            raise ValueError("MoeCache requires packed timings measured by scripts/timing.py")
        if type(n) is not int or not 0 <= n <= self.max_tokens:
            raise ValueError(f"token count must be an integer in [0, {self.max_tokens}]")
        if n == 0:
            return (0.0,) * 5
        return self._moecache_values[bisect.bisect_left(self._sizes, n)]

    def split_staging_ms(self, n):
        """Per-split D2H input + H2D intermediate milliseconds, rounded up."""
        if self._split_staging_values is None:
            raise ValueError("MoeCache requires split staging timings measured by scripts/timing.py")
        if type(n) is not int or not 0 <= n <= self.max_tokens:
            raise ValueError(f"token count must be an integer in [0, {self.max_tokens}]")
        if n == 0:
            return 0.0
        return self._split_staging_values[bisect.bisect_left(self._sizes, n)]

    def moecache_group_cpu_ms(self, experts):
        """Measured total CPU milliseconds G(k), for one shared decode token."""
        if self._moecache_group_values is None:
            raise ValueError("MoeCache grouped decode requires freshly calibrated group timings")
        if type(experts) is not int or not 0 <= experts <= TOP_K:
            raise ValueError(f"expert count must be an integer in [0, {TOP_K}]")
        return 0.0 if experts == 0 else self._moecache_group_values[experts - 1]

    def staging_ms(self, total_cpu_tokens: int):
        """Batched D2H input + H2D output milliseconds, rounded up."""
        if type(total_cpu_tokens) is not int or not 0 <= total_cpu_tokens <= TOP_K * self.max_tokens:
            raise ValueError(f"CPU token total must be an integer in [0, {TOP_K * self.max_tokens}]")
        if total_cpu_tokens == 0:
            return 0.0
        return self._staging_values[bisect.bisect_left(self._staging_sizes, total_cpu_tokens)]


def check_moecache_backend(data):
    """Reject timings that do not describe the prepared MoeCache backends.

    Native baselines deliberately do not call this check: their expert code and
    v2 observations are independent of the optional packed CPU implementation.
    """
    if data.get("schema") != SCHEMA:
        raise ValueError(f"MoeCache requires a schema {SCHEMA} timing table. Regenerate it with scripts/timing.py.")
    if data.get("moecache_group_method") != GROUP_METHOD or data.get("moecache_group_context") != GROUP_CONTEXT:
        raise ValueError("MoeCache grouped decode requires fresh compatible group calibration")
    expected = moecache_cpu.backend_identity()
    if data.get("moecache_cpu_backend") != expected:
        raise ValueError("incompatible MoeCache CPU backend; regenerate/extend timings "
                         "with the same MOECACHE_CPU_FAST setting and available compiler/ISA")
    eager = {"name": "torch_bf16_silu_product", "version": 1}
    if data.get("moecache_cuda_backend", eager) != moecache_cuda.backend_identity():
        raise ValueError("incompatible MoeCache CUDA backend; regenerate timings with the same MOECACHE_CUDA_FAST setting")


def load_timing(path, threads, max_tokens, *, require_moecache_backend=False):
    """Load only a table measured with the current device/runtime/CPU affinity.

    The caller must configure torch.set_num_threads(threads) before loading.
    A table covering more tokens is accepted; lookup is capped at max_tokens.
    """
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    data = json.loads(Path(path).read_text())
    if require_moecache_backend:
        check_moecache_backend(data)
    if data.get("schema") not in (2, 3, SCHEMA):
        raise ValueError("Timing format changed. Regenerate the table with scripts/timing.py.")
    expected = {"model": MODEL, "hidden_size": HIDDEN_SIZE,
                "intermediate_size": INTERMEDIATE_SIZE, "dtype": "bfloat16",
                "operation": OPERATION, "bucket_lookup": "ceil", "units": "ms"}
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"incompatible timing table {key}: {data.get(key)!r}; expected {value!r}")
    runtime = _runtime(threads)
    stored = data.get("runtime", {})
    differences = [key for key, value in runtime.items() if stored.get(key) != value]
    if differences:
        raise ValueError("incompatible timing runtime: " + ", ".join(differences))
    limit = data.get("max_tokens")
    if type(limit) is not int or limit < max_tokens:
        raise ValueError("timing table does not cover requested max_tokens")
    rows = data.get("rows", [])
    if [row.get("tokens") for row in rows] != _buckets(limit):
        raise ValueError("timing buckets are incomplete or unordered")
    for row in rows:
        for key in ("cpu_ms", "resident_gpu_ms", "transfer_plus_gpu_ms"):
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid measured timing: {key}")
    staging_rows = data.get("staging_rows", [])
    if [row.get("tokens") for row in staging_rows] != _buckets(TOP_K * limit):
        raise ValueError("activation staging buckets are incomplete or unordered")
    for row in staging_rows:
        value = row.get("staging_ms")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("invalid measured activation staging timing")
    moecache_rows = None
    moecache_group_rows = None
    if data["schema"] == SCHEMA:
        if data.get("moecache_operation") != MOECACHE_OPERATION:
            raise ValueError("incompatible packed MoeCache operation")
        moecache_rows = data.get("moecache_rows", [])
        if [row.get("tokens") for row in moecache_rows] != _buckets(limit):
            raise ValueError("packed MoeCache timing buckets are incomplete or unordered")
        for row in moecache_rows:
            for key in (*MOECACHE_KEYS, "split_staging_ms"):
                value = row.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"invalid measured packed timing: {key}")
        if data.get("moecache_group_method") != GROUP_METHOD or data.get("moecache_group_context") != GROUP_CONTEXT:
            raise ValueError("incompatible grouped MoeCache decode calibration method")
        moecache_group_rows = data.get("moecache_group_rows", [])
        if [row.get("experts") for row in moecache_group_rows] != list(range(1, TOP_K + 1)):
            raise ValueError("grouped decode expert counts are incomplete or unordered")
        for row in moecache_group_rows:
            value = row.get("cpu_total_ms")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("invalid measured grouped decode total timing")
            samples = row.get("samples_ms")
            if not isinstance(samples, list) or not samples or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
                    for v in samples):
                raise ValueError("invalid grouped decode timing observations")
    return TimingTable(rows, max_tokens, staging_rows, moecache_rows, moecache_group_rows)


def _measure(fn, *, cuda, warmup, repeats, group_size=1):
    """Wall-clock groups; GPU completion is amortized across distinct experts."""
    for i in range(warmup * group_size):
        fn(i)
    if cuda:
        torch.cuda.synchronize()
    samples = []
    for repeat in range(repeats):
        start = time.perf_counter_ns()
        for j in range(group_size):
            fn((warmup + repeat) * group_size + j)
        if cuda:
            torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1e6 / group_size)
    return statistics.median(samples), samples


def _socket_llc_bytes():
    """Largest shared last-level cache, not a sum over duplicate sysfs entries."""
    caches = []
    for directory in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cache/index*"):
        if (directory / "type").read_text().strip() not in ("Unified", "Data"):
            continue
        level = int((directory / "level").read_text())
        size = (directory / "size").read_text().strip().upper()
        multiplier = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}
        size_bytes = int(size[:-1]) * multiplier[size[-1]] if size[-1] in multiplier else int(size)
        caches.append((level, size_bytes))
    if not caches:
        raise RuntimeError("cannot validate socket LLC footprint from Linux cache sysfs")
    last_level = max(level for level, _ in caches)
    return max(size for level, size in caches if level == last_level)


def _gpu_l2_bytes(device):
    """Return CUDA's reported L2 size when exposed by this PyTorch version."""
    value = getattr(device, "L2_cache_size", 0)
    return value if isinstance(value, int) and value > 0 else 0


def _calibrate_native(args, runtime, llc_bytes, expert_count, expert_bytes):
    cpu = [Expert().eval() for _ in range(expert_count)]
    for expert in cpu:
        for parameter in expert.parameters():
            parameter.data = parameter.data.pin_memory()
    gpu = [Expert(device="cuda:0").eval() for _ in range(expert_count)]
    copy_stream = torch.cuda.Stream()
    group_size = expert_count

    def copy_weights(index):
        # Match BaseCache._load/resident, including ordering reused slot writes
        # after outstanding readers and the event handoff to the compute stream.
        current = torch.cuda.current_stream()
        copy_stream.wait_stream(current)
        with torch.cuda.stream(copy_stream):
            for target, source in zip(gpu[index].parameters(), cpu[index].parameters()):
                target.copy_(source, non_blocking=True)
            ready = copy_stream.record_event()
        current.wait_event(ready)

    rows = []
    staging_rows = []
    with torch.inference_mode():
        for i in range(expert_count):
            copy_weights(i)
        torch.cuda.synchronize()
        for n in _buckets(args.max_tokens):
            x_cpu = torch.randn(n, HIDDEN_SIZE, dtype=torch.bfloat16)
            x_gpu = x_cpu.to("cuda:0")
            torch.cuda.synchronize()

            def transfer_forward(i):
                slot = i % expert_count
                copy_weights(slot)
                return gpu[slot](x_gpu)

            row = {"tokens": n, "samples_ms": {}}
            for key, fn, cuda in (
                    ("cpu_ms", lambda i: cpu[i % expert_count](x_cpu), False),
                    ("resident_gpu_ms", lambda i: gpu[i % expert_count](x_gpu), True),
                    ("transfer_plus_gpu_ms", transfer_forward, True)):
                row[key], row["samples_ms"][key] = _measure(
                    fn, cuda=cuda, warmup=args.warmup, repeats=args.repeats,
                    group_size=group_size)
            rows.append(row)
            print(f"tokens={n} cpu={row['cpu_ms']:.4f}ms gpu={row['resident_gpu_ms']:.4f}ms "
                  f"h2d+gpu={row['transfer_plus_gpu_ms']:.4f}ms", flush=True)
        for n in _buckets(TOP_K * args.max_tokens):
            x_cpu = torch.randn(n, HIDDEN_SIZE, dtype=torch.bfloat16)
            x_gpu = x_cpu.to("cuda:0")
            torch.cuda.synchronize()

            def stage(_):
                # RoutedBlock uses pageable, allocating transfers in both
                # directions and concatenates each batch before copying.
                host_input = torch.cat([x_gpu]).cpu()
                gpu_output = torch.cat([x_cpu]).to("cuda:0")
                return host_input, gpu_output

            median, samples = _measure(stage, cuda=True, warmup=args.warmup,
                                       repeats=args.repeats, group_size=group_size)
            staging_rows.append({"tokens": n, "staging_ms": median, "samples_ms": samples})
            print(f"cpu_tokens={n} staging={median:.4f}ms", flush=True)
    data = {"schema": 2, "model": MODEL, "hidden_size": HIDDEN_SIZE,
            "intermediate_size": INTERMEDIATE_SIZE, "dtype": "bfloat16", "operation": OPERATION,
            "bucket_lookup": "ceil", "units": "ms", "max_tokens": args.max_tokens,
            "runtime": runtime, "warmup": args.warmup, "repeats": args.repeats,
            "method": "median_grouped_perf_counter_ns_per_expert", "group_size": group_size,
            "sample_scope": "group_mean_ms; median and raw group means; one CUDA synchronize per group",
            "weights": "synthetic_seed_0_distinct_native_unfused_experts",
            "cache_context": {"expert_count": expert_count, "expert_bytes": expert_bytes,
                              "weight_pool_bytes": expert_count * expert_bytes,
                              "detected_socket_llc_bytes": llc_bytes,
                              "cpu": "rotating pinned distinct weights; pool >= 2*LLC; warm activations",
                              "gpu": "distinct resident slots rotated; pool sized above reported GPU L2 when available"},
            "transfer_scope": "all_3_weights_pinned_host_to_preallocated_gpu;copy_stream_wait_event;input_already_gpu",
            "staging_scope": "batched_contiguous_bf16_GPU_cat_D2H_pageable_and_CPU_cat_H2D_allocating;"
                             "one_chunk_per_batch;excludes_expert_compute_routing_scatter_and_chunk_count_overhead",
            "staging_max_tokens": TOP_K * args.max_tokens,
            "rows": rows, "staging_rows": staging_rows}
    return data


def _calibrate_packed(args, expert_count):
    # Use the identical pool size and transfer/event protocol as native paths.
    # Convert each expert immediately so no second complete native pool exists.
    # Independent seed gives the same packed pool with or without --extend.
    torch.manual_seed(0)
    cpu = [PackedExpert.from_expert(Expert()).eval() for _ in range(expert_count)]
    gpu = [PackedExpert(device="cuda:0").eval() for _ in range(expert_count)]
    copy_stream = torch.cuda.Stream()

    def copy_weights(index, down_only=False):
        current = torch.cuda.current_stream()
        copy_stream.wait_stream(current)
        with torch.cuda.stream(copy_stream):
            pairs = ((gpu[index].down.weight, cpu[index].down.weight),) if down_only else zip(
                gpu[index].parameters(), cpu[index].parameters())
            for target, source in pairs:
                target.copy_(source, non_blocking=True)
            ready = copy_stream.record_event()
        current.wait_event(ready)

    rows = []
    with torch.inference_mode():
        for i in range(expert_count):
            copy_weights(i)
        torch.cuda.synchronize()
        for n in _buckets(args.max_tokens):
            x_cpu = torch.randn(n, HIDDEN_SIZE, dtype=torch.bfloat16)
            x_gpu = x_cpu.to("cuda:0")
            hidden_cpu = torch.randn(n, INTERMEDIATE_SIZE, dtype=torch.bfloat16)
            hidden_gpu = hidden_cpu.to("cuda:0")
            torch.cuda.synchronize()

            def uploaded(i):
                slot = i % expert_count
                copy_weights(slot)
                return gpu[slot](x_gpu)

            def uploaded_down(i):
                slot = i % expert_count
                copy_weights(slot, down_only=True)
                return gpu[slot].down(hidden_gpu)

            def split_stage(_):
                # MoeCache concatenates routed device input before pageable D2H;
                # the CPU hidden result is individually uploaded without cat.
                host_input = torch.cat([x_gpu]).cpu()
                device_hidden = hidden_cpu.to("cuda:0", non_blocking=True)
                return host_input, device_hidden

            row = {"tokens": n, "samples_ms": {}}
            for key, fn, cuda in (
                    ("cpu_ms", lambda i: cpu[i % expert_count](x_cpu), False),
                    ("resident_gpu_ms", lambda i: gpu[i % expert_count](x_gpu), True),
                    ("transfer_plus_gpu_ms", uploaded, True),
                    ("cpu_hidden_ms", lambda i: cpu[i % expert_count].hidden(x_cpu), False),
                    ("transfer_down_plus_gpu_ms", uploaded_down, True),
                    ("split_staging_ms", split_stage, True)):
                row[key], row["samples_ms"][key] = _measure(
                    fn, cuda=cuda, warmup=args.warmup, repeats=args.repeats,
                    group_size=expert_count)
            rows.append(row)
            print(f"packed tokens={n} " + " ".join(f"{k}={row[k]:.4f}" for k in (*MOECACHE_KEYS, "split_staging_ms")), flush=True)
        # Separate decode-group experiment: per-call totals, never per-expert
        # averages. Preserve the existing per-size single-expert paths above.
        x_decode = torch.randn(1, HIDDEN_SIZE, dtype=torch.bfloat16)
        group_rows = []
        for count in range(1, TOP_K + 1):
            def group_forward(i):
                selected = [cpu[(i * count + j) % expert_count] for j in range(count)]
                if count > 1:
                    return moecache_cpu.grouped_full(x_decode, selected)
                return torch.cat([expert(x_decode) for expert in selected])

            median, samples = _measure(group_forward, cuda=False, warmup=args.warmup,
                                       repeats=args.repeats, group_size=expert_count)
            group_rows.append({"experts": count, "cpu_total_ms": median, "samples_ms": samples})
            print(f"packed decode group={count} total_cpu={median:.4f}ms", flush=True)
    return rows, group_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=_positive, required=True)
    parser.add_argument("--max-tokens", type=_positive, required=True)
    parser.add_argument("--warmup", type=_positive, default=5)
    parser.add_argument("--repeats", type=_positive, default=30)
    parser.add_argument("--extend", type=Path,
                        help="preserve a compatible v2 table and measure only packed MoeCache paths")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    runtime = _runtime(args.threads)
    torch.manual_seed(0)
    llc_bytes = _socket_llc_bytes()
    gpu_l2_bytes = _gpu_l2_bytes(torch.cuda.get_device_properties(0))
    expert_bytes = 3 * HIDDEN_SIZE * INTERMEDIATE_SIZE * 2
    expert_count = max(MIN_EXPERTS, math.ceil(2 * max(llc_bytes, gpu_l2_bytes) / expert_bytes))
    if args.extend:
        original_content = args.extend.read_bytes()
        data = json.loads(original_content)
        if data.get("schema") != 2:
            raise ValueError("--extend requires an original schema 2 timing table")
        load_timing(args.extend, args.threads, args.max_tokens)
        if data.get("max_tokens") != args.max_tokens:
            raise ValueError("--extend max-tokens must equal the original table maximum")
        context = data.get("cache_context", {})
        if (data.get("group_size") != expert_count or
                context.get("expert_count") != expert_count or
                context.get("expert_bytes") != expert_bytes or
                context.get("detected_socket_llc_bytes") != llc_bytes):
            raise ValueError("--extend requires the original rotating pool/cache context")
    else:
        data = _calibrate_native(args, runtime, llc_bytes, expert_count, expert_bytes)
    # Preparation occurs after native measurement, before any packed timing.
    moecache_cpu.prepare()
    moecache_cuda.prepare()
    # Baseline fields, raw observations, runtime and staging remain byte-for-byte
    # equivalent JSON values when extending a v2 table.
    packed_rows, group_rows = _calibrate_packed(args, expert_count)
    data.update(schema=SCHEMA, moecache_operation=MOECACHE_OPERATION,
                moecache_cpu_backend=moecache_cpu.backend_identity(),
                moecache_cuda_backend=moecache_cuda.backend_identity(),
                moecache_rows=packed_rows, moecache_group_rows=group_rows,
                moecache_group_method=GROUP_METHOD, moecache_group_context=GROUP_CONTEXT,
                moecache_calibration={"warmup": args.warmup, "repeats": args.repeats,
                                   "group_size": expert_count,
                                   "reported_gpu_l2_bytes": gpu_l2_bytes,
                                   "rotation_pool_bytes": expert_count * expert_bytes,
                                   "decode_group_scope": "one_shared_BF16_input;1..top_k_experts;"
                                                         "total_ms_per_call;rotating_distinct_weight_pool;"
                                                         "includes_list_and_output_concat_or_group_dispatch;"
                                                         "excludes_activation_transfers",
                                   "decode_group_sample_scope": "median_and_raw_group_means_ms_per_call",
                                   "decode_group_native_min_experts": 2,
                                   "weights": "synthetic_seed_0_distinct_packed_gate_up_experts",
                                   "transfer_scope": "pinned_host_to_preallocated_gpu;copy_stream_wait_event;input_already_gpu",
                                   "split_transfer_scope": "down_weight_only;hidden_activation_already_gpu",
                                   "split_staging_scope": "per_split_GPU_cat_D2H_pageable_input_2048;"
                                                          "CPU_intermediate_1408_H2D_allocating_non_blocking;"
                                                          "excludes_compute_weight_transfer_routing_scatter",
                                   "extended_from_sha256": hashlib.sha256(original_content).hexdigest()
                                                           if args.extend else None})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + f".{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
