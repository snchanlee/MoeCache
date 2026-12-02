# MoeCache

Run BaseCache, Fiddler, HybriMoE and MoeCache on BF16 DeepSeek-V2-Lite-Chat with one GPU and 16 physical CPU cores.

## NIPA B200 results

Aggregate generated tokens per second on one B200 and 16 NUMA-local Xeon 6960P cores. The workload generates 16 tokens for each of three prompts at batch size one. Timing includes prefill and excludes model loading and warmup.

| Expert slots per routed layer | BaseCache | Fiddler | HybriMoE | MoeCache |
| --- | ---: | ---: | ---: | ---: |
| 4 | 9.39 | 10.51 | 10.61 | **11.12** |
| 25 | 9.34 | 12.69 | 12.79 | **14.24** |

All four methods matched the generated token IDs of the fully GPU-resident model on these prompts. The measurements use the default PyTorch GPU path.

## Run

Follow the [installation guide](INSTALL.md), then use the GPU index from `nvidia-smi`.

```bash
python scripts/run_gpu.py --gpu 0 timing.py --max-tokens 64 --output runs/timings.json
python scripts/run_gpu.py --gpu 0 benchmark.py --timings runs/timings.json --repeats 2 --output runs/results-4.json
python scripts/run_gpu.py --gpu 0 benchmark.py --timings runs/timings.json --repeats 2 --slots-per-layer 25 --output runs/results-25.json
```

Read `overall_new_tokens_per_second` in the result JSON. Use `--baseline MoeCache` to run one method. To enable MoeCache's fused CUDA activation, export `MOECACHE_CUDA_FAST=1` before both calibration and benchmarking and use a fresh timing file.

MoeCache uses timing schema 4. Regenerate your timing file if you calibrated with an earlier version.

## Source layout

| Directory | Contents |
| --- | --- |
| [`scripts/`](scripts) | Checkout entry points for running benchmarks and calibration |
| [`cli/`](moecache/cli) | GPU and NUMA placement, timing calibration and benchmarking |
| [`models/`](moecache/models) | Checkpoint loading, routed blocks and packed experts |
| [`policies/`](moecache/policies) | Expert placement, routing and prefetch policies |
| [`kernels/`](moecache/kernels) | Native BF16 CPU and CUDA kernels with Python bindings |

[Apache 2.0 License](LICENSE)
