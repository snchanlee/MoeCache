# Installation and dependencies

Use Linux with an NVIDIA B200 or desktop GeForce RTX 4090 (24 GB), an NVIDIA driver compatible with the PyTorch CUDA 12.8 wheel, and 16 available physical CPU cores on the GPU's NUMA node. Allow at least 64 GiB of available host RAM during loading and about 30 GiB of disk space for the checkpoint. The first benchmark run downloads DeepSeek-V2-Lite-Chat from Hugging Face. The model is distributed under its own terms. [Checkpoint and model card](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/tree/85864749cd611b4353ce1decdb286193298f64c7)

## Install

Install Python 3.11 with `venv` and the system utility `numactl`. On Debian 12, run `sudo apt install python3.11 python3.11-venv numactl`.

From the repository root, install the CUDA build of PyTorch first, then the Python dependencies, including Transformers and Safetensors. [Package versions](requirements.txt)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

On the NIPA runner, point Hugging Face at the shared GPFS cache used for the benchmark.

```bash
export HF_HUB_CACHE="$HOME/shared-research-assets/huggingface/hub"
```

**Optional MoeCache CPU kernel.** To use the grouped BF16 kernel measured here, install a C++17 compiler with OpenMP support (for example, `g++` on Debian 12). MoeCache builds the kernel locally on x86 CPUs with AVX512 BF16 using the PyTorch wheel's OpenMP runtime. It falls back to PyTorch linear layers when the kernel is unavailable. To select that fallback explicitly, set `MOECACHE_CPU_FAST=0` for both calibration and inference.

## Optional MoeCache CUDA kernel

Install Ninja, a C++ compiler and a CUDA 12.8 Toolkit with `nvcc` for the PyTorch wheel above. Set `CUDA_HOME` to that toolkit if needed. Export `MOECACHE_CUDA_FAST=1` before running calibration and benchmarking. MoeCache builds the extension on first use. Use the same setting for both commands so the timing file describes the active backend.

## Check the installation

```bash
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
nvidia-smi -L
python scripts/run_gpu.py --gpu 0 benchmark.py --help
```

The expected PyTorch output is `2.8.0+cu128 12.8 True`. Replace `0` with the physical index of your B200 or RTX 4090 from `nvidia-smi -L`. The last command prints the selected GPU, NUMA node, CPU IDs and benchmark options. Continue with the [calibration and benchmark commands](README.md#run).
