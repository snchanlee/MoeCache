"""Launch calibration or generation on a supported GPU and 16 local cores."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


SUPPORTED_GPUS = ("NVIDIA GeForce RTX 4090", "NVIDIA B200")


def gpu_placement(gpu):
    info = subprocess.check_output([
        "nvidia-smi", "-i", gpu, "--query-gpu=uuid,pci.bus_id,name", "--format=csv,noheader"
    ], text=True).strip()
    uuid, bus, name = [v.strip() for v in info.split(",")]
    if name not in SUPPORTED_GPUS:
        raise ValueError(f"Expected a supported GPU {SUPPORTED_GPUS}, found {name}")
    domain, address = bus.lower().split(":", 1)
    device = Path("/sys/bus/pci/devices") / f"{int(domain, 16):04x}:{address}"
    node = int((device / "numa_node").read_text())
    nodes = Path("/sys/devices/system/node")
    if node < 0 and len(list(nodes.glob("node[0-9]*"))) == 1:
        node = 0
    if node < 0:
        raise ValueError("The kernel does not report this GPU's NUMA node")
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = nodes / f"node{node}/cpu{cpu}/topology"
        if topology.is_dir():
            key = tuple((topology / field).read_text().strip()
                        for field in ("physical_package_id", "core_id"))
            cores.setdefault(key, cpu)
    if len(cores) < 16:
        raise ValueError(f"Only {len(cores)} local physical cores available on node {node}")
    return uuid, name, node, list(cores.values())[:16]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", required=True, help="Physical GPU index or UUID from nvidia-smi")
    cli.add_argument("script", choices=["timing.py", "benchmark.py"])
    cli.add_argument("options", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    if any(opt == "--threads" or opt.startswith("--threads=") for opt in args.options):
        cli.error("The runner supplies --threads 16")
    if not shutil.which("numactl"):
        cli.error("Install numactl to bind CPU cores and host allocations")
    uuid, name, node, cpus = gpu_placement(args.gpu)
    cpu_list = ",".join(map(str, cpus))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="16", MKL_NUM_THREADS="16",
               OMP_PLACES=",".join(f"{{{c}}}" for c in cpus), OMP_PROC_BIND="close",
               OMP_WAIT_POLICY="PASSIVE", OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    env.pop("GOMP_CPU_AFFINITY", None)
    env.pop("KMP_AFFINITY", None)
    print(f"{name} {uuid}, NUMA node {node}, CPU IDs {cpu_list}", file=sys.stderr, flush=True)
    program = Path(__file__).resolve().parents[2] / "scripts" / args.script
    os.execvpe("numactl", ["numactl", f"--physcpubind={cpu_list}", f"--membind={node}",
                           sys.executable, str(program), "--threads", "16", *args.options], env)


if __name__ == "__main__":
    main()
