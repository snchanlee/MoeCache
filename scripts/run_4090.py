"""Compatibility entry point retained for previous RTX 4090 commands."""

import sys
from pathlib import Path

# Allow direct execution from a checkout, including from another directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moecache.cli.run_gpu import gpu_placement as _gpu_placement, main


def gpu_placement(gpu):
    uuid, _, node, cores = _gpu_placement(gpu)
    return uuid, node, cores


if __name__ == "__main__":
    main()
