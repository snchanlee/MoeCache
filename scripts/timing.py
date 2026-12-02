"""Compatibility entry point for packaged timing calibration."""

import sys
from pathlib import Path

# Allow direct execution from a checkout, including from another directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moecache.cli.timing import main

if __name__ == "__main__":
    main()
