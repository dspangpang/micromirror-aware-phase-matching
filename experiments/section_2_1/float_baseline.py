"""Compatibility entry point for the baseline subset of the full-area workflow."""

import sys

from run import main

if __name__ == "__main__":
    sys.argv.extend(["--case", "baseline"])
    main()
