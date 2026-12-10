"""Compute the numerical samples underlying Figure 5."""
import argparse
from pathlib import Path

from figure5_data import write_figure_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    write_figure_data(output)
