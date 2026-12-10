"""Compute the numerical samples underlying Figure 5."""
import argparse
from pathlib import Path

from generate import write_samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    samples = output / "samples.csv"
    write_samples(samples)
    published = Path(__file__).resolve().parents[2] / "source-data/figure5_samples.csv"
    if samples.read_bytes() != published.read_bytes():
        raise ValueError("Digital samples differ from the registered values")
