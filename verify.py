"""Compare a fresh run against the committed metrics, allowing float roundoff."""

import json
import math
import sys
from pathlib import Path


def compare(expected, actual, key="root"):
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"{key}: keys differ")
        for field in expected:
            compare(expected[field], actual[field], f"{key}.{field}")
    elif isinstance(expected, list):
        for i, (left, right) in enumerate(zip(expected, actual, strict=True)):
            compare(left, right, f"{key}[{i}]")
    elif isinstance(expected, float):
        if not math.isclose(expected, actual, abs_tol=1e-8, rel_tol=1e-8):
            raise ValueError(f"{key}: expected {expected}, got {actual}")
    elif expected != actual:
        raise ValueError(f"{key}: expected {expected}, got {actual}")


if __name__ == "__main__":
    compare(
        json.loads(Path("results/metrics.json").read_text()),
        json.loads(Path(sys.argv[1]).read_text()),
    )
    print("All recorded metrics match.")
