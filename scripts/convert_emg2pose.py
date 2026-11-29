#!/usr/bin/env python3
"""Documented adapter boundary for the official emg2pose mini release.

The upstream repository contains the authoritative reader because the archive
layout and label representation are versioned with the benchmark. This script
keeps our internal contract explicit and provides a safe validation command.
"""

import argparse
from pathlib import Path

import numpy as np


def validate_npz(path: Path) -> None:
    data = np.load(path, allow_pickle=False)
    required = {"emg", "pose", "force", "subject"}
    missing = required.difference(data.files)
    if missing:
        raise SystemExit(f"Missing normalized fields: {sorted(missing)}")
    n = len(data["emg"])
    if not all(len(data[key]) == n for key in required):
        raise SystemExit("Normalized arrays have inconsistent lengths")
    print(f"Valid normalized dataset: {n} windows")
    for key in sorted(required):
        print(f"  {key}: shape={data[key].shape}, dtype={data[key].dtype}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", type=Path)
    args = parser.parse_args()
    validate_npz(args.npz)


if __name__ == "__main__":
    main()
