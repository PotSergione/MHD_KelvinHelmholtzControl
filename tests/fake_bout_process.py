#!/usr/bin/env python3
"""Small subprocess implementing the BOUT-Control protocol for tests."""

from __future__ import annotations

import argparse
import sys
from array import array
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", dest="directory", required=True, type=Path)
    args = parser.parse_args()
    values = array("d", range(4))
    for step in range(4):
        temporary = args.directory / "observation.bin.tmp"
        with temporary.open("wb") as stream:
            values.tofile(stream)
        temporary.replace(args.directory / "observation.bin")
        final = " final=1" if step == 3 else ""
        print(f"BOUT_CONTROL_READY step={step} time={step / 10}{final}", flush=True)
        if final:
            return 0
        line = sys.stdin.readline()
        if not line:
            return 0
        increment = float(line)
        values = array("d", (value + increment for value in values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
