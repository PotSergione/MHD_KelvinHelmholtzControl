"""Plot growth-rate summaries produced by the KH stability commands."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("growth_rates.png"))
    parser.add_argument("--title", default="Kelvin-Helmholtz growth rates")
    args = parser.parse_args(argv)

    import matplotlib.pyplot as plt
    import pandas as pd

    figure, axis = plt.subplots(figsize=(6, 4))
    for path in args.summaries:
        frame = pd.read_csv(path)
        required = {"k_delta", "growth_rate_delta"}
        missing = required.difference(frame.columns)
        if missing:
            parser.error(f"{path} is missing columns: {', '.join(sorted(missing))}")
        axis.plot(frame["k_delta"], frame["growth_rate_delta"], label=path.stem)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xlabel(r"$k\delta$")
    axis.set_ylabel(r"$\mathrm{Im}(\omega)\delta$")
    axis.set_title(args.title)
    axis.grid(alpha=0.3)
    if len(args.summaries) > 1:
        axis.legend()
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200)
    print(f"saved={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
