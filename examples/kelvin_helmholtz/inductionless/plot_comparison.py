"""Plot matched PPO/PID medians and pointwise bootstrap intervals for Figure 2."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_pair(case: Path):
    traces = []
    for controller in ("ppo", "pid"):
        path, = (case / controller).glob("episode-*/applied_control.csv")
        data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
        if "curl_j_cross_b_l2" not in data.dtype.names:
            raise ValueError(f"{path} lacks the solver's Lorentz-curl diagnostic")
        traces.append(np.column_stack([data[key] for key in
                      ("time", "interaction_parameter", "curl_j_cross_b_l2")]))
    # An early threshold crossing ends the paired observation period for this case.
    length = min(map(len, traces))
    ppo, pid = (trace[:length] for trace in traces)
    if not length or not np.allclose(ppo[:, 0], pid[:, 0], rtol=0, atol=1e-10):
        raise ValueError(f"Empty or misaligned output times in {case}")
    values = np.stack((ppo[:, 1:], pid[:, 1:]), axis=1)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite diagnostic in {case}")
    return ppo[:, 0], values


def plot_comparison(root: Path, *, squared_curl: bool = False) -> None:
    with (root / "cases.tsv").open(newline="") as manifest:
        pairs = [read_pair(root / f"case-{row['case_id']}")
                 for row in csv.DictReader(manifest, delimiter="\t")]
    times = max((pair[0] for pair in pairs), key=len)
    values = np.full((len(pairs), len(times), 2, 2), np.nan)
    for i, (t, pair) in enumerate(pairs):
        if not np.allclose(times[:len(t)], t, rtol=0, atol=1e-10):
            raise ValueError("Case output times differ")
        values[i, :len(t)] = pair

    values[..., 1] **= 2  # Square each case before computing the paired statistics.
    stem = "figure-2-squared-curl" if squared_curl else "figure-2"
    curl_label = r"$\|\nabla\times(J\times B)\|_{L^2}^{2}$"

    counts = np.isfinite(values[:, :, 0, 0]).sum(axis=0)
    stats = np.empty((len(times), 2, 2, 3))  # time, controller, quantity, median/lo/hi
    with (root / f"{stem}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time", "paired_cases", "controller", "N_median", "N_lo90", "N_hi90",
                         "curl_l2_squared_median", "curl_l2_squared_lo90", "curl_l2_squared_hi90"))
        for i, n in enumerate(counts):
            sample = values[:, i]
            sample = sample[np.isfinite(sample[:, 0, 0])]
            # Identical draws across both controllers, quantities, and times with the same pairs.
            indices = np.random.default_rng(0).integers(n, size=(2000, n))
            medians = np.median(sample[indices], axis=1)
            stats[i, :, :, 0] = np.median(sample, axis=0)
            stats[i, :, :, 1:] = np.moveaxis(np.quantile(medians, [0.05, 0.95], axis=0), 0, -1)
            for j, label in enumerate(("PPO", "PID")):
                writer.writerow((times[i], n, label, *stats[i, j].ravel()))

    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(12, 2.8), constrained_layout=True)
    for k, (axis, ylabel) in enumerate(zip(axes, (r"$N(t)=12a(t)^2$", curl_label))):
        for j, (label, color) in enumerate((("PPO", "black"), ("PID", "#cc701a"))):
            median, low, high = stats[:, j, k, :].T
            axis.plot(times, median, color=color, label=label)
            axis.fill_between(times, low, high, color=color, alpha=0.18)
        axis.set(xlabel=r"$t^{*}$", ylabel=ylabel)
        axis.set_axisbelow(True)
        axis.grid(True, color="0.88", linewidth=0.6)
        axis.margins(x=0)
    for suffix in ("png", "pdf"):
        fig.savefig(root / f"{stem}.{suffix}", dpi=1200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--squared-curl", action="store_true",
                        help="Use the alternate output name figure-2-squared-curl.")
    args = parser.parse_args()
    plot_comparison(args.root, squared_curl=args.squared_curl)
