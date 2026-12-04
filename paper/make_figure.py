"""Render the manuscript figure from the archived operating points and injections."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def table(name):
    with (HERE.parent / "resultados" / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    policies = table("politicas.csv")
    levels = table("por_snr.csv")
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, (trade, sensitivity) = plt.subplots(1, 2, figsize=(7.9, 3.35),
                                              layout="constrained")
    datasets = [("turbo_dense", "Exploratory scans", "#305d88", "o"),
                ("turbo_holdout", "Held-out scans", "#a44028", "s")]
    for name, label, color, marker in datasets:
        rows = [r for r in policies if r["pipeline"] == name and r["day"] == "all"
                and r["policy"] in {"spatial", "union"}]
        rows.sort(key=lambda r: int(r["flagged"]))
        x = [100 * float(r["review_reduction"]) for r in rows]
        y = [100 * float(r["retained_cond"]) for r in rows]
        trade.plot(x, y, color=color, marker=marker, markersize=4, label=label)
        index = next(i for i,r in enumerate(rows) if r["db"] == "3.0")
        trade.scatter(x[index], y[index], s=90, facecolor="none", edgecolor=color, zorder=4)
        snrs = (4, 8, 12, 24, 64, 160)
        fractions = []
        for snr in snrs:
            trials = [r for r in levels if r["pipeline"] == name and r["policy"] == "union"
                      and r["db"] == "3.0" and int(r["snr"]) == snr
                      and r["kind"] in {"target", "leak10"}]
            fractions.append(100 * sum(int(r["kept"]) for r in trials)
                             / sum(int(r["injected"]) for r in trials))
        sensitivity.plot(snrs, fractions, marker=marker, color=color, markersize=4)
    trade.set(xlabel="Initial target hits flagged (%)", ylabel="Detected protected tracks retained (%)",
              ylim=(57, 104), title="a   Effect of the coincidence threshold")
    trade.legend(loc="lower left", frameon=False, fontsize=8)
    sensitivity.set(xscale="log", xlabel="Nominal injected track S/N", ylabel="All protected injections recovered (%)",
                    ylim=(-5, 105), title="b   Recovery after search and triage")
    sensitivity.set_xticks(snrs, labels=[str(x) for x in snrs])
    sensitivity.minorticks_off()
    for ax in (trade, sensitivity):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
    fig.savefig(HERE / "retention.pdf")


if __name__ == "__main__":
    main()
