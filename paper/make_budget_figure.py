"""Plot review budget and end-to-end recovery from the saved per-scan rankings."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
with (here.parent / "resultados/fracionarias/review_budgets.csv").open() as f:
    budgets = list(csv.DictReader(f))

fig, ax = plt.subplots(figsize=(6.4, 2.8), layout="constrained")
for method, label, color in [("turbo", "turboSETI + 3 dB", "#a44028"),
                              ("tracks", "Track search + contrast", "#305d88")]:
    days = {}
    for r in budgets:
        if r["method"] == method:
            days.setdefault(r["day"], {})[int(r["budget"])] = int(r["protected_kept"])
    x, y = [], []
    for limit in range(max(max(v) for v in days.values()) + 1):
        x.append(sum(min(limit, max(v)) for v in days.values()))
        y.append(sum(v[min(limit, max(v))] for v in days.values()))
    ax.plot(x, y, color=color, linewidth=2.0, linestyle="--" if method == "turbo" else "-",
            label=label, zorder=3 if method == "turbo" else 2)
    ax.scatter(x[-1], y[-1], color=color, zorder=4)
    ax.annotate(f"{y[-1]}/288", (x[-1], y[-1]), xytext=(6, -4), textcoords="offset points",
                color=color, fontsize=9)
ax.set(xlabel="Hits inspected across three scans", ylabel="Protected injections reviewed",
       xlim=(-3, 230), ylim=(-4, 182))
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=.22)
fig.savefig(here / "review-budget.pdf")
