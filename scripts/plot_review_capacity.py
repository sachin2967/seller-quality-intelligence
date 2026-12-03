"""Plot precision at each monthly review budget from the capacity report."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
POLICIES = (
    ("v1_logistic", "v1 logistic (champion)", "#2a78d6", "o"),
    ("default_lightgbm", "Default LightGBM", "#eb6834", "s"),
    ("historical_late_rate", "Late-delivery-rate heuristic", "#1baf7a", "D"),
)
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"


def plot(report, output):
    budgets = [str(b) for b in report["fixed_review_budgets"]]
    by_budget = report["uncertainty"]["by_budget"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    offsets = (-0.22, 0.0, 0.22)
    for (key, label, color, marker), dx in zip(POLICIES, offsets, strict=True):
        for i, budget in enumerate(budgets):
            x = i + dx
            per_window = [
                w["policies"][key][i]["precision_at_k"] for w in report["windows"]
            ]
            ax.scatter(
                [x - 0.06] * len(per_window), per_window, s=10, color=color,
                alpha=0.35, linewidths=0, zorder=2,
            )
            entry = by_budget[budget][key]
            low, high = entry["mean_precision_95"]
            mean = entry["mean_precision"]
            ax.errorbar(
                x + 0.03, mean, yerr=[[mean - low], [high - mean]], fmt=marker,
                color=color, ms=8, mec=SURFACE, mew=2, elinewidth=2, capsize=0,
                zorder=3, label=label if i == 0 else None,
            )
            ax.annotate(
                f"{mean:.2f}", (x + 0.03, high), xytext=(0, 4),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=8.5, color=INK,
            )
    ax.set_xticks(range(len(budgets)), [f"Top {b} sellers / month" for b in budgets])
    ax.set_ylabel("Precision at budget")
    ax.set_ylim(0.3, 1.04)
    ax.set_title(
        "Precision at a fixed monthly review budget, 11 rolling windows (2017-06 to 2018-04)",
        loc="left", fontsize=11, color=INK,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    ax.set_xlabel(
        "Marker: equal-weight monthly mean. Bar: 95% seller-bootstrap interval, draws shared\n"
        "across windows. Faint dots: individual windows. Retrospective ranking only.",
        fontsize=8, color=MUTED, labelpad=10,
    )
    fig.savefig(output, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "reports/rolling_review_capacity.json"
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "docs/images/capacity_precision_at_budget.png",
    )
    args = parser.parse_args()
    plot(json.loads(args.report.read_text(encoding="utf-8")), args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
