import csv
from pathlib import Path

import matplotlib.pyplot as plt

csv_path = Path("data/v3_feature_comparison_folds.csv")
output_path = Path("docs/graphs/v3_fold_performance.png")

with csv_path.open("r", newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

horizons = ["1d", "5d", "20d"]

feature_sets = {
    "baseline_24": "Baseline (24 features)",
    "expanded_32": "Expanded (32 features)"
}

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, horizon in zip(axes, horizons):

    for feature_set, label in feature_sets.items():

        selected = [
            row for row in rows
            if row["horizon"] == horizon
            and row["feature_set"] == feature_set
        ]

        selected.sort(key=lambda row: int(row["fold"]))

        folds = [int(row["fold"]) for row in selected]
        mae = [float(row["MAE"]) * 100 for row in selected]

        ax.plot(
            folds,
            mae,
            marker="o",
            linewidth=2,
            markersize=6,
            label=label
        )

    ax.set_title(f"{horizon} Forecast Horizon")
    ax.set_xlabel("Evaluation Fold")
    ax.set_ylabel("Mean Absolute Error (%)")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

fig.suptitle(
    "AVA-AI V3: Fold-by-Fold Model Performance",
    fontsize=16
)

fig.tight_layout()
fig.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Graph successfully saved to: {output_path}")