import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

csv_path = Path("data/v3_feature_comparison_summary.csv")
output_path = Path("docs/graphs/v3_directional_accuracy.png")

with csv_path.open("r", newline="", encoding="utf-8") as file:
    results = list(csv.DictReader(file))

horizons = ["1d", "5d", "20d"]

baseline = []
expanded = []

for horizon in horizons:
    rows = [r for r in results if r["horizon"] == horizon]

    baseline.append(
        float(next(r["directional_accuracy"]
                   for r in rows if r["feature_set"] == "baseline_24")) * 100
    )

    expanded.append(
        float(next(r["directional_accuracy"]
                   for r in rows if r["feature_set"] == "expanded_32")) * 100
    )

x = np.arange(len(horizons))
width = 0.32

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(x - width / 2, baseline, width, label="Baseline (24 features)")
ax.bar(x + width / 2, expanded, width, label="Expanded (32 features)")

ax.axhline(50, linestyle="--", label="50% reference")

ax.set_title("AVA-AI V3: Directional Accuracy Comparison")
ax.set_xlabel("Forecast Horizon")
ax.set_ylabel("Directional Accuracy (%)")
ax.set_xticks(x)
ax.set_xticklabels(horizons)
ax.set_ylim(0, 65)
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(output_path, dpi=300)
plt.close(fig)

print(f"Graph successfully saved to: {output_path}")