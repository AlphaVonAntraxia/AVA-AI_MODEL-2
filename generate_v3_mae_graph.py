import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Load actual V3 comparison results
csv_path = Path("data/v3_feature_comparison_summary.csv")
output_path = Path("docs/graphs/v3_mae_comparison.png")

with csv_path.open("r", newline="", encoding="utf-8") as file:
    results = list(csv.DictReader(file))

horizons = ["1d", "5d", "20d"]
feature_sets = ["baseline_24", "expanded_32"]

baseline_mae = []
expanded_mae = []
naive_mae = []

for horizon in horizons:
    rows = [r for r in results if r["horizon"] == horizon]

    baseline_mae.append(
        float(next(r["MAE"] for r in rows if r["feature_set"] == "baseline_24")) * 100
    )
    expanded_mae.append(
        float(next(r["MAE"] for r in rows if r["feature_set"] == "expanded_32")) * 100
    )
    naive_mae.append(float(rows[0]["naive_MAE"]) * 100)

x = np.arange(len(horizons))
width = 0.24

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(x - width, baseline_mae, width, label="Baseline (24 features)")
ax.bar(x, expanded_mae, width, label="Expanded (32 features)")
ax.bar(x + width, naive_mae, width, label="Naive zero-return baseline")

ax.set_title("AVA-AI V3: MAE Comparison Across Forecast Horizons")
ax.set_xlabel("Forecast Horizon")
ax.set_ylabel("Mean Absolute Error (%)")
ax.set_xticks(x)
ax.set_xticklabels(horizons)
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(output_path, dpi=300)
plt.close(fig)

print(f"Graph successfully saved to: {output_path}")