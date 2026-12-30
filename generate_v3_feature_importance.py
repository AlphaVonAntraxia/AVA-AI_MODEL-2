import csv
from pathlib import Path

import matplotlib.pyplot as plt

csv_path = Path("data/v3_feature_importance.csv")
output_path = Path("docs/graphs/v3_feature_importance.png")

# Load feature importance data
with csv_path.open("r", newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

# Focus on the 1-day horizon, final training fold
selected = [
    row for row in rows
    if row["horizon"] == "1d" and row["fold"] == "5"
]

# Sort by importance
selected.sort(
    key=lambda row: float(row["importance"]),
    reverse=True
)

features = [row["feature"] for row in selected]
importance = [float(row["importance"]) for row in selected]

# Plot
fig, ax = plt.subplots(figsize=(11, 8))

ax.barh(features[::-1], importance[::-1])

ax.set_title("AVA-AI V3: Feature Importance (1-Day Horizon, Fold 5)")
ax.set_xlabel("Random Forest Feature Importance")
ax.set_ylabel("Input Features")
ax.grid(axis="x", alpha=0.3)

fig.tight_layout()
fig.savefig(output_path, dpi=300)
plt.close(fig)

print(f"Graph successfully saved to: {output_path}")
print(f"Features plotted: {len(features)}")