import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

csv_path = Path("data/v3_feature_comparison_folds.csv")
output_path = Path("docs/graphs/v3_walk_forward_validation.png")

with csv_path.open("r", newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

folds = [
    row for row in rows
    if row["horizon"] == "1d"
    and row["feature_set"] == "baseline_24"
]

folds.sort(key=lambda row: int(row["fold"]))

fig, ax = plt.subplots(figsize=(12, 6))

# One-row gap for the 1-day forecasting horizon
gap = 1

for i, row in enumerate(folds):
    train_rows = int(row["train_rows"])
    test_rows = int(row["test_rows"])

    ax.barh(i, train_rows, left=0,
            height=0.55, color="steelblue")

    ax.barh(i, gap, left=train_rows,
            height=0.55, color="gray")

    ax.barh(i, test_rows, left=train_rows + gap,
            height=0.55, color="darkorange")

    ax.text(train_rows / 2, i,
            f"{train_rows} training rows",
            ha="center", va="center",
            color="white", fontsize=10)

    ax.text(train_rows + gap + test_rows / 2, i,
            f"{test_rows} test",
            ha="center", va="center",
            color="white", fontsize=9)

ax.set_yticks(range(len(folds)))
ax.set_yticklabels([f"Fold {row['fold']}" for row in folds])
ax.invert_yaxis()

ax.set_title("AVA-AI V3: Expanding Window Walk-Forward Validation")
ax.set_xlabel("Chronological Observation Index")
ax.set_ylabel("Evaluation Fold")

ax.legend(handles=[
    Patch(color="steelblue", label="Training window"),
    Patch(color="gray", label="1-day separation gap"),
    Patch(color="darkorange", label="Testing window")
], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)

ax.grid(axis="x", alpha=0.25)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Graph successfully saved to: {output_path}")
print(f"Evaluation folds plotted: {len(folds)}")