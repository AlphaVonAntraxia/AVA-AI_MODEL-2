from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

output_path = Path("docs/graphs/system_architecture.png")
output_path.parent.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(14, 11))

ax.set_xlim(0, 14)
ax.set_ylim(0, 12)
ax.axis("off")


def draw_box(x, y, w, h, title, description, color):

    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08",
        facecolor=color,
        edgecolor="#334155",
        linewidth=1.5
    )

    ax.add_patch(box)

    ax.text(
        x + w / 2, y + h * 0.72,
        title,
        ha="center", va="center",
        fontsize=12, fontweight="bold"
    )

    ax.text(
        x + w / 2, y + h * 0.32,
        description,
        ha="center", va="center",
        fontsize=10
    )


def arrow(x1, y1, x2, y2):

    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->",
            color="#475569",
            lw=1.8
        )
    )


ax.text(
    7, 11.65,
    "AVA-AI | System Architecture",
    ha="center",
    fontsize=22,
    fontweight="bold"
)

ax.text(
    7, 11.15,
    "Conceptual overview of application and research components",
    ha="center",
    fontsize=12
)

# Shared data infrastructure

draw_box(
    3.5, 9.4, 7, 1.3,
    "Market Data Infrastructure",
    "S&P 500 Universe | Historical Data | Validation\n"
    "market_data.py | download_universe.py",
    "#E2E8F0"
)

# V2 application branch

draw_box(
    0.5, 7.4, 6, 1.3,
    "V2 Model Pipeline",
    "24 Engineered Features | Random Forest\n"
    "train_model.py | evaluate_models.py",
    "#DBEAFE"
)

draw_box(
    0.5, 5.4, 6, 1.3,
    "Model Registry and Prediction",
    "Trained Models | Metadata | Availability\n"
    "registry.py | predict.py | availability.py",
    "#DBEAFE"
)

draw_box(
    0.5, 3.4, 6, 1.3,
    "Backend Prediction Service",
    "FastAPI Application\n"
    "main.py | prediction_service.py",
    "#DBEAFE"
)

draw_box(
    0.5, 1.4, 6, 1.3,
    "Application Interface",
    "Browser-Based Frontend\n"
    "frontend/index.html",
    "#DBEAFE"
)

# V3 experimental research branch

draw_box(
    7.5, 7.4, 6, 1.3,
    "V3 Research Pipeline",
    "24 vs 32 Features | 1d, 5d, 20d Horizons\n"
    "v3_features.py | v3_forecasting.py",
    "#FFEDD5"
)

draw_box(
    7.5, 5.4, 6, 1.3,
    "Training and Evaluation",
    "Walk-Forward Validation | MAE | RMSE\n"
    "train_v3.py | compare_v3_features.py",
    "#FFEDD5"
)

draw_box(
    7.5, 3.4, 6, 1.3,
    "Research Diagnostics",
    "Feature Importance | Permutation Analysis\n"
    "diagnose_v3_importance.py\n"
    "diagnose_v3_permutation.py",
    "#FFEDD5"
)

draw_box(
    7.5, 1.4, 6, 1.3,
    "Research Documentation",
    "Evaluation CSVs | Performance Graphs\n"
    "Experimental Findings and Limitations",
    "#FFEDD5"
)

# Conceptual connections

arrow(7, 9.4, 3.5, 8.7)
arrow(7, 9.4, 10.5, 8.7)

for x in [3.5, 10.5]:
    arrow(x, 7.4, x, 6.7)
    arrow(x, 5.4, x, 4.7)
    arrow(x, 3.4, x, 2.7)

ax.text(
    3.5, 0.85,
    "V2 APPLICATION BRANCH",
    ha="center",
    fontsize=12,
    fontweight="bold",
    color="#1D4ED8"
)

ax.text(
    10.5, 0.85,
    "V3 EXPERIMENTAL BRANCH",
    ha="center",
    fontsize=12,
    fontweight="bold",
    color="#C2410C"
)

ax.text(
    7, 0.2,
    "Conceptual architecture | V3 remains experimental",
    ha="center",
    fontsize=10,
    color="#64748B"
)

fig.tight_layout()
fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print(f"Architecture diagram saved to: {output_path}")