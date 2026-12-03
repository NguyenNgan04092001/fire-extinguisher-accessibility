from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CSV_PATH = Path("results/weight_experiment/selected_alpha.csv")
OUT_DIR = Path("results/weight_experiment/figures")

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load results
df = pd.read_csv(CSV_PATH)

# Use only 50 repeated CV experiments
df = df[df["seed"].between(1000, 1049)].copy()
df["alpha"] = df["alpha"].round(1)

# Count selected alpha values
alphas = np.round(np.arange(0, 1.1, 0.1), 1)

counts = pd.crosstab(
    df["alpha"],
    df["method"]
).reindex(
    index=alphas,
    columns=["M2", "M3"],
    fill_value=0
)

# Plot
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 12

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(len(alphas))
width = 0.35

bars_m2 = ax.bar(
    x - width / 2,
    counts["M2"],
    width,
    label="M2",
    color="#4472C4"
)

bars_m3 = ax.bar(
    x + width / 2,
    counts["M3"],
    width,
    label="M3",
    color="#ED7D31"
)

# Add values above nonzero bars
for bars in [bars_m2, bars_m3]:
    for bar in bars:
        height = bar.get_height()

        if height > 0:
            ax.annotate(
                f"{int(height)}",
                xy=(
                    bar.get_x() + bar.get_width() / 2,
                    height
                ),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10
            )

ax.set_xlabel(r"Весовой коэффициент $\alpha$")
ax.set_ylabel("Частота выбора")

ax.set_xticks(x)
ax.set_xticklabels([
    f"{a:.1f}".replace(".", ",")
    for a in alphas
])

ax.set_ylim(0, 165)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

# Save figures
fig.savefig(
    OUT_DIR / "alpha_frequency.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUT_DIR / "alpha_frequency.svg",
    bbox_inches="tight"
)

plt.show()

print(counts)