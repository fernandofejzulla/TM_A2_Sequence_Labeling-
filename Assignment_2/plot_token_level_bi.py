import pandas as pd
import matplotlib.pyplot as plt 
from pathlib import Path

RESULTS = Path("results")
tl = pd.read_csv(RESULTS / "token_level_BI_per_entity.tsv", sep="\t")

tl.columns = tl.columns.str.strip()
tl["Tag"] = tl["Tag"].astype(str).str.strip()

pivot = tl.pivot(index="Entity", columns="Tag", values="F1%")
for col in ["B", "I"]:
    if col not in pivot.columns:
        pivot[col] = 0.0
# Order columns B then I
pivot = pivot[["B", "I"]].sort_index()

ax = pivot.plot(kind="bar", figsize=(8, 4.8))
ax.set_title("Token-level F1 by entity type (B vs I labels)")
ax.set_xlabel("Entity type")
ax.set_ylabel("F1 (%)")
ax.grid(axis="y", linestyle=":", linewidth=0.7)
ax.legend(title="Tag", loc="upper left", frameon=False)

# annotate bars
for p in ax.patches:
    height = p.get_height()
    if height > 0:
        ax.annotate(f"{height:.1f}",
                    (p.get_x() + p.get_width()/2., height),
                    ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", fontsize=8)

plt.tight_layout()
plt.savefig(RESULTS / "fig_token_level_B_vs_I.png", dpi=300)
plt.savefig(RESULTS / "fig_token_level_B_vs_I.pdf")
print("Saved:", RESULTS / "fig_token_level_B_vs_I.png", "and .pdf")