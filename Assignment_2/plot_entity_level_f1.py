import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS = Path("results")
es = pd.read_csv(RESULTS / "entity_span_per_entity.tsv", sep="\t")

es.columns = es.columns.str.strip()

plt.figure(figsize=(7, 4.5))
plt.bar(es["Entity"], es["F1%"])
plt.title("Entity-level F1 by entity type (exact span match)")
plt.xlabel("Entity type")
plt.ylabel("F1 (%)")
plt.grid(axis="y", linestyle=":", linewidth=0.7)
plt.ylim(0, max(5, es["F1%"].max() + 5))

# annotate bars
for x, v in zip(es["Entity"], es["F1%"]):
    plt.text(x, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

RESULTS.mkdir(exist_ok=True)
plt.tight_layout()
plt.savefig(RESULTS / "fig_entity_level_f1.png", dpi=300)
plt.savefig(RESULTS / "fig_entity_level_f1.pdf")
print("Saved:", RESULTS / "fig_entity_level_f1.png", "and .pdf")