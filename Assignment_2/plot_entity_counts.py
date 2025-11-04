import json, matplotlib.pyplot as plt
from pathlib import Path

# Load counts
data = json.load(open("results/entity_token_counts.json"))
entities = list(data.keys())
counts = list(data.values())

plt.figure(figsize=(6,4))
plt.bar(entities, counts)
plt.title("Entity frequency distribution in the dataset")
plt.xlabel("Entity type")
plt.ylabel("Token count")
plt.grid(axis='y', linestyle=":", linewidth=0.7)

for x, v in zip(entities, counts):
    plt.text(x, v + max(counts)*0.01, str(v), ha='center', va='bottom', fontsize=9)

Path("results").mkdir(exist_ok=True)
plt.tight_layout()
plt.savefig("results/entity_frequency.png", dpi=300)
plt.savefig("results/entity_frequency.pdf")
print("Saved entity frequency plot!")