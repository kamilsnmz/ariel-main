import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# 1. SET YOUR LOG FOLDER
# =========================
logs_dir = Path("__data__/draft_version/logs")
out_dir = logs_dir.parent / "plots_from_logs"
out_dir.mkdir(exist_ok=True, parents=True)

# =========================
# 2. LOAD ALL FITNESS FILES
# =========================
files = sorted(logs_dir.glob("fitness_history_seed_*.csv"))

if not files:
    raise FileNotFoundError(f"No fitness_history_seed_*.csv files found in {logs_dir}")

dfs = []
for f in files:
    df = pd.read_csv(f)

    # Extract seed from filename: fitness_history_seed_42.csv -> 42
    seed = f.stem.split("_")[-1]
    df["seed"] = int(seed)

    dfs.append(df)

all_df = pd.concat(dfs, ignore_index=True)

# Optional: sort to make plotting nicer
all_df = all_df.sort_values(["mode", "seed", "generation"])

# =========================
# 3. PLOT SEED 42 ONLY
# =========================
seed42_df = all_df[all_df["seed"] == 42]

plt.figure(figsize=(8, 5))
for mode, g in seed42_df.groupby("mode"):
    plt.plot(g["generation"], g["best_fitness"], linewidth=2, label=mode)

plt.xlabel("Generation")
plt.ylabel("Best fitness")
plt.title("Fitness history for seed 42")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "fitness_seed_42.png", dpi=300)
plt.close()

# =========================
# 4. MEAN + SHADED STD ACROSS ALL SEEDS
# =========================
plt.figure(figsize=(8, 5))

mean_df = (
    all_df.groupby(["mode", "generation"])["best_fitness"]
    .agg(["mean", "std"])
    .reset_index()
)

for mode, g in mean_df.groupby("mode"):
    plt.plot(g["generation"], g["mean"], linewidth=2.5, label=f"{mode} mean")
    plt.fill_between(
        g["generation"],
        g["mean"] - g["std"],
        g["mean"] + g["std"],
        alpha=0.2
    )

plt.xlabel("Generation")
plt.ylabel("Best fitness")
plt.title("Mean fitness across 5 seeds")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "fitness_mean_std_5seeds.png", dpi=300)
plt.close()

# =========================
# 5. ALL SEEDS TOGETHER, ONE FIGURE FOR SEARCH
# =========================
search_df = all_df[all_df["mode"] == "SEARCH"]

plt.figure(figsize=(8, 5))
for seed, g in search_df.groupby("seed"):
    plt.plot(g["generation"], g["best_fitness"], linewidth=1.5, alpha=0.8, label=f"Seed {seed}")

plt.xlabel("Generation")
plt.ylabel("Best fitness")
plt.title("SEARCH fitness across all seeds")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "search_all_seeds.png", dpi=300)
plt.close()

# =========================
# 6. ALL SEEDS TOGETHER, ONE FIGURE FOR APPROACH
# =========================
approach_df = all_df[all_df["mode"] == "APPROACH"]

plt.figure(figsize=(8, 5))
for seed, g in approach_df.groupby("seed"):
    plt.plot(g["generation"], g["best_fitness"], linewidth=1.5, alpha=0.8, label=f"Seed {seed}")

plt.xlabel("Generation")
plt.ylabel("Best fitness")
plt.title("APPROACH fitness across all seeds")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "approach_all_seeds.png", dpi=300)
plt.close()

# =========================
# 7. OPTIONAL: ALL SEEDS + BOTH MODES IN ONE FIGURE
# =========================
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for seed, g in search_df.groupby("seed"):
    axes[0].plot(g["generation"], g["best_fitness"], linewidth=1.2, alpha=0.8, label=f"Seed {seed}")
axes[0].set_title("SEARCH")
axes[0].set_xlabel("Generation")
axes[0].set_ylabel("Best fitness")
axes[0].grid(True, alpha=0.3)

for seed, g in approach_df.groupby("seed"):
    axes[1].plot(g["generation"], g["best_fitness"], linewidth=1.2, alpha=0.8, label=f"Seed {seed}")
axes[1].set_title("APPROACH")
axes[1].set_xlabel("Generation")
axes[1].grid(True, alpha=0.3)

handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.05))
plt.tight_layout()
plt.savefig(out_dir / "search_approach_all_seeds_combined.png", dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved plots to: {out_dir}")