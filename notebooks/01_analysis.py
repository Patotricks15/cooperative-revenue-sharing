# %% [markdown]
# # Cooperative revenue sharing: analysis
#
# **The game is simulated.** No real dataset exists for this problem. Every price, capacity,
# cost, demand and overhead below is an assumption chosen to illustrate the solution concepts.
# The results describe the model, not a real consortium.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cooperative_revenue_sharing.game import default_game, retail_heavy_game
from cooperative_revenue_sharing.simulate import (
    analyze,
    grid_least_core,
    monte_carlo,
    sweep_overhead,
    sweep_partner_cost,
)

FIG = Path("../reports/figures")
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

# %% [markdown]
# ## 1. Base game and the two solution concepts

# %%
base = default_game()
print("Partners:", base.players)
print("Market price:", base.market.price, "| overhead per extra member:", base.market.overhead_per_extra_member)
res = analyze(base)
print(f"Grand coalition value v(N) = {res['grand_value']:.2f}")
print(f"Least-core epsilon = {res['least_core_eps']:.3f} -> core nonempty: {res['core_nonempty']}")
print("Shapley value in core:", res["shapley_in_core"], "| nucleolus in core:", res["nucleolus_in_core"])

table = pd.DataFrame({
    "Shapley": res["shapley"],
    "Nucleolus": res["nucleolus"],
    "Core min": {p: b[0] for p, b in res["core_bounds"].items()},
    "Core max": {p: b[1] for p, b in res["core_bounds"].items()},
})
table

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(table))
w = 0.27
ax.bar(x - w, table["Shapley"], w, label="Shapley")
ax.bar(x, table["Nucleolus"], w, label="Nucleolus")
lo = table["Core min"].values
hi = table["Core max"].values
ax.errorbar(x + w, (lo + hi) / 2, yerr=(hi - lo) / 2, fmt="o", color="k", capsize=5,
            label="Core range (min-max)")
ax.set_xticks(x, table.index)
ax.set_ylabel("Allocated value")
ax.set_title("Base game: Shapley and nucleolus lie inside the core ranges")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "base_allocations.png", dpi=150)
plt.show()

# %% [markdown]
# ## 2. Scenario comparison: a retail-heavy consortium with an empty core

# %%
rh = analyze(retail_heavy_game())
print(f"Retail-heavy: least-core epsilon = {rh['least_core_eps']:.3f} -> core nonempty: {rh['core_nonempty']}")
print("Shapley in core:", rh["shapley_in_core"], "| nucleolus in core:", rh["nucleolus_in_core"])
pd.DataFrame({"Shapley": rh["shapley"], "Nucleolus": rh["nucleolus"]})

# %% [markdown]
# ## 3. Sweep: coordination overhead

# %%
overheads = np.arange(0, 11, 1.0)
oh = pd.DataFrame(sweep_overhead(base, overheads)).set_index("parameter")
oh[["least_core_eps", "core_nonempty", "shapley_in_core", "shapley_Fabricante", "shapley_Fornecedor",
    "shapley_Distribuidora", "shapley_Varejista"]]

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(oh.index, oh["least_core_eps"], "o-")
ax1.axhline(0, color="k", lw=0.8, ls="--")
ax1.set_xlabel("Overhead per extra member")
ax1.set_ylabel("Least-core epsilon (<= 0 means core nonempty)")
ax1.set_title("Core stays nonempty as overhead grows")
for p in base.players:
    ax2.plot(oh.index, oh[f"shapley_{p}"], "o-", label=p)
ax2.set_xlabel("Overhead per extra member")
ax2.set_ylabel("Shapley value")
ax2.set_title("Shapley allocation vs overhead")
ax2.legend()
fig.tight_layout()
fig.savefig(FIG / "overhead_sweep.png", dpi=150)
plt.show()

# %% [markdown]
# ## 4. Sweep: Fornecedor unit cost

# %%
costs = np.round(np.arange(1.5, 10.0, 0.5), 2)
cs = pd.DataFrame(sweep_partner_cost(base, "Fornecedor", costs)).set_index("parameter")
cs[["least_core_eps", "core_nonempty", "shapley_in_core", "shapley_Fabricante", "shapley_Fornecedor"]]

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for p in base.players:
    ax1.plot(cs.index, cs[f"shapley_{p}"], "o-", label=p)
ax1.set_xlabel("Fornecedor unit cost")
ax1.set_ylabel("Shapley value")
ax1.set_title("Shapley shares as Fornecedor's cost rises")
ax1.legend()
ax2.plot(cs.index, cs["least_core_eps"], "o-", color="C3")
ax2.axhline(0, color="k", lw=0.8, ls="--")
ax2.set_xlabel("Fornecedor unit cost")
ax2.set_ylabel("Least-core epsilon")
ax2.set_title("Core becomes empty at high cost")
fig.tight_layout()
fig.savefig(FIG / "cost_sweep.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5. Grid: least-core epsilon over cost and overhead

# %%
grid = pd.DataFrame(grid_least_core(base, "Fornecedor",
                                    np.arange(1.5, 10.0, 1.0), np.arange(0, 11, 2.0)))
heat = grid.pivot(index="overhead", columns="unit_cost", values="least_core_eps")
fig, ax = plt.subplots(figsize=(8, 4.8))
im = ax.imshow(heat.values, origin="lower", aspect="auto", cmap="RdYlGn_r")
ax.set_xticks(range(heat.shape[1]), [f"{c:.1f}" for c in heat.columns])
ax.set_yticks(range(heat.shape[0]), [f"{o:.0f}" for o in heat.index])
ax.set_xlabel("Fornecedor unit cost")
ax.set_ylabel("Overhead per extra member")
ax.set_title("Least-core epsilon (green: core nonempty)")
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        ax.text(j, i, f"{heat.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="epsilon")
fig.tight_layout()
fig.savefig(FIG / "epsilon_grid.png", dpi=150)
plt.show()

# %% [markdown]
# ## 6. Monte Carlo over random consortia (assumed parameter ranges)

# %%
mc = pd.DataFrame(monte_carlo(n_games=300, seed=2026))
summary = {
    "games": len(mc),
    "core nonempty (%)": 100 * mc["core_nonempty"].mean(),
    "Shapley in core (%)": 100 * mc["shapley_in_core"].mean(),
    "Shapley in core | core nonempty (%)": 100 * mc.loc[mc["core_nonempty"], "shapley_in_core"].mean(),
}
pd.Series(summary, name="value")

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.hist(mc["least_core_eps"], bins=30, color="C0")
ax1.axvline(0, color="k", ls="--")
ax1.set_xlabel("Least-core epsilon")
ax1.set_ylabel("Games")
ax1.set_title("Distribution of least-core epsilon")
rates = mc.groupby(pd.cut(mc["overhead"], bins=4))[["core_nonempty", "shapley_in_core"]].mean() * 100
rates.index = [f"{iv.left:.0f}-{iv.right:.0f}" for iv in rates.index]
rates.plot.bar(ax=ax2, rot=0)
ax2.set_xlabel("Overhead per extra member (bin)")
ax2.set_ylabel("% of games")
ax2.set_title("Core and Shapley-in-core rates by overhead")
fig.tight_layout()
fig.savefig(FIG / "monte_carlo.png", dpi=150)
plt.show()
