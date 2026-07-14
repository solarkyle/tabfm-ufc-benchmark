"""Generate the README figures into results/.

Numbers are taken from the benchmark runs documented in the README
(Results 1-4); the scatter reads data/tabfm_props_test_preds.csv.

Usage: python src/make_figures.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)

# palette (validated: CVD dE 74.6, contrast >= 3:1 on light surface)
BLUE = "#2a78d6"      # TabFM
RED = "#e34948"       # negative / vs-market
GRAY = "#898781"      # naive baseline
LIGHTGRAY = "#c3c2b7" # older baseline
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "font.size": 11,
    "axes.titlesize": 12,
})


def style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------
# Figure 1: capability vs edge (the thesis chart)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
fig.suptitle("TabFM on UFC: real skill against baselines, no edge against the market",
             fontsize=14, fontweight="bold", x=0.02, ha="left")

# left: error reduction vs best available baseline (positive = better)
skill = [
    ("Strike totals\nvs old bespoke model", 54.3),
    ("Strike totals\nvs naive (composed)", 34.0),
    ("Strike rate / min\nvs naive", 14.7),
    ("Fight duration\nvs naive", 4.5),
    ("Moneyline Brier\nvs tuned 5-model ensemble", 2.1),
    ("Takedowns\nvs naive", -4.5),
]
ax = axes[0]
labels = [s[0] for s in skill][::-1]
vals = np.array([s[1] for s in skill])[::-1]
colors = [BLUE if v >= 0 else RED for v in vals]
bars = ax.barh(labels, vals, color=colors, height=0.62, zorder=3)
for b, v in zip(bars, vals):
    xoff = 1.0 if v >= 0 else -1.0
    ax.text(v + xoff, b.get_y() + b.get_height() / 2, f"{v:+.1f}%",
            va="center", ha="left" if v >= 0 else "right",
            fontsize=10, color=INK, fontweight="bold")
ax.axvline(0, color=AXIS, linewidth=1)
ax.set_xlim(-14, 64)
ax.set_title("Skill: error reduction vs baseline", loc="left", color=INK2)
ax.set_xlabel("% lower error (MAE / Brier), chronological held-out test")
style(ax, grid_axis="x")

# right: flat-stakes ROI vs 21-book consensus close
ax = axes[1]
edges = ["edge > 2%\n(291 bets)", "edge > 5%\n(271 bets)", "edge > 8%\n(246 bets)"]
roi = [-19.1, -20.0, -19.0]
bars = ax.bar(edges, roi, color=RED, width=0.5, zorder=3)
for b, v in zip(bars, roi):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=10, color="white", fontweight="bold")
ax.axhline(0, color=AXIS, linewidth=1)
ax.axhline(-4.8, color=GRAY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)
ax.text(0.02, -6.2, "random betting into the vig (~-5%)",
        ha="left", va="top", fontsize=9, color=INK2, zorder=5,
        transform=ax.get_yaxis_transform())
ax.set_ylim(-26, 3)
ax.set_title("Edge: flat-stakes ROI vs closing line", loc="left", color=INK2)
ax.set_ylabel("ROI, 332 matched fights")
ax.text(0.0, 0.02, "optimal market/model blend weight: 0% model",
        transform=ax.transAxes, fontsize=9.5, color=INK2, style="italic")
style(ax)

fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(OUT, "capability_vs_edge.png"), dpi=160)
plt.close(fig)

# ------------------------------------------------------------------
# Figure 2: props regression MAE, small multiples (own scales)
# ------------------------------------------------------------------
panels = [
    ("Sig-strike rate (per min)", [("TabFM", 1.98, BLUE), ("naive", 2.32, GRAY)]),
    ("Sig-strike totals (composed)", [("TabFM", 26.6, BLUE), ("naive", 40.3, GRAY),
                                      ("old model", 58.2, LIGHTGRAY)]),
    ("Takedowns", [("TabFM", 1.14, BLUE), ("naive", 1.09, GRAY)]),
    ("Fight duration (seconds)", [("TabFM", 295, BLUE), ("naive", 309, GRAY)]),
]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.4))
fig.suptitle("Props regression: test MAE by target (726 fighter-rows, fights since 2025-07-01)",
             fontsize=13, fontweight="bold", x=0.02, ha="left")
for ax, (title, rows) in zip(axes, panels):
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]
    bars = ax.bar(names, vals, color=cols, width=0.55, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:g}",
                ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK2)
    ax.tick_params(axis="x", labelsize=9.5)
    style(ax)
fig.tight_layout(rect=(0, 0, 1, 0.90))
fig.savefig(os.path.join(OUT, "props_mae.png"), dpi=160)
plt.close(fig)

# ------------------------------------------------------------------
# Figure 3: predicted vs actual sig-strike totals (scatter)
# ------------------------------------------------------------------
df = pd.read_csv(os.path.join(ROOT, "data", "tabfm_props_test_preds.csv"))
y, p = df["y_sig_total"].to_numpy(), df["p_sig_total"].to_numpy()
mae = float(np.mean(np.abs(y - p)))
r = float(np.corrcoef(y, p)[0, 1])

fig, ax = plt.subplots(figsize=(6.4, 5.6))
lim = float(max(y.max(), p.max())) * 1.04
ax.plot([0, lim], [0, lim], color=AXIS, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
ax.scatter(p, y, s=16, color=BLUE, alpha=0.45, linewidths=0, zorder=3)
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.set_xlabel("predicted significant strikes (composed: rate x predicted duration)")
ax.set_ylabel("actual significant strikes")
ax.set_title("TabFM strike-total predictions vs reality",
             loc="left", fontsize=13, fontweight="bold")
ax.text(0.02, 0.945, f"n = {len(df)}   MAE = {mae:.1f}   r = {r:.2f}",
        transform=ax.transAxes, fontsize=10.5, color=INK2)
ax.text(0.60, 0.06, "dashed line = perfect prediction",
        transform=ax.transAxes, fontsize=9, color=INK2)
style(ax, grid_axis="both")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "props_scatter.png"), dpi=160)
plt.close(fig)

print(f"wrote 3 figures to {OUT}  (scatter: MAE {mae:.2f}, r {r:.3f})")
