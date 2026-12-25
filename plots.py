"""Results figure for the README and report. Reads results.json (written by compare.py)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
NAMES = ["PID", "PPO (behavior-cloned init only)", "PPO (fine-tuned)"]
LABELS = ["PID", "PPO,\ncopy of PID", "PPO,\nfine-tuned"]
PANELS = [("Failed landings out of 1,000", lambda r: (100 - r["success_rate"]) * 10, "{:.0f}"),
          ("Fuel used (sum of throttle)", lambda r: r["mean_fuel"], "{:.0f}"),
          ("Touchdown speed (m/s)", lambda r: r["mean_abs_vy"], "{:.2f}")]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#bdbdbd"})
res = json.load(open("results.json"))
std, hard = list(res.values())
fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), gridspec_kw={"wspace": 0.18})
for ax, (title, get, fmt) in zip(axes, PANELS):
    top = max(get(s[n]) for s in (std, hard) for n in NAMES)
    for scenario, dx, color, label in ((std, -0.2, BLUE, "Standard"), (hard, 0.2, ORANGE, "Gusts and 2x sensor noise")):
        vals = [get(scenario[n]) for n in NAMES]
        ax.bar(np.arange(3) + dx, vals, 0.37, color=color, label=label)
        for i, v in enumerate(vals):
            ax.text(i + dx, v + top * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(3), LABELS, color=INK)
    ax.set_yticks([])
    ax.tick_params(length=0)
    ax.set_ylim(0, top * 1.15)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.09))
fig.text(0.125, -0.115, "Lower is better in every panel.", color=MUTED, fontsize=9)
os.makedirs("docs", exist_ok=True)
fig.savefig("docs/results.png", dpi=150, bbox_inches="tight", facecolor="white")
