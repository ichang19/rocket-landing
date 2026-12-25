"""Side-by-side landing animation from replays.json (written by record.py) -> docs/landing.gif"""
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

K = int(sys.argv[1]) if len(sys.argv) > 1 else 2          # which scenario
rep = json.load(open("replays.json"))["replays"][K]
STEP, HOLD, DT = 2, 15, 0.05
runs = [("PID", rep["PID"], "#257de0"), ("PPO (reinforcement learning)", rep["PPO"], "#f47230")]
n = max(len(r["frames"]) for _, r, _ in runs)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.2), dpi=100)
fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.05, wspace=0.05)
W, H = fig.canvas.get_width_height()
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "10", "-i", "-",
                       "-vf", "split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                       "docs/landing.gif"], stdin=subprocess.PIPE)
for f in list(range(0, n, STEP)) + [n - 1] * HOLD:
    for ax, (name, r, color) in zip(axes, runs):
        F = r["frames"]; i = min(f, len(F) - 1); x, y, th, thr, gim = F[i][:5]; done = i == len(F) - 1
        ax.clear(); ax.set_xlim(-18, 18); ax.set_ylim(-3, 56); ax.set_aspect("equal"); ax.axis("off")
        ax.axhspan(-3, 0, color="#e3e3e3"); ax.plot([-5, 5], [0, 0], color="#008a17", lw=5, solid_capstyle="butt")
        ax.plot([p[0] for p in F[:i + 1]], [p[1] + 3 for p in F[:i + 1]], color=color, lw=1.2, alpha=0.5)
        up, side = np.array([np.sin(th), np.cos(th)]), np.array([np.cos(th), -np.sin(th)]); base = np.array([x, y])
        if not done and thr > 0.02:
            d = np.array([np.sin(th + gim), np.cos(th + gim)])
            ax.add_patch(plt.Polygon([base + 0.7 * side, base - 0.7 * side, base - d * 6 * thr], color="#f2a600", lw=0))
        ax.add_patch(plt.Polygon([base - side, base + side, base + side + 4.6 * up, base + 6.2 * up, base - side + 4.6 * up], color="#333333", lw=0))
        ax.set_title(name, fontsize=13, fontweight="bold", color=color)
        fuel = sum(p[3] for p in F[:i + 1])
        ax.text(-17, 53, f"{(i + 1) * DT:4.1f} s\nfuel {fuel:.0f}", va="top", fontsize=11, color="#333333")
        if done:
            ax.text(17, 53, f"landed\n{r['vy']:.2f} m/s" if r["success"] else "failed", va="top", ha="right", fontsize=11, color="#333333")
    fig.canvas.draw(); ff.stdin.write(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes())
ff.stdin.close(); ff.wait()
