"""
Part 3c: the pictures behind "which part to sample" and "does one flip
predict the next". No training: everything comes from the RK4 reference.

    flips.png          x(t), y(t), z(t) on [0, 20] with a dashed line at every wing flip
    attractor_3d.png   the path in 3D coloured by time, flips marked
    slices_<window>.png  for a window such as [0, 2] or [13, 15]: where each data
                       layout puts its points, over the reference x(t) in the background
    slices_<window>.gif  (--gif) the same, animated: the path is drawn left to right and
                       each layout's points light up as the path reaches them

A wing flip is when x changes sign: the path crosses from one butterfly wing
(around C- = (-8.49, -8.49, 27)) to the other (C+). On [0, 20] there are 6:

    flip   t        moves to
    1      0.513    left  (x < 0)
    2      13.549   right
    3      14.335   left
    4      17.243   right
    5      18.072   left
    6      18.850   right

After flip 1 the path loops on the left wing for ~13 time units, each loop a
little wider, until one passes close enough to the z-axis to be thrown across.
Near flip 2 the path passes within 0.56 of the z-axis, where x = y = 0 is also
an exact solution, which is why partial data on [13, 15] fails.

    python part3_flip_charts.py --out runs/flips
    python part3_flip_charts.py --out runs/flips --window 13 15 --pct 0.25 --gif
"""

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

from core.lorenz import Lorenz, wing_flips
from part3_data_slices import LAYOUTS, LABELS, layout_indices, DT


def reference(T):
    lz = Lorenz(T=T, dt=[DT], method="rk4")
    lz.lorenz_pipeline()
    return lz.lorenz_df.reset_index(drop=True)


def plot_flips(ref, flips, out):
    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for ax, v, col in zip(axs, ["x", "y", "z"], ["#1f77b4", "#2ca02c", "#d62728"]):
        ax.plot(ref["t"], ref[f"{v}_pos"], color=col, lw=1)
        for k, f in enumerate(flips):
            ax.axvline(f, color="0.35", ls="--", lw=0.9, label="wing flip (x changes sign)" if k == 0 else None)
        ax.set_ylabel(f"{v}(t)")
        ax.grid(alpha=0.3)
    for f in flips:
        axs[0].text(f, 1.01, f"{f:.3f}", transform=axs[0].get_xaxis_transform(), rotation=90,
                    va="bottom", ha="center", fontsize=8)
    axs[0].legend(loc="lower left", fontsize=9)
    axs[-1].set_xlabel("t")
    axs[0].set_title("Lorenz RK4 reference with its wing flips", pad=34)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "flips.png"), dpi=150)
    plt.close(fig)


def plot_attractor(ref, flips, out):
    d = ref.iloc[::20]
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(d["x_pos"], d["y_pos"], d["z_pos"], c=d["t"], cmap="viridis", s=1)
    at = ref.set_index(ref["t"].round(4)).loc[np.round(flips, 4)]
    ax.scatter(at["x_pos"], at["y_pos"], at["z_pos"], color="orange", edgecolors="k", s=40, label="wing flips")
    c = np.sqrt(8 / 3 * 27)
    ax.scatter([c, -c], [c, -c], [27, 27], marker="X", color="crimson", s=80, label="fixed points C+ and C-")
    fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1).set_label("t")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("The attractor, coloured by time")
    fig.savefig(os.path.join(out, "attractor_3d.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_slices(ref, flips, t0, t1, pct, out, gif=False):
    """Where each layout's data points sit in [t0, t1], over x(t)."""
    T = t1 - t0
    win = ref[(ref["t"] >= t0 - 1e-9) & (ref["t"] <= t1 + 1e-9)]
    n = int(round((int(round(T / DT)) + 1) * pct / 100))
    ys = np.arange(len(LAYOUTS))[::-1]
    pts = {l: t0 + layout_indices(l, n, T) * DT for l in LAYOUTS}
    in_win = [f for f in flips if t0 <= f <= t1]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    axr = ax.twinx()
    axr.plot(win["t"], win["x_pos"], color="0.75", lw=1.2, zorder=0)
    axr.axhline(0, color="0.85", lw=0.8)
    axr.set_ylabel("reference x(t)", color="gray")
    lines = {}
    for l in LAYOUTS:
        lines[l] = ax.vlines(pts[l], ys[LAYOUTS.index(l)] - 0.15, ys[LAYOUTS.index(l)] + 0.15,
                             color="tab:orange", lw=1.3)
    for f in in_win:
        ax.axvline(f, color="tab:red", ls="--", lw=1.2)
        ax.text(f, len(LAYOUTS) - 0.45, f" flip t = {f:.3f}", color="tab:red", va="top", fontsize=9)
    ax.set_yticks(ys, [LABELS[l] for l in LAYOUTS])
    ax.set_ylim(-0.5, len(LAYOUTS) - 0.4)
    ax.set_xlim(t0, t1)
    ax.set_xlabel("t")
    ax.set_title(f"Where the data sits on [{t0:g}, {t1:g}]: {n} points ({pct:g}% of the reference) per layout")
    fig.tight_layout()
    tag = f"{t0:g}-{t1:g}"
    fig.savefig(os.path.join(out, f"slices_{tag}.png"), dpi=150)

    if gif:
        # Animate: draw x(t) up to time s, and show only the points before s
        for l in LAYOUTS:
            lines[l].remove()
        axr.lines[0].set_data([], [])
        marks = {l: ax.vlines([], 0, 0, color="tab:orange", lw=1.3) for l in LAYOUTS}
        frames = np.linspace(t0, t1, 120)

        def update(s):
            part = win[win["t"] <= s]
            axr.lines[0].set_data(part["t"], part["x_pos"])
            for l in LAYOUTS:
                tt = pts[l][pts[l] <= s]
                y = ys[LAYOUTS.index(l)]
                marks[l].set_segments([[(v, y - 0.15), (v, y + 0.15)] for v in tt])
            return list(marks.values())

        anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
        anim.save(os.path.join(out, f"slices_{tag}.gif"), writer=animation.PillowWriter(fps=15), dpi=80)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, default=20.0, help="length of the reference path")
    p.add_argument("--window", type=float, nargs=2, action="append",
                   help="window(s) for the slice plot, e.g. --window 0 2 --window 13 15")
    p.add_argument("--pct", type=float, default=0.25)
    p.add_argument("--gif", action="store_true")
    p.add_argument("--out", default="runs/flips")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ref = reference(a.T)
    flips = wing_flips(ref["t"].values, ref["x_pos"].values)
    print("wing flips at t =", np.round(flips, 3))
    plot_flips(ref, flips, a.out)
    plot_attractor(ref, flips, a.out)
    for t0, t1 in (a.window or [(0.0, 2.0), (13.0, 15.0)]):
        plot_slices(ref, flips, t0, t1, a.pct, a.out, a.gif)
    print(f"saved to {a.out}/")


if __name__ == "__main__":
    main()
