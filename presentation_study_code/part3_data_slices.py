"""
Part 3a and 3b: which part of the window is most important to sample, and
does seeing one wing flip let the network predict the next?

One PINN on a window [t0, t0 + T] with a fixed small amount of data (a % of
the RK4 reference points in the window) placed in one of these layouts:

    even         uniform: spread evenly over the window (bin midpoints)
    random       uniform random times (np.random.default_rng(seed))
    early        first third         late         back third
    middle       middle third        middle_half  middle half (0.25-0.75; added
    first_half   first half                       here, not run yet)
    second_half  back half

For t0 > 0 the network trains in local time s = t - t0 on [0, T], starting
from the exact RK4 state at t0 as its hard initial condition. The Lorenz
equations do not depend on t, so this is the same problem as [t0, t0 + T].

Settings: 4 x 64 tanh, Adam 1e-2 for 10,000 steps (cosine decay), L-BFGS up
to 5,000, seed 99, physics on the whole window, output scaling from the
reference path on the window, hard initial condition.

Results, relative L2 over the window (bold = under 1e-4 in the report):

  [0, 1]   10 or 25 points:  every layout with data before t ~ 0.5 works (2-4e-6);
           back third and back half fail (0.75) at both amounts. They miss the
           big first swing (t ~ 0.2-0.5, x up to 20, z up to 48).
  [0, 2]   20 / 50 points: first half works at both (9.3e-5 / 2.6e-5); uniform
           works at 20 (4.9e-5) but fails at 50; first third gets 5.1e-4 at 50
           (close, but over 1e-4). Everything with no data before the first flip (t = 0.513)
           fails. Seeing the flip is necessary but not enough.
  [13, 15] two flips (13.549, 14.335), 20 / 50 points: ONLY uniform (1.3e-5 at 50)
           and random (9.1e-6 at 20) work. Layouts that see only flip 1 fail
           (0.76) and do not even reproduce flip 1: near the flip the path passes
           within 0.56 of the z-axis, where x = y = 0 with z decaying is ALSO an
           exact solution of the equations. The physics loss is happy there and
           the network settles on it.
  Answer: no, observing one flip does not predict the next. Data must cover
  each flip; with several flips, spread the data over the whole window or use
  short windows with data in each (time-marching).

    python part3_data_slices.py --T 2 --pct 0.25 --layout first_half --out runs/slices
    python part3_data_slices.py --t0 13 --T 2 --pct 0.25 --layout even --out runs/slices
    python part3_data_slices.py --plot runs/slices/results.csv --t0 13 --T 2 --flips 13.549 14.335 --out runs/slices
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

LAYOUTS = ["even", "random", "early", "middle", "late", "first_half", "second_half"]   # the 7 that were run
EXTRA_LAYOUTS = ["middle_half"]                                                         # in the outline, not run yet
LABELS = {"even": "uniform (spread evenly)", "random": "random", "early": "first third",
          "middle": "middle third", "late": "back third", "first_half": "first half",
          "second_half": "back half", "middle_half": "middle half"}
# Each layout's slice of the window, as fractions of T
SEGMENTS = {"even": (0, 1), "early": (0, 1 / 3), "middle": (1 / 3, 2 / 3), "late": (2 / 3, 1),
            "first_half": (0, .5), "second_half": (.5, 1), "middle_half": (.25, .75)}
DT = 1e-4


def layout_times(layout, n, T, seed=99):
    """Target times (local, in [0, T]) for n points in a layout."""
    if layout == "random":
        return np.sort(np.random.default_rng(seed).random(n)) * T
    a, b = SEGMENTS[layout]
    a, b = a * T, b * T
    return a + (np.arange(n) + 0.5) * (b - a) / n


def layout_indices(layout, n, T, seed=99):
    """Reference row indices: the first reference time at or after each target."""
    t = np.arange(int(round(T / DT)) + 1) * DT
    return np.unique(np.searchsorted(t, layout_times(layout, n, T, seed) - 1e-12))


def state_at(t0):
    """RK4 reference state at t0, from (1, 1, 1), dt = 1e-4 (same arithmetic as Lorenz)."""
    from core.lorenz import rk4_state_at
    return rk4_state_at(t0, DT)


def run(t0, T, pct, layout, seed=99, epochs=10000, lbfgs=5000, out="runs"):
    import tensorflow as tf
    from core.pinn import Lorenz_PINN_solver, DTYPE

    class Location_Solver(Lorenz_PINN_solver):
        def __init__(self, layout, n_data, **kw):
            super().__init__(**kw)
            tf.keras.utils.set_random_seed(self.seed)  # pin Keras init too
            self.layout, self.n_data = layout, n_data

        def sample_system(self, dt=DT, n_sample=None):
            ref = self.lorenz_df.loc[self.lorenz_df["dt"] == dt].reset_index(drop=True)
            idx = layout_indices(self.layout, self.n_data, self.T, self.seed)
            self.sample_list.append(ref.iloc[idx].reset_index(drop=True))

        def prepare_training_data(self, dt=DT):
            super().prepare_training_data(dt)
            ref = self.lorenz_df.loc[self.lorenz_df["dt"] == dt, ["x_pos", "y_pos", "z_pos"]]
            self.state_mean = tf.constant(ref.mean().values.reshape(1, 3), dtype=DTYPE)
            self.state_std = tf.constant(ref.std().values.reshape(1, 3), dtype=DTYPE)

    n_ref = int(round(T / DT)) + 1
    n_data = int(round(n_ref * pct / 100))
    x0, y0, z0 = state_at(t0) if t0 > 0 else (1., 1., 1.)
    tag = f"t{t0:g}-{t0 + T:g}" if t0 > 0 else f"T{T:g}"
    name = f"{tag}_pct{pct:g}_{layout}"
    os.makedirs(out, exist_ok=True)
    start = time.time()
    s = Location_Solver(layout, n_data, dt=[DT], method="rk4", optimizer="adam",
                        learning_rate=1e-2, lbfgs_iters=lbfgs, T=T, seed=seed,
                        x0=x0, y0=y0, z0=z0)
    s.pinn_pipeline(dt=DT, epochs=epochs, print_every=5000)
    p = s.pred_df
    ref3 = np.sqrt((p[["x_pos", "y_pos", "z_pos"]] ** 2).sum(axis=1))
    t_s = s.sample_list[0]["t"].values
    row = dict(name=name, t0=t0, T=T, layout=layout, pct_reference=pct, n_data=len(t_s),
               n_reference=n_ref, t_first=round(t0 + t_s[0], 4), t_last=round(t0 + t_s[-1], 4),
               max_gap=float(np.diff(np.r_[0, t_s, T]).max()),
               rel_l2=float(np.linalg.norm(p["err_3d"]) / np.linalg.norm(ref3)),
               max_abs=float(p[["x_err", "y_err", "z_err"]].abs().values.max()),
               final_loss=s.loss_history[-1]["total"],
               lbfgs_steps=len(s.loss_history) - s.first_stage_epochs,
               seed=seed, seconds=round(time.time() - start))
    out_p = p[["t", "x_pos", "y_pos", "z_pos", "x_pinn", "y_pinn", "z_pinn"]].copy()
    out_p["t"] = out_p["t"] + t0
    out_p.iloc[::10].to_csv(os.path.join(out, f"pred_{name}.csv"), index=False, float_format="%.10g")
    with open(os.path.join(out, f"row_{name}.json"), "w") as f:
        json.dump(row, f)
    csv = os.path.join(out, "results.csv")
    pd.DataFrame([row]).to_csv(csv, mode="a", header=not os.path.exists(csv), index=False)
    print(json.dumps(row))
    return row


def plot(csv, t0, T, out, flips=(), ref_x_csv=None, pct_show=0.25):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv)
    df = df[(df["t0"] == t0) & (df["T"] == T)] if "t0" in df else df[df["T"] == T]
    df = df[df["layout"].isin(LAYOUTS)]   # the plot has one row per layout that was run
    n_ref = int(round(T / DT)) + 1
    pcts = sorted(df["pct_reference"].unique())
    colors = {pcts[0]: "tab:blue", pcts[-1]: "tab:orange"}
    win = f"[{t0:g}, {t0 + T:g}]"

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 6.6))
    ys = np.arange(len(LAYOUTS))[::-1]
    for k, pct in enumerate(pcts):
        sub = df[df["pct_reference"] == pct].set_index("layout")
        n = int(sub["n_data"].iloc[0])
        y = [ys[LAYOUTS.index(l)] + (0.15 if k == 0 else -0.15) for l in sub.index]
        ax.scatter(sub["rel_l2"], y, s=80, color=colors[pct], zorder=3,
                   label=f"{pct:g}% of reference ({n} pts)")
    ax.set_xscale("log")
    ax.set_xlim(5e-7, 2)
    ax.axvline(1e-4, color="gray", ls="--", lw=1)
    ax.set_yticks(ys, [LABELS[l] for l in LAYOUTS])
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(axis="x", ls=":", color="gray")
    for y in ys:
        ax.axhline(y, color="0.9", lw=1, zorder=0)
    ax.set_xlabel(f"relative L2 error over all of {win} (dashed: 1e-4 target)", fontsize=11)
    ax.set_title(f"Error by where the data sits (one network, t in {win})")
    ax.legend(loc="lower center")

    # right panel: where the pct_show points sit, over the reference x(t)
    n_show = int(round(n_ref * pct_show / 100))
    for l in LAYOUTS:
        t = t0 + layout_indices(l, n_show, T) * DT
        ax2.vlines(t, ys[LAYOUTS.index(l)] - 0.12, ys[LAYOUTS.index(l)] + 0.12,
                   color="tab:orange", lw=1.2)
    ax2.set_yticks(ys, [LABELS[l] for l in LAYOUTS])
    ax2.tick_params(axis="y", labelsize=12)
    ax2.set_ylim(-0.5, len(LAYOUTS) - 0.5)
    ax2.set_xlim(t0, t0 + T)
    ax2.set_xlabel("t")
    axr = ax2.twinx()
    if ref_x_csv:
        r = pd.read_csv(ref_x_csv)
        r = r[(r["t"] >= t0 - 1e-9) & (r["t"] <= t0 + T + 1e-9)]
        xc = "x" if "x" in r else "x_pos"
        axr.plot(r["t"], r[xc], color="0.7", lw=1.2, zorder=0)
        axr.axhline(0, color="0.85", lw=0.8, zorder=0)
    axr.set_ylabel("reference x(t)", color="gray")
    for i, tf_ in enumerate(flips):
        ax2.axvline(tf_, color="tab:red", ls="--", lw=1.2)
        ax2.text(tf_, len(LAYOUTS) - 0.48, f" flip {i + 1}\n t ≈ {tf_:.3f}", color="tab:red",
                 va="top", ha="left", fontsize=10)
    ax2.set_title(f"Where the {pct_show:g}% data points sit (gray: reference x, red: x flips sign)")
    fig.suptitle(f"One network on {win}: same amount of data, different places. "
                 f"Data = {pcts[0]:g}% or {pcts[-1]:g}% of the {n_ref:,} RK4 reference points",
                 fontsize=13)
    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"location_t{t0:g}-{t0 + T:g}.png")
    fig.savefig(path, dpi=120)
    print("saved", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--t0", type=float, default=0.0)
    p.add_argument("--T", type=float, default=2.0)
    p.add_argument("--pct", type=float, default=0.25)
    p.add_argument("--layout", choices=LAYOUTS + EXTRA_LAYOUTS)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--lbfgs", type=int, default=5000)
    p.add_argument("--epochs", type=int, default=10000, help="Adam steps (lower for a quick test)")
    p.add_argument("--out", default="runs")
    p.add_argument("--plot", metavar="CSV")
    p.add_argument("--flips", type=float, nargs="*", default=[])
    p.add_argument("--ref-x", help="CSV with columns t and x (or x_pos) for the gray reference curve")
    a = p.parse_args()
    if a.plot:
        plot(a.plot, a.t0, a.T, a.out, a.flips, a.ref_x)
    else:
        run(a.t0, a.T, a.pct, a.layout, a.seed, epochs=a.epochs, lbfgs=a.lbfgs, out=a.out)
