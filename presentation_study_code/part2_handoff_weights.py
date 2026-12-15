"""
Part 2b.ii.1: how the weights change between networks, and why warm start
gets stuck. Reads two time-marching runs saved with --save-dir (one warm,
one --no-warm-start) and needs no training.

For every window it computes, from the saved weights:
    weight size    RMS of all 12,736 hidden-layer weights and biases (the 4 x 64
                   tanh layers; the output layer is left out), divided by the RMS
                   of the random network the run started from. 1.0 = "same size as
                   a newly made network".
    saturation     share of hidden units whose tanh input is bigger than 2 in size
                   over the window. There tanh's slope is under 0.07, so almost no
                   gradient gets through: the unit has stopped learning.
    losses         total loss at step 1 (how good the starting guess is), after
                   Adam, and after L-BFGS (the network that gets handed on)
    hand-off error 3D distance from the reference at the window's end

Result (T = 5, 0.25-unit windows, data everywhere, seed 99):
    warm  : weight size 2.09 (t=1), 2.81 (t=2), 3.33 (t=3), 4.13 (t=4), 4.35 (t=4.25),
            then the window 4.25-4.5 fails (ends 2.8 off). Layer 2 saturation
            0% -> 88% by t = 4.25; layers 3-4 at 85-97%, 100% in the failed window.
            Loss at step 1 is ~3x WORSE than random weights (10-17 vs 3-6),
            loss after Adam creeps 1e-6 -> 1.5e-4.
    fresh : weight size back to ~1.2-1.3 at every hand-off, no window fails.
    The hand-off errors (1e-7 to 1e-5) and final losses (1e-10 to 1e-8) give
    NO warning before the failure; the weight size climbs the whole time.

So "stuck in a bad local minimum" is close but the mechanism is more specific:
the copied network is a poor starting guess (it is the previous window's curve
redrawn on the new window), nothing shrinks the weights, they grow every
window, the tanh units saturate, and the network loses the units it can train.

    python part2_handoff_weights.py --warm runs/warm --fresh runs/fresh \\
        --warm-pred runs/pred_warm.csv --fresh-pred runs/pred_fresh.csv --out runs/handoff
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_HIDDEN_ARRAYS = 8    # kernels and biases of the 4 hidden layers (w_0 .. w_7)
ADAM_EPOCHS = 10000    # loss rows after this are L-BFGS steps
SAT = 2.0              # |tanh input| above this counts as saturated
TAU = np.linspace(-1, 1, 1000)   # the network's (scaled) input across a window
COLORS = {"warm": "#c23b8a", "fresh": "#2e9e6b"}


def layer_inputs(weights, tau=TAU):
    """Re-run the network in NumPy and return the input to each tanh layer."""
    h, pre = tau.reshape(-1, 1), []
    for i in range(0, len(weights) - 2, 2):
        z = h @ weights[i] + weights[i + 1]
        pre.append(z)
        h = np.tanh(z)
    return pre


def load(folder, pred_csv=None):
    pred = pd.read_csv(pred_csv) if pred_csv else None
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "window_*.npz"))):
        k = int(os.path.basename(path)[7:9])
        d = np.load(path)
        w_start = [d[f"w_start_{i}"] for i in range(10)]
        w_final = [d[f"w_final_{i}"] for i in range(10)]
        hidden = lambda W: np.concatenate([a.ravel() for a in W[:N_HIDDEN_ARRAYS]])
        losses = pd.read_csv(os.path.join(folder, f"losses_{k:02d}.csv"))
        row = dict(window=k + 1, start=float(d["start"]), handoff_t=float(d["end"]),
                   rms_start=float(np.sqrt(np.mean(hidden(w_start) ** 2))),
                   rms_handoff=float(np.sqrt(np.mean(hidden(w_final) ** 2))),
                   loss_step1=float(losses["total"].iloc[0]),
                   loss_after_adam=float(losses.loc[losses["epoch"] <= ADAM_EPOCHS, "total"].iloc[-1]),
                   loss_final=float(losses["total"].iloc[-1]))
        for j, z in enumerate(layer_inputs(w_final), start=1):
            row[f"saturated_L{j}"] = float((np.abs(z) > SAT).mean())
        if pred is not None:
            row["handoff_err_3d"] = float(pred.loc[pred["window"] == k, "err_3d"].iloc[-1])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--warm", required=True)
    p.add_argument("--fresh", required=True)
    p.add_argument("--warm-pred")
    p.add_argument("--fresh-pred")
    p.add_argument("--out", default="runs/handoff")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    runs = {"warm": load(a.warm, a.warm_pred), "fresh": load(a.fresh, a.fresh_pred)}
    base = runs["warm"]["rms_start"].iloc[0]        # both runs share window 1's random start
    for df in runs.values():
        df["weight_size"] = df["rms_handoff"] / base

    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    for name, df in runs.items():
        c, t = COLORS[name], df["handoff_t"]
        label = "warm start" if name == "warm" else "fresh weights every window"
        axes[0].plot(t, df["weight_size"], "o-", color=c, label=label)
        axes[1].plot(t, df["saturated_L2"] * 100, "o-", color=c, label=f"{label}, layer 2")
        axes[1].plot(t, df["saturated_L4"] * 100, "s--", color=c, alpha=0.6, label=f"{label}, layer 4")
        axes[2].semilogy(t, df["loss_step1"], "^:", color=c, label=f"{label}, step 1")
        axes[2].semilogy(t, df["loss_after_adam"], "o-", color=c, label=f"{label}, after Adam")
        if "handoff_err_3d" in df:
            axes[3].semilogy(t, df["handoff_err_3d"], "o-", color=c, label=label)
    axes[0].axhline(1, color="0.5", ls="--", lw=1)
    axes[0].set_ylabel("hidden-weight RMS\n(1 = new random network)")
    axes[1].set_ylabel("% of units saturated\n(|tanh input| > 2)")
    axes[2].set_ylabel("training loss")
    axes[3].set_ylabel("hand-off error (3D)")
    axes[3].set_xlabel("t at the hand-off")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_title("What passes between windows: warm start vs fresh weights")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "handoff_weights.png"), dpi=150)

    out = pd.concat([df.assign(run=name) for name, df in runs.items()])
    out.to_csv(os.path.join(a.out, "handoff_weights.csv"), index=False)
    cols = ["run", "handoff_t", "weight_size", "saturated_L2", "saturated_L4", "loss_step1",
            "loss_after_adam", "loss_final"] + (["handoff_err_3d"] if "handoff_err_3d" in out else [])
    print(out[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
