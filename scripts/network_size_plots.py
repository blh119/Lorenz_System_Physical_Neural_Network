"""Plots and tables for network_size.py runs.

    python network_size_plots.py <runs folder> <output folder> [horizon folder]

The horizon folder (optional) holds the earlier pred_T*_s99.csv files, used
for the equation-residual check on the original failed T = 3 run.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "lines.linewidth": 2, "legend.frameon": False})
TARGET = 1e-4


def lorenz_rhs(X):
    x, y, z = X.T
    return np.stack([10 * (y - x), 28 * x - y - x * z, x * y - 8 / 3 * z], 1)


def residual_from_pred(path):
    """|dX/dt - f(X)| along a saved prediction, by central differences."""
    d = pd.read_csv(path)
    t = d["t"].values
    X = d[["x_pinn", "y_pinn", "z_pinn"]].values
    r = np.linalg.norm(np.gradient(X, t, axis=0) - lorenz_rhs(X), axis=1)
    return t, r, d["err_3d"].values, np.linalg.norm(lorenz_rhs(d[["x_pos", "y_pos", "z_pos"]].values), axis=1)


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def main(runs, out, horizon=None):
    os.makedirs(out, exist_ok=True)
    rows = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(runs, "*.csv")))
                      if not f.endswith(("_losses.csv", "_pred.csv"))], ignore_index=True)
    cols = ["name", "T", "layers", "units", "n_weights", "lr", "early_boost", "init_from",
            "full_rel_l2", "full_max_abs", "data_after_adam", "physics_after_adam", "loss_after_adam",
            "final_data", "final_physics", "final_loss", "resid_rms", "lbfgs_steps", "seconds"]
    cols[7:7] = ["w_data", "warmup", "causal_eps", "seed", "epochs"]
    rows = rows[[c for c in cols if c in rows]].sort_values(["T", "name"])
    rows["init_from"] = rows["init_from"].fillna("").map(lambda p: os.path.basename(str(p)))
    rows.to_csv(os.path.join(out, "network_size_summary.csv"), index=False)

    # 2. where the T = 3 error appears during training (snapshots)
    titles = {"T3_4x64": "4×64 network", "T3_4x128": "4×128 network", "T3_8x64": "8×64 network",
              "T3_wdata100": "4×64, data weight 100"}
    for name, what in titles.items():
        p = os.path.join(runs, f"{name}_snapshots.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        t, ref, steps = d["t"], d["ref"], d["steps"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        pick = [s for s in [500, 1000, 1250, 1500, 2000, 10000] if s in set(steps)]
        pick.append(int(steps[-1]))
        for k, st in enumerate(dict.fromkeys(pick)):
            i = int(np.where(steps == st)[0][0])
            lab = f"step {st}" if st <= int(d["first_stage_epochs"]) else f"end (step {st})"
            e = np.linalg.norm(d["pred"][i] - ref, axis=1)
            axes[0].plot(t, np.maximum(e, 1e-6), color=C[k % len(C)], label=lab, lw=1.6)
        axes[0].set_yscale("log")
        axes[0].set_xlabel("t")
        axes[0].set_title(f"T = 3, {what}\nerror along the path during training", loc="left")
        axes[0].legend(fontsize=8, ncol=2)
        e_all = np.linalg.norm(d["pred"] - ref[None], axis=2)
        ref_norm = np.linalg.norm(ref)
        axes[1].plot(steps, np.linalg.norm(e_all, axis=1) / ref_norm, color=C[0])
        axes[1].axvspan(0, 1000, color=C[3], alpha=0.12)
        axes[1].axvspan(1000, 2000, color=C[1], alpha=0.10)
        axes[1].text(30, 0.04, "data only", transform=axes[1].get_xaxis_transform(), ha="center",
                     va="bottom", fontsize=8, color=INK2)
        axes[1].text(1420, 0.04, "physics\nramps in", transform=axes[1].get_xaxis_transform(),
                     ha="center", va="bottom", fontsize=8, color=INK2)
        axes[1].axvline(int(d["first_stage_epochs"]), color=INK2, ls=":", lw=1)
        axes[1].set_yscale("log")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("training step (Adam, then L-BFGS after the dotted line)")
        axes[1].set_title("\nrelative L2 error over [0, 3]", loc="left")
        save(fig, os.path.join(out, f"snapshots_{name}.png"))

    # 3. equation residual along the original failed T = 3 path vs T = 2.5
    if horizon:
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        for k, (f, lab) in enumerate([("pred_T2.5_s99.csv", "T = 2.5 (worked)"),
                                      ("pred_T3_s99.csv", "T = 3 (failed)")]):
            path = os.path.join(horizon, f)
            if os.path.exists(path):
                t, r, _, fref = residual_from_pred(path)
                ax.plot(t, r, color=C[k], label=lab, lw=1.4)
        ax.plot(t, fref, color=INK2, lw=1, ls="--", label="size of dX/dt on the true path")
        ax.set_yscale("log")
        ax.set_xlabel("t")
        ax.set_ylabel("|dX/dt − f(X)|")
        ax.set_title("How well each one-network path obeys the Lorenz equations", loc="left")
        ax.legend(fontsize=8)
        save(fig, os.path.join(out, "residual_original_T3.png"))

    # 4. T = 3 with a better start, error along the path
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    variants = [("T3_4x64", "as before"),
                ("T3_4x64_fromT1", "started from the T = 1 network"),
                ("T3_4x64_lr1e-3", "learning rate 1e-3"),
                ("T3_wdata100_lr1e-3", "data weight 100, learning rate 1e-3"),
                ("T3_wdata100", "data weight 100"),
                ("T3_wdata100_s7", "data weight 100, seed 7")]
    for k, (name, lab) in enumerate(variants):
        p = os.path.join(runs, f"{name}_pred.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        rel = rows.loc[rows["name"] == name, "full_rel_l2"]
        lab += f"  (rel. L2 {rel.iloc[0]:.1e})" if len(rel) else ""
        ax.plot(d["t"], np.maximum(d["err_3d"], 1e-8), color=C[k], label=lab, lw=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("t")
    ax.set_ylabel("3D distance from the reference")
    ax.set_title("T = 3, one 4×64 network: what fixes it", loc="left")
    ax.legend(fontsize=8)
    save(fig, os.path.join(out, "correct_start_T3.png"))

    plot_longest_T(rows, runs, out, horizon)


def plot_longest_T(rows, runs, out, horizon=None, stuck=(6, 7)):
    """Error vs T for one network: data weight 1 (earlier runs) vs data weight 100."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    if horizon and os.path.exists(os.path.join(horizon, "stage1_full_data.csv")):
        old = pd.read_csv(os.path.join(horizon, "stage1_full_data.csv"))
        for k, seed in enumerate([99, 7]):
            o = old[old["seed"] == seed].sort_values("T")
            ax.plot(o["T"], o["full_rel_l2"], color=C[0], marker="o", ms=6 if seed == 99 else 4,
                    lw=1.5 if seed == 99 else 0.8, alpha=1 if seed == 99 else 0.5,
                    label="data weight 1" if seed == 99 else None)
    w = rows[(rows.get("w_data", 1) == 100) & (rows["lr"] == 1e-2) & (rows["epochs"] == 10000)
             & (rows["lbfgs_steps"] <= 5000) & (rows["layers"] == 4) & (rows["units"] == 64)]
    for seed, mk in [(99, "s"), (7, "D")]:
        o = w[w["seed"] == seed].sort_values("T")
        ax.plot(o["T"], o["full_rel_l2"], color=C[1], marker=mk, ms=7, lw=1.5 if seed == 99 else 0,
                label=f"data weight 100, seed {seed}", mec="white")
    more = rows[rows["name"].str.contains("_more|lbfgs20k") & (rows.get("w_data", 1) == 100)]
    if len(more):
        more = more.sort_values("full_rel_l2").groupby(["T", "seed"]).head(1)  # last round per run
        ax.scatter(more["T"], more["full_rel_l2"], s=70, facecolor="none", edgecolor=C[2], lw=2,
                   label="data weight 100, longer L-BFGS", zorder=4)
    for T in stuck:
        ax.annotate("stuck", (T, 0.5), color=C[1], ha="center", fontsize=8,
                    xytext=(T, 0.5), arrowprops=None)
        ax.plot([T], [0.5], marker="x", color=C[1], ms=8)
    ax.axhline(TARGET, color=INK2, ls="--", lw=1)
    ax.text(5.6, TARGET * 0.6, "1e-4 target", color=INK2, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("T (length of [0, T])")
    ax.set_ylabel("relative L2 error")
    ax.set_title("One 4×64 network over [0, T]", loc="left")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[1]
    ok = rows[(rows["full_rel_l2"] < TARGET) & (rows.get("w_data", 1) == 100)].sort_values(["T", "full_rel_l2"])
    best = ok.groupby("T").head(1).iloc[-1] if len(ok) else None
    p = os.path.join(runs, f"{best['name']}_pred.csv") if best is not None else ""
    if os.path.exists(p):
        d = pd.read_csv(p)
        for k, v in enumerate("xyz"):
            ax.plot(d["t"], d[f"{v}_pos"], color=C[k], lw=2.2, alpha=0.35)
            ax.plot(d["t"], d[f"{v}_pinn"], color=C[k], lw=1.1, ls="--", label=v)
        ax.set_xlabel("t")
        ax.set_title(f"T = {best['T']:g}, seed {int(best['seed'])} (rel. L2 {best['full_rel_l2']:.1e}):"
                     " reference (wide) vs PINN (dashed)", loc="left", fontsize=9)
        ax.legend(fontsize=8, ncol=3, loc="upper right")
    save(fig, os.path.join(out, "longest_T.png"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
