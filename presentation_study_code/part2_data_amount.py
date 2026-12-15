"""
Part 2a.i.3 and 2c.ii: how much data does one network need on [0, T]?
(The "sampling table".)

One network on all of [0, T], tuned settings (L-BFGS capped at 5,000), data
spread evenly. Only the amount of data changes, as a % of the RK4 reference
points (one every 1e-4, so 10,001 points on [0, 1], 30,001 on [0, 3]).
Each finished run is appended to the CSV; runs already there are skipped.

Smallest tested % whose relative L2 reaches each level (seed 99):

    T     <=1e-3          <=1e-4           <=1e-5
    1     0.1% (10 pts)   0.1% (10 pts)    0.1% (10 pts)
    1.5   0.1% (15)       0.1% (15)        0.25% (38)
    2     0.1% (20)       0.25% (50)       (none at 5k L-BFGS steps; filled later with longer L-BFGS)
    2.5   1% (250)        none             none
    3     none            none             none      (with data weight 1; see part2_one_network.py)

What it shows:
  * Up to T = 2 data is not the limit: from 0.25% to 20% the error barely moves.
  * Too little fails all at once: 9 points or fewer failed at every T.
  * At T = 2.5 and 3, MORE data does not help (2% to 20% failed at T = 2.5).
    Jumping between success and failure is the signature of training getting
    stuck, not of missing information.
  * Longer L-BFGS (20k to 180k steps) later filled 9 of the 13 empty cells;
    T = 3 at 1e-4 stayed empty until the data-weight-100 fix.

    python part2_data_amount.py --T 1 2 --pct 0.1 0.25 1
    python part2_data_amount.py --T 2 --pct 0.25 --lbfgs 20000 --maxfun 100000
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from core.pinn import Lorenz_PINN_solver

DT = 1e-4
EPOCHS = 10000
COLLOC_PER_T = 2000        # Adam physics points per unit of time
COLLOC_LBFGS_PER_T = 4000  # L-BFGS physics points per unit of time
SCIPY_MAXFUN = 15000       # SciPy's default cap on L-BFGS loss evaluations


def n_reference(T):
    return int(round(T / DT)) + 1


def n_points(pct, T):
    """pct % of the reference points, rounded half up (37.5 -> 38)."""
    return max(1, int(np.floor(pct / 100 * n_reference(T) + 0.5)))


def set_maxfun(maxfun):
    """Raise SciPy's loss-evaluation cap, which otherwise stops L-BFGS near 14,000 steps."""
    import scipy.optimize
    original = scipy.optimize.minimize

    def minimize(*args, options=None, **kw):
        return original(*args, options=dict(options or {}, maxfun=maxfun), **kw)
    scipy.optimize.minimize = minimize


class Pct_Solver(Lorenz_PINN_solver):
    """The base solver with Keras seeding pinned and an exact 100% option."""

    def __init__(self, **kw):
        super().__init__(**kw)
        tf.keras.utils.set_random_seed(self.seed)

    def sample_system(self, dt=DT, n_sample=200):
        current_df = self.lorenz_df.loc[self.lorenz_df["dt"] == dt, ].reset_index(drop=True)
        if n_sample >= len(current_df):
            self.sample_list.append(current_df.copy())   # 100%: every reference point
            return
        super().sample_system(dt, n_sample)              # one point per equal time bin


def run(T, pct, lbfgs=5000, seed=99, epochs=EPOCHS):
    n = n_points(pct, T)
    start = time.time()
    s = Pct_Solver(T=T, dt=[DT], method="rk4", optimizer="adam", learning_rate=1e-2,
                   lbfgs_iters=lbfgs, seed=seed,
                   n_colloc=int(round(COLLOC_PER_T * T)),
                   n_colloc_lbfgs=int(round(COLLOC_LBFGS_PER_T * T)))
    s.pinn_pipeline(dt=DT, n_sample=n, epochs=epochs, print_every=2500)
    df = s.pred_df
    ref_3d = np.sqrt((df[["x_pos", "y_pos", "z_pos"]] ** 2).sum(axis=1))
    return dict(name=f"T{T:g}_pct{pct:g}_lbfgs{lbfgs}_s{seed}", T=T, pct_reference=pct, n_data=n,
                n_reference=n_reference(T), seed=seed, lbfgs_cap=lbfgs,
                rel_l2=float(np.linalg.norm(df["err_3d"]) / np.linalg.norm(ref_3d)),
                max_abs=float(df[["x_err", "y_err", "z_err"]].abs().values.max()),
                final_loss=s.loss_history[-1]["total"],
                lbfgs_steps=len(s.loss_history) - epochs, seconds=round(time.time() - start))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, nargs="+", required=True)
    p.add_argument("--pct", type=float, nargs="+", required=True)
    p.add_argument("--lbfgs", type=int, default=5000)
    p.add_argument("--seed", type=int, nargs="+", default=[99])
    p.add_argument("--maxfun", type=int, default=SCIPY_MAXFUN)
    p.add_argument("--epochs", type=int, default=EPOCHS, help="Adam steps (lower for a quick test)")
    p.add_argument("--out", default="runs/data_amount.csv")
    a = p.parse_args()
    if a.maxfun != SCIPY_MAXFUN:
        set_maxfun(a.maxfun)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    for T in a.T:
        for pct in a.pct:
            for seed in a.seed:
                name = f"T{T:g}_pct{pct:g}_lbfgs{a.lbfgs}_s{seed}"
                if os.path.exists(a.out) and name in set(pd.read_csv(a.out)["name"]):
                    print(f"skip {name} (already in {a.out})")
                    continue
                print(f"=== {name}: {n_points(pct, T)} of {n_reference(T)} points ===", flush=True)
                row = run(T, pct, a.lbfgs, seed, a.epochs)
                print(f"=== {name}: rel L2 {row['rel_l2']:.3e} in {row['seconds']} s ===", flush=True)
                pd.DataFrame([row]).to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)


if __name__ == "__main__":
    main()
