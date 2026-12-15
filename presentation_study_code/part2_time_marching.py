"""
Part 2b: more than one network (time-marching), warm start vs fresh start.

Why it works: one network over a long chaotic window gets stuck (T = 3 fails
with the default weights even with data everywhere). Time-marching splits
[0, T] into short windows and trains one network per window, in order. Each
window is a short problem like T = 1, which we already solve to ~1e-6. The
window's starting point is the previous window's predicted END STATE, built in
exactly with the hard initial condition, so the path is continuous.

Two things can pass from one window to the next:
    1. the end state (always)
    2. the weights (warm start, on by default): the new network starts as a
       copy of the previous trained one instead of from random weights

Results:
    T = 3, 1-unit windows, data everywhere          1.8e-6  (one network: ~0.5)
    T = 5, 1-unit windows, data everywhere          2.6e-6
    T = 5, warm vs fresh, 3 seeds (2% data)         fresh is better on every
        statistic: loss at step 1 2.1 vs 6.7, after Adam 1.2e-5 vs 1.1e-4,
        hand-off error 3.8e-6 vs 1.2e-5, same time per window (~15 min)
    T = 20, warm start                              breaks at t = 4.3 (0.25-unit
        windows), t = 11.6 (1-unit), t = 18 (0.5-unit)
    T = 20, fresh start                             all of 0.25 / 0.5 / 1-unit
        windows reach t = 20: 2.6e-7, 5.6e-7, 2.1e-6, through all 6 wing flips

Why warm start gets stuck (see part2_handoff_weights.py): the copied weights
grow every window (hidden-weight RMS 1.0 -> 4.35x by t = 4.25), pushing tanh
units into their flat ends where no gradient gets through; by the failure the
last layers are 100% saturated and the network can only draw a near-constant.

Data can still be limited to chosen pieces of [0, T] (global times); each
window only sees the pieces inside it. Physics is checked over every window.

    python part2_time_marching.py --T 3 --window 1
    python part2_time_marching.py --T 20 --window 0.5 --no-warm-start --stop-above 1
    python part2_time_marching.py --T 5 --window 0.25 --save-dir runs/warm --save-predictions runs/pred_warm.csv
    python part2_time_marching.py --T 5 --window 0.25 --no-warm-start --save-dir runs/fresh \
        --save-predictions runs/pred_fresh.csv
    # one 0.05-long data piece in the middle of every unit (5% of the data):
    python part2_time_marching.py --T 5 --intervals "0.475-0.525, 1.475-1.525, 2.475-2.525, 3.475-3.525, 4.475-4.525"
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from core.lorenz import Lorenz
from core.partial_data import Lorenz_Interval_Validation, TUNED, TUNED_EPOCHS, parse_intervals


class Lorenz_Window(Lorenz_Interval_Validation):
    """One window of a time-marching run, in local time [0, L].

    window_df      : the true reference path for this window, time already shifted to start at 0
    data_intervals : local-time pieces with data; empty means no data in this window
    init_weights   : optional starting weights (the previous window's network)
    """

    def __init__(self, window_df, data_intervals, init_weights=None, **solver_kwargs):
        self.window_df = window_df
        self.has_data = len(data_intervals) > 0
        self.init_weights = init_weights
        intervals = data_intervals if self.has_data else [(0.0, solver_kwargs["T"])]
        super().__init__(train_intervals=intervals, physics_on="full",
                         scale_from="reference", **solver_kwargs)

    def lorenz_pipeline(self):
        # The reference for every window comes from one RK4 run over all of [0, T].
        self.lorenz_df = self.window_df

    def sample_system(self, dt=.0001, n_sample=200):
        if self.has_data:
            return super().sample_system(dt, n_sample)
        # No data here: the only "data point" is the starting state, which the
        # hard initial condition already matches, so it adds nothing.
        start = self.window_df.iloc[[0]].copy()
        start[["x_pos", "y_pos", "z_pos"]] = [self.x0, self.y0, self.z0]
        self.sample_list.append(start.reset_index(drop=True))

    def build_network(self, initial_params=None):
        super().build_network(initial_params)   # fresh random weights (seeded)
        if self.init_weights is not None:       # warm start: overwrite with the previous window's
            self.model.set_weights(self.init_weights)
        # The weights this window starts training from (copied or fresh), for the handoff study.
        self.start_weights = self.model.get_weights()

    # Adam steps after which a copy of the weights is kept (see snapshots).
    SNAP_EPOCHS = (1, 10, 100, 1000, 2000)

    def build_optimizer(self, epochs):
        """Same optimizer as the base class; also keeps copies of the weights
        after the Adam steps in SNAP_EPOCHS, in self.snapshots[epoch]."""
        super().build_optimizer(epochs)
        compiled, self.snapshots, step = self.train_step, {}, [0]

        def train_step():
            out = compiled()
            step[0] += 1
            if step[0] in self.SNAP_EPOCHS:
                self.snapshots[step[0]] = self.model.get_weights()
            return out

        self.train_step = train_step


class Lorenz_Time_Marching:
    """Train [0, T] one window at a time with the tuned settings.

    T               : total length of the prediction
    window          : length of each window (the last one may be shorter)
    data_intervals  : global (start, end) pieces with data; None means data everywhere
    n_sample        : data points per unit of time (200 matches the tuned run)
    warm_start      : start each window's network from the previous window's weights
    stop_above      : stop early once a window's end error (3D distance) exceeds this
    retry_above     : retrain a window (new seed) if its final total loss is above this
    retries         : how many times to retrain such a window; the lowest-loss attempt is kept
    save_dir        : if set, every window writes window_NN.npz (its starting, end-of-Adam snapshot
                      and final weights, plus its start point, length and output scale) and
                      losses_NN.csv (its loss history) here, for handoff_analysis.py
    """

    def __init__(self, T=3.0, window=1.0, data_intervals=None, n_sample=200, seed=99,
                 epochs=TUNED_EPOCHS, lbfgs_iters=5000, warm_start=True, print_every=5000,
                 stop_above=None, retry_above=None, retries=2, save_dir=None):
        self.T, self.window = T, window
        self.data_intervals = [(0.0, T)] if data_intervals is None else sorted(data_intervals)
        self.n_sample, self.seed = n_sample, seed
        self.epochs, self.lbfgs_iters = epochs, lbfgs_iters
        self.warm_start, self.print_every = warm_start, print_every
        self.stop_above = stop_above  # stop once a window ends this far off (saves time on failed runs)
        self.retry_above, self.retries = retry_above, retries  # retrain a window whose final loss stays high
        self.save_dir = save_dir
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        self.dt = TUNED["dt"][0]
        self.window_rows = []

    def reference(self):
        ref = Lorenz(T=self.T, dt=[self.dt], method="rk4")
        ref.lorenz_pipeline()
        return ref.lorenz_df.reset_index(drop=True)

    def local_intervals(self, s, e):
        """The data pieces inside [s, e], shifted to local time."""
        out = []
        for a, b in self.data_intervals:
            a2, b2 = max(a, s), min(b, e)
            if b2 - a2 > 1e-9:
                out.append((round(a2 - s, 10), round(b2 - s, 10)))
        return out

    def train_window(self, wdf, local, weights, L, ic, seed):
        """Train one window's network from its starting point ic."""
        w = Lorenz_Window(wdf, local, init_weights=weights if self.warm_start else None,
                          T=L, x0=ic[0], y0=ic[1], z0=ic[2],
                          dt=[self.dt], method="rk4", optimizer=TUNED["optimizer"],
                          learning_rate=TUNED["learning_rate"], lbfgs_iters=self.lbfgs_iters,
                          seed=seed, n_colloc=int(round(2000 * L)),
                          n_colloc_lbfgs=int(round(4000 * L)))
        w.pinn_pipeline(dt=self.dt, n_sample=max(2, int(round(self.n_sample * L))),
                        epochs=self.epochs, print_every=self.print_every)
        return w

    def run(self):
        start_time = time.time()
        ref_df = self.reference()
        n_windows = int(np.ceil(self.T / self.window - 1e-9))
        ic = (1.0, 1.0, 1.0)
        weights, preds = None, []

        for k in range(n_windows):
            s = k * self.window
            e = min(self.T, s + self.window)
            L = e - s
            wdf = ref_df[(ref_df["t"] >= s - 1e-9) & (ref_df["t"] <= e + 1e-9)].copy()
            wdf["t"] = (wdf["t"] - s).round(10)
            wdf = wdf.reset_index(drop=True)
            local = self.local_intervals(s, e)

            print(f"--- window {k + 1}/{n_windows}: [{s:g}, {e:g}], data pieces {local}")
            w, tries = None, 0
            while True:
                cand = self.train_window(wdf, local, weights, L, ic, seed=self.seed + 1000 * tries)
                loss = cand.loss_history[-1]["total"]
                if w is None or loss < w.loss_history[-1]["total"]:
                    w = cand
                if self.retry_above is None or loss <= self.retry_above or tries >= self.retries:
                    break
                tries += 1
                print(f"--- window {k + 1}: final loss {loss:.2e} > {self.retry_above:g}, "
                      f"retry {tries}/{self.retries} with seed {self.seed + 1000 * tries}")
            if tries:
                print(f"--- window {k + 1}: kept the run with final loss {w.loss_history[-1]['total']:.2e}")

            if self.save_dir:
                self.save_window(k, s, e, ic, w)

            # Stitch this window's prediction into the global path and hand on
            # its end state (and its weights, used only with warm_start)
            p = w.pred_df.copy()
            p["t"] = p["t"] + s
            p["window"] = k
            preds.append(p if k == 0 else p.iloc[1:])
            last = p.iloc[-1]
            ic = (float(last["x_pinn"]), float(last["y_pinn"]), float(last["z_pinn"]))
            weights = w.model.get_weights()
            self.window_rows.append({"window": k, "start": s, "end": e,
                                     "n_data": len(w.sample_list[0]) if w.has_data else 0,
                                     "final_loss": w.loss_history[-1]["total"], "retries": tries,
                                     "end_err_3d": float(last["err_3d"])})
            if self.stop_above is not None and float(last["err_3d"]) > self.stop_above:
                print(f"--- stopping: window {k + 1} ended {float(last['err_3d']):.2e} off (> {self.stop_above:g})")
                break

        self.pred_df = pd.concat(preds).reset_index(drop=True)
        return self.summary(time.time() - start_time)

    def save_window(self, k, s, e, ic, w):
        """Write window k's weights and losses (ic is the point the window started from)."""
        arrays = {"start": s, "end": e, "ic": np.array(ic), "state_std": w.state_std.numpy().ravel(),
                  "warm_start": self.warm_start}
        for name, weights in [("w_start", w.start_weights), ("w_final", w.model.get_weights()),
                              *[(f"w_epoch{n}", ws) for n, ws in w.snapshots.items()]]:
            for i, a in enumerate(weights):
                arrays[f"{name}_{i}"] = a
        np.savez(os.path.join(self.save_dir, f"window_{k:02d}.npz"), **arrays)
        pd.DataFrame(w.loss_history).to_csv(os.path.join(self.save_dir, f"losses_{k:02d}.csv"), index=False)

    def in_data(self, t):
        mask = np.zeros(len(t), dtype=bool)
        for a, b in self.data_intervals:
            mask |= (t >= a) & (t <= b)
        return mask

    def region(self, mask):
        df = self.pred_df[mask]
        if len(df) == 0:
            return np.nan, np.nan
        ref_3d = np.sqrt((df[["x_pos", "y_pos", "z_pos"]] ** 2).sum(axis=1))
        return (float(np.linalg.norm(df["err_3d"]) / np.linalg.norm(ref_3d)),
                float(df[["x_err", "y_err", "z_err"]].abs().values.max()))

    def summary(self, seconds):
        t = self.pred_df["t"].values
        data = self.in_data(t)
        row = {"T": self.T, "reached_t": float(self.pred_df["t"].iloc[-1]),
               "window": self.window, "seed": self.seed,
               "intervals": "; ".join(f"{a:g}-{b:g}" for a, b in self.data_intervals),
               "data_length": round(sum(b - a for a, b in self.data_intervals), 10),
               "epochs": self.epochs, "lbfgs_cap": self.lbfgs_iters, "warm_start": self.warm_start,
               "retry_above": self.retry_above, "retries_used": sum(w.get("retries", 0) for w in self.window_rows)}
        for name, mask in [("full", np.ones_like(data)), ("data", data), ("held_out", ~data)]:
            row[f"{name}_rel_l2"], row[f"{name}_max_abs"] = self.region(mask)
        for wr in self.window_rows:
            row[f"end_err3d_w{wr['window']}"] = wr["end_err_3d"]
        row["seconds"] = round(seconds)
        return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, required=True)
    p.add_argument("--window", type=float, default=1.0)
    p.add_argument("--intervals", help='global data pieces, e.g. "0.4-0.6, 1.4-1.6" (default: everywhere)')
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--epochs", type=int, default=TUNED_EPOCHS)
    p.add_argument("--lbfgs", type=int, default=5000)
    p.add_argument("--no-warm-start", action="store_true")
    p.add_argument("--stop-above", type=float, help="stop once a window ends this far off the reference")
    p.add_argument("--retry-above", type=float, help="retrain a window whose final loss is above this")
    p.add_argument("--retries", type=int, default=2, help="max retrains per window (with --retry-above)")
    p.add_argument("--name", default="", help="label stored in the CSV row")
    p.add_argument("--csv", help="append the summary row to this CSV")
    p.add_argument("--save-predictions", help="write the full prediction table here")
    p.add_argument("--save-dir", help="write each window's weights and loss history here")
    a = p.parse_args()

    tm = Lorenz_Time_Marching(T=a.T, window=a.window, seed=a.seed, epochs=a.epochs,
                              lbfgs_iters=a.lbfgs, warm_start=not a.no_warm_start, stop_above=a.stop_above,
                              retry_above=a.retry_above, retries=a.retries, save_dir=a.save_dir,
                              data_intervals=parse_intervals(a.intervals) if a.intervals else None)
    row = {"name": a.name, **tm.run()}
    print("ROW", json.dumps(row))
    if a.csv:
        # Rewrite instead of appending: runs with more windows add columns.
        df = pd.DataFrame([row])
        if os.path.exists(a.csv):
            df = pd.concat([pd.read_csv(a.csv), df], ignore_index=True)
        df.to_csv(a.csv, index=False)
    if a.save_predictions:
        tm.pred_df.to_csv(a.save_predictions, index=False)
