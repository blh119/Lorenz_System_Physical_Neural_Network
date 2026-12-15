"""
Part 2a: how far can ONE network go?  T = 1 ... 3, network size, learning
rate, loss weights.

One network t -> (x, y, z) trained on all of [0, T], data at every unit of
time (200 points per unit), physics on all of [0, T]. Same tuned settings as
Part 1 except L-BFGS is capped at 5,000 steps: Adam 10k steps from 1e-2,
2,000 physics points per unit (4,000 per unit for L-BFGS), seed 99.

What happened with the default loss weights (data 1, physics 1, IC 10):
    T      1        1.5      2        2.5      3
    error  2.5e-6   3.8e-5   1.6e-4   9.7e-4   ~0.5 to 0.9   (relative L2)
Error rises ~10x per extra half unit, then collapses at T = 3. The data is
there at every point, so this is a TRAINING failure, not missing information.

T = 3 tests (all 4 x 64 unless stated):
    run                                         rel. L2    final loss
    as before                                   0.93       4.4
    bigger: 4 x 128                             0.56       17.9   (L-BFGS gave up after 9 steps)
    bigger: 8 x 64                              stuck the same way, stopped
    start from the trained T = 1 network        4.3e-2     1.8e-2
    learning rate 1e-3                          7.9e-3     1.8e-3
    data weight 100, learning rate 1e-3         3.3e-4     9.6e-4
    data weight 100                             4.0e-5     3.2e-5   <- under 1e-4
    data weight 100, seed 7                     5.3e-5     4.8e-5   <- under 1e-4
    data weight 1000                            worse than 100 (loss 1.3e-3 vs 6.7e-5 after 3k L-BFGS)

Longest T with data weight 100 (same settings otherwise):
    T = 4   6.9e-5 (seed 7, worst point 3.9e-3), 8.7e-5 (seed 99, longer L-BFGS,
            ~18.8k steps in total; 5.5e-4 at 5k)
    T = 5   6.7e-5 (seed 99, worst point 4.7e-3) after ~32.7k L-BFGS steps in three
            rounds (5k, then two restarts from the saved network)  <- longest under 1e-4
            seed 7: 1.6e-4, still polishing
    T = 6, 7   leave the path during Adam

Why it fails, from the snapshots: in the 1,000 data-only steps the network
fits the T = 3 path to ~4%. While the physics weight ramps 0 -> 1 (steps
1,000 to 2,000) at a learning rate near 1e-2, the whole path jumps at once to
a wrong curve (~90% error) that breaks the equations badly (|dX/dt - f(X)|
about 10 to 30). Weighting the data 100x holds the network on the true path
while the physics switches on, so there is no jump.

    python part2_one_network.py --T 3                        # fails (~0.9)
    python part2_one_network.py --T 3 --w-data 100           # 4.0e-5
    python part2_one_network.py --T 3 --w-data 100 --seed 7  # 5.3e-5
    python part2_one_network.py --T 3 --w-phys 100           # physics weight 100: worse (~1.0)
    python part2_one_network.py --T 3 --pct 50               # half of all RK4 points as data: ~0.5
    python part2_one_network.py --T 3 --layers 4 --units 128 # bigger network: 0.56
    python part2_one_network.py --T 3 --lr 1e-3
    python part2_one_network.py --T 1 --save-weights runs/one_network/T1.npz
    python part2_one_network.py --T 3 --init-from runs/one_network/T1.npz

Each run writes <out>/<name>.csv (one summary row), <name>_losses.csv,
<name>_pred.csv (every 10th time) and <name>_snapshots.npz (prediction and
equation residual every --snapshot-every steps, to see when the error appears).
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from core.partial_data import Lorenz_Interval_Validation, TUNED, TUNED_EPOCHS
from core.pinn import DTYPE


class SnapshotList(list):
    """A loss_history list that calls a hook every time a step is recorded,
    so snapshots can be taken during Adam and L-BFGS without changing train()."""

    def __init__(self, hook):
        super().__init__()
        self.hook = hook

    def append(self, item):
        super().append(item)
        self.hook(len(self))


class Lorenz_One_Network(Lorenz_Interval_Validation):
    """One network on all of [0, T]: data everywhere, physics everywhere."""

    def __init__(self, snapshot_every=0, init_from=None, **kwargs):
        T = kwargs["T"]
        super().__init__(train_intervals=[(0.0, T)], physics_on="full",
                         scale_from="reference", **kwargs)
        self.snapshot_every = snapshot_every
        self.init_from = init_from
        self.snapshots = []
        if snapshot_every:
            self.loss_history = SnapshotList(self._maybe_snapshot)

    # ---- optional: start from a trained shorter-T network ----
    def build_network(self, initial_params=None):
        super().build_network(initial_params)
        if self.init_from is None:
            return
        src = np.load(self.init_from, allow_pickle=True)
        weights = [src[f"w{i}"] for i in range(int(src["n"]))]
        if len(weights) != len(self.model.get_weights()):
            raise ValueError("init-from network has a different depth")
        T_old, std_old = float(src["T"]), src["std"].reshape(1, 3)
        r = self.T / T_old
        # Rescale the first layer so the new input on [0, T] means the same times
        # as the old input on [0, T_old]: s_old = r * s + (r - 1)
        W0, b0 = weights[0], weights[1]
        weights[0], weights[1] = r * W0, b0 + (r - 1) * W0[0]
        # Rescale the last layer so the hard-IC output formula gives the same path
        scale = r * std_old / self.state_std.numpy()
        weights[-2], weights[-1] = weights[-2] * scale, weights[-1] * scale.ravel()
        self.model.set_weights(weights)

    def save_weights(self, path):
        w = self.model.get_weights()
        np.savez(path, n=len(w), T=self.T, std=self.state_std.numpy(),
                 **{f"w{i}": a for i, a in enumerate(w)})

    # ---- snapshots: prediction and residual on a fixed grid ----
    def _grid(self):
        if not hasattr(self, "_t_grid"):
            self._t_grid = tf.reshape(tf.linspace(tf.constant(0.0, DTYPE), self.T,
                                                  int(round(1000 * self.T)) + 1), (-1, 1))
            ref = self.lorenz_df.loc[self.lorenz_df["dt"] == self.train_dt]
            ref = ref.set_index(ref["t"].round(6))
            self._ref_grid = ref.loc[np.round(self._t_grid.numpy().ravel(), 6),
                                     ["x_pos", "y_pos", "z_pos"]].values
        return self._t_grid

    def residual_on_grid(self):
        """|dX/dt - f(X)| back in physical units on the grid."""
        t = self._grid()
        return (self.physics_residual(t) * self.state_std * (2.0 / self.T)).numpy()

    def _maybe_snapshot(self, step):
        if step % self.snapshot_every and step != 1:
            return
        pred = self.predict_state(self._grid()).numpy()
        self.snapshots.append((step, pred, self.residual_on_grid()))

    def snapshot_arrays(self):
        return dict(t=self._grid().numpy().ravel(), ref=self._ref_grid,
                    steps=np.array([s for s, _, _ in self.snapshots]),
                    pred=np.stack([p for _, p, _ in self.snapshots]),
                    resid=np.stack([r for _, _, r in self.snapshots]),
                    first_stage_epochs=self.first_stage_epochs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, required=True)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--units", type=int, default=64)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--epochs", type=int, default=TUNED_EPOCHS)
    p.add_argument("--lbfgs", type=int, default=5000)
    p.add_argument("--lr", type=float, default=TUNED["learning_rate"])
    p.add_argument("--w-data", type=float, default=1.0, help="weight on the data loss (100 fixes T = 3)")
    p.add_argument("--w-phys", type=float, default=1.0, help="weight on the physics loss (100 makes T = 3 worse)")
    p.add_argument("--pct", type=float, default=None,
                   help="data as a %% of the RK4 points (default: 200 points per time unit, 2%%)")
    p.add_argument("--warmup", type=int, default=1000, help="data-only steps, then the same again to ramp physics in")
    p.add_argument("--snapshot-every", type=int, default=500)
    p.add_argument("--init-from", help="start from weights saved with --save-weights")
    p.add_argument("--save-weights")
    p.add_argument("--name")
    p.add_argument("--out", default="runs/one_network")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    name = a.name or f"T{a.T:g}_{a.layers}x{a.units}" + (f"_wdata{a.w_data:g}" if a.w_data != 1 else "") \
        + (f"_wphys{a.w_phys:g}" if a.w_phys != 1 else "") + (f"_pct{a.pct:g}" if a.pct else "")

    start = time.time()
    s = Lorenz_One_Network(snapshot_every=a.snapshot_every, init_from=a.init_from,
                           loss_weights=(a.w_data, a.w_phys), warmup_epochs=a.warmup,
                           hidden_layers=a.layers, units=a.units,
                           dt=TUNED["dt"], method="rk4", optimizer="adam", learning_rate=a.lr,
                           lbfgs_iters=a.lbfgs, T=a.T, seed=a.seed,
                           n_colloc=int(round(2000 * a.T)), n_colloc_lbfgs=int(round(4000 * a.T)))
    # 200 points per time unit by default; --pct gives a share of the 10,000 RK4 steps per unit
    n_sample = int(round(200 * a.T)) if a.pct is None else int(round(a.pct / 100 * 10000 * a.T))
    s.pinn_pipeline(dt=TUNED["dt"][0], n_sample=n_sample, epochs=a.epochs, print_every=1000)

    row = s.summary()
    losses = pd.DataFrame(list(s.loss_history))
    after_adam = losses.iloc[a.epochs - 1]
    res = np.linalg.norm(s.residual_on_grid(), axis=1)
    row.update(name=name, T=a.T, layers=a.layers, units=a.units,
               n_weights=int(sum(np.prod(w.shape) for w in s.model.get_weights())),
               seed=a.seed, lr=a.lr, w_data=a.w_data, w_phys=a.w_phys, warmup=a.warmup, init_from=a.init_from or "",
               loss_after_adam=after_adam["total"], final_data=losses["data"].iloc[-1],
               final_physics=losses["physics"].iloc[-1],
               resid_rms=float(np.sqrt((res ** 2).mean())), seconds=round(time.time() - start))
    pd.DataFrame([row]).to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    losses.to_csv(os.path.join(a.out, f"{name}_losses.csv"), index=False)
    s.pred_df.iloc[::10].to_csv(os.path.join(a.out, f"{name}_pred.csv"), index=False)
    if a.snapshot_every:
        np.savez_compressed(os.path.join(a.out, f"{name}_snapshots.npz"), **s.snapshot_arrays())
    if a.save_weights:
        s.save_weights(a.save_weights)
    print({k: row[k] for k in ["name", "full_rel_l2", "final_loss", "loss_after_adam", "resid_rms", "seconds"]})


if __name__ == "__main__":
    main()
