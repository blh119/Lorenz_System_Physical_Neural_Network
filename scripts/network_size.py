"""Bigger networks and the T = 3 one-network failure.

One network t -> (x, y, z) trained on all of [0, T], with data at every point
(200 per unit) and physics on all of [0, T]. Same tuned settings as the
horizon runs: Adam 10k epochs (cosine decay from 1e-2), then L-BFGS up to
5000 steps, 2000 physics points per unit (4000 per unit for L-BFGS), seed 99.

What this script adds:
  --layers / --units   network size (the report used 4 x 64)
  --snapshot-every     save the prediction and the equation residual every
                       k training steps, to see where the error first appears
  --early-boost N      add N extra true data points in [0, 0.5]
  --causal-eps E      causal physics loss: later times only count once earlier
                       times obey the equations
  --w-data, --warmup   data-loss weight and length of the data-only phase
  --init-from PATH     start from a trained network saved with --save-weights
                       (for example the T = 1 run). The first and last layers
                       are rescaled so the new network starts out giving
                       exactly the old network's path on [0, T_old].

Examples (from the scripts/ folder):
    python network_size.py --T 3 --layers 6 --units 128 --out runs/size
    python network_size.py --T 1 --save-weights runs/size/T1.npz --out runs/size
    python network_size.py --T 3 --init-from runs/size/T1.npz --out runs/size

Each run writes <out>/<name>.csv (one summary row), <name>_losses.csv,
<name>_snapshots.npz and <name>_pred.csv (every 10th reference time).
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from interval_validation import Lorenz_Interval_Validation, TUNED, TUNED_EPOCHS
from lorenz_pinn_full import DTYPE


class SnapshotList(list):
    """loss_history that calls a hook every time a step is recorded."""

    def __init__(self, hook):
        super().__init__()
        self.hook = hook

    def append(self, item):
        super().append(item)
        self.hook(len(self))


class Lorenz_One_Network(Lorenz_Interval_Validation):

    def __init__(self, snapshot_every=0, early_boost=0, init_from=None, causal_eps=0.0,
                 causal_chunks=32, **kwargs):
        T = kwargs["T"]
        super().__init__(train_intervals=[(0.0, T)], physics_on="full",
                         scale_from="reference", **kwargs)
        self.snapshot_every = snapshot_every
        self.early_boost = early_boost
        self.init_from = init_from
        self.snapshots = []
        self.causal_eps = causal_eps
        self.causal_chunks = causal_chunks
        if snapshot_every:
            self.loss_history = SnapshotList(self._maybe_snapshot)

    # ---- extra true data in [0, 0.5] ----
    def sample_system(self, dt=.0001, n_sample=200):
        super().sample_system(dt, n_sample)
        if self.early_boost:
            ref = self.lorenz_df.loc[self.lorenz_df["dt"] == dt].reset_index(drop=True)
            early = ref[(ref["t"] > 0) & (ref["t"] <= 0.5)]
            idx = np.linspace(0, len(early) - 1, self.early_boost).round().astype(int)
            extra = early.iloc[idx]
            self.sample_list[-1] = (pd.concat([self.sample_list[-1], extra])
                                      .drop_duplicates("t").sort_values("t").reset_index(drop=True))

    # ---- causal physics loss ----
    def compute_loss(self, t_colloc=None):
        """With causal_eps > 0 the physics points are split into time chunks, and
        chunk k only counts once the chunks before it already obey the equations:
        weight_k = exp(-eps * sum of the mean residuals of chunks 0..k-1).
        This makes training fit the start of the path first (Wang, Sankaran and
        Perdikaris, "Respecting causality is all you need", 2022)."""
        if not self.causal_eps:
            return super().compute_loss(t_colloc)
        pred_data = self.predict_state(self.t_data)
        loss_data = tf.reduce_mean(tf.square((pred_data - self.state_data) / self.state_std))
        if t_colloc is None:
            t_colloc = self.random_colloc()
        t_sorted = tf.sort(t_colloc, axis=0)
        n = (tf.shape(t_sorted)[0] // self.causal_chunks) * self.causal_chunks
        r2 = tf.reduce_sum(tf.square(self.physics_residual(t_sorted[:n])), axis=1)
        chunk = tf.reduce_mean(tf.reshape(r2, (self.causal_chunks, -1)), axis=1) / 3.0
        before = tf.concat([tf.zeros(1, DTYPE), tf.cumsum(chunk)[:-1]], axis=0)
        w = tf.stop_gradient(tf.exp(-self.causal_eps * before))
        loss_phys = tf.reduce_mean(w * chunk)
        pred_ic = self.predict_state(self.t_ic)
        loss_ic = tf.reduce_mean(tf.square((pred_ic - self.state_ic) / self.state_std))
        total = self.w_data * loss_data + self.w_phys * loss_phys + self.w_ic * loss_ic
        return total, loss_data, loss_phys, loss_ic

    # ---- start from a trained shorter-T network ----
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
        # old input s_old = 2 t / T_old - 1; new input s = 2 t / T - 1, so s_old = r s + (r - 1)
        W0, b0 = weights[0], weights[1]
        weights[0], weights[1] = r * W0, b0 + (r - 1) * W0[0]
        # hard IC: ic + (t/T_old) out_old std_old  ==  ic + (t/T) out_new std_new
        scale = r * std_old / self.state_std.numpy()
        weights[-2], weights[-1] = weights[-2] * scale, weights[-1] * scale.ravel()
        self.model.set_weights(weights)

    def build_optimizer(self, epochs):
        # --epochs 0 skips Adam (for example to keep polishing saved weights with L-BFGS)
        super().build_optimizer(max(epochs, 1))

    def save_weights(self, path):
        w = self.model.get_weights()
        np.savez(path, n=len(w), T=self.T, std=self.state_std.numpy(),
                 **{f"w{i}": a for i, a in enumerate(w)})

    # ---- snapshots ----
    def _grid(self):
        if not hasattr(self, "_t_grid"):
            self._t_grid = tf.reshape(tf.linspace(tf.constant(0.0, DTYPE), self.T,
                                                  int(round(1000 * self.T)) + 1), (-1, 1))
            ref = self.lorenz_df.loc[self.lorenz_df["dt"] == self.train_dt]
            ref = ref.set_index(ref["t"].round(6))
            self._ref_grid = ref.loc[np.round(self._t_grid.numpy().ravel(), 6),
                                     ["x_pos", "y_pos", "z_pos"]].values
        return self._t_grid

    def _maybe_snapshot(self, step):
        if step % self.snapshot_every and step != 1:
            return
        t = self._grid()
        pred = self.predict_state(t).numpy()
        # residual back in physical units (d/dt minus right-hand side)
        res = (self.physics_residual(t) * self.state_std * (2.0 / self.T)).numpy()
        self.snapshots.append((step, pred, res))

    def snapshot_arrays(self):
        steps = np.array([s for s, _, _ in self.snapshots])
        return dict(t=self._grid().numpy().ravel(), ref=self._ref_grid, steps=steps,
                    pred=np.stack([p for _, p, _ in self.snapshots]),
                    resid=np.stack([r for _, _, r in self.snapshots]),
                    first_stage_epochs=self.first_stage_epochs)

    def residual_on_grid(self):
        t = self._grid()
        return (self.physics_residual(t) * self.state_std * (2.0 / self.T)).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, required=True)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--units", type=int, default=64)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--epochs", type=int, default=TUNED_EPOCHS)
    p.add_argument("--lbfgs", type=int, default=5000)
    p.add_argument("--lr", type=float, default=TUNED["learning_rate"])
    p.add_argument("--snapshot-every", type=int, default=500)
    p.add_argument("--early-boost", type=int, default=0)
    p.add_argument("--init-from")
    p.add_argument("--w-data", type=float, default=1.0, help="weight on the data loss")
    p.add_argument("--warmup", type=int, default=1000, help="data-only epochs (then the same again to ramp physics in)")
    p.add_argument("--causal-eps", type=float, default=0.0, help="causal physics weighting; 0 turns it off")
    p.add_argument("--save-weights")
    p.add_argument("--name")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", default="runs/size")
    a = p.parse_args()

    if a.threads:
        tf.config.threading.set_intra_op_parallelism_threads(a.threads)
        tf.config.threading.set_inter_op_parallelism_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    name = a.name or f"T{a.T:g}_{a.layers}x{a.units}"

    start = time.time()
    s = Lorenz_One_Network(snapshot_every=a.snapshot_every, early_boost=a.early_boost,
                           init_from=a.init_from, causal_eps=a.causal_eps,
                           loss_weights=(a.w_data, 1.0, 10.0), warmup_epochs=a.warmup, hidden_layers=a.layers, units=a.units,
                           dt=TUNED["dt"], method="rk4", optimizer="adam", learning_rate=a.lr,
                           lbfgs_iters=a.lbfgs, T=a.T, seed=a.seed,
                           n_colloc=int(round(2000 * a.T)), n_colloc_lbfgs=int(round(4000 * a.T)))
    s.pinn_pipeline(dt=TUNED["dt"][0], n_sample=int(round(200 * a.T)), epochs=a.epochs, print_every=1000)

    row = s.summary()
    losses = pd.DataFrame(list(s.loss_history))
    after_adam = losses.iloc[a.epochs - 1] if a.epochs else pd.Series(np.nan, index=losses.columns)
    res = np.linalg.norm(s.residual_on_grid(), axis=1)
    row.update(name=name, T=a.T, layers=a.layers, units=a.units,
               n_weights=int(sum(np.prod(w.shape) for w in s.model.get_weights())),
               seed=a.seed, lr=a.lr, early_boost=a.early_boost, init_from=a.init_from or "",
               w_data=a.w_data, warmup=a.warmup, causal_eps=a.causal_eps, epochs=a.epochs,
               loss_after_adam=after_adam["total"], data_after_adam=after_adam["data"],
               physics_after_adam=after_adam["physics"],
               final_data=losses["data"].iloc[-1], final_physics=losses["physics"].iloc[-1],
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
