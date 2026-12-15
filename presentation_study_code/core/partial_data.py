"""
A PINN that only sees data on chosen pieces of the window (Part 1e.v "cross
validation", and the base class for Parts 2 and 3).

Train on some pieces of [0, T], then grade the network on the parts it never
saw data for (held out). This is the PINN version of cross validation: the
question is whether the physics can carry the solution across the gaps.

Two choices control the test:

    train_intervals : where the DATA points come from, e.g. [(0, 0.3), (0.6, 0.8)]
    physics_on      : "full"  physics checked on all of [0, T] (data still only on
                              the pieces). This is the realistic setting and the
                              one used in every later experiment.
                      "train" physics only inside the pieces: the network gets no
                              information at all outside them (pure extrapolation).

The one-network, time-marching and data-layout experiments all build on this
class, because each of them is "a PINN with data in some places".

Key result (T = 1, physics on all of [0, 1]):
    3 short pieces adding up to 5% of the window, centered  -> 1e-6, 4 of 4 runs
    one piece on [0.25, 0.5]                                -> 4e-6 to 6e-6, 3 of 3
    one piece on [0, 0.1]                                   -> fails (~1.0), 0 of 3
So the data must sit where the big first swing happens (t ~ 0.2 to 0.5).
"""

import numpy as np
import pandas as pd
import tensorflow as tf

from core.pinn import Lorenz_PINN_solver, DTYPE


# Tuned settings from the T = 1 study. Every later experiment starts from these.
TUNED = dict(dt=[.0001], method="rk4", optimizer="adam", learning_rate=1e-2,
             lbfgs_iters=20000)
TUNED_EPOCHS = 10000
TUNED_N_SAMPLE = 200  # data points per unit of time


# ----------------------------------------------------------------------
# Ways to write down the data pieces
# ----------------------------------------------------------------------

def parse_intervals(text):
    """"0-0.3, 0.6-0.8" -> [(0.0, 0.3), (0.6, 0.8)]"""
    intervals = []
    for piece in text.split(","):
        a, b = piece.strip().split("-")
        intervals.append((float(a), float(b)))
    return intervals


def make_intervals(n, total_length, start=0.0, end=1.0, placement="spread", seed=0):
    """n equal pieces whose lengths add up to total_length, inside [start, end].

    placement : "spread"   first piece starts at `start`, last ends at `end`
                "centered" equal gaps before, between and after the pieces
                "random"   random non-overlapping positions (uses seed)
    """
    span = end - start
    if not 0 < total_length <= span:
        raise ValueError("total_length must be > 0 and fit inside [start, end]")
    piece = total_length / n
    free = span - total_length

    if placement == "spread":
        gap = free / (n - 1) if n > 1 else 0.0
        starts = [start + i * (piece + gap) for i in range(n)]
    elif placement == "centered":
        gap = free / (n + 1)
        starts = [start + gap + i * (piece + gap) for i in range(n)]
    elif placement == "random":
        gaps = np.random.default_rng(seed).dirichlet(np.ones(n + 1)) * free
        starts = [start + gaps[:i + 1].sum() + i * piece for i in range(n)]
    else:
        raise ValueError("placement must be 'spread', 'centered' or 'random'")
    return [(round(s, 10), round(s + piece, 10)) for s in starts]


def clean_intervals(intervals, T):
    """Sort, clip to [0, T] and merge overlaps, so lengths add up correctly."""
    out = []
    for a, b in sorted((max(0.0, a), min(T, b)) for a, b in intervals):
        if b <= a:
            raise ValueError(f"interval ({a}, {b}) is empty inside [0, {T}]")
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ----------------------------------------------------------------------
# The solver
# ----------------------------------------------------------------------

class Lorenz_Interval_Validation(Lorenz_PINN_solver):
    """Lorenz_PINN_solver that only sees data on chosen pieces of [0, T].

    Only two things change from the base solver: where the data points come
    from (sample_system) and where the physics points go (random_colloc /
    fixed_colloc). The network and training are inherited unchanged.

    scale_from : "reference" (default) takes the output scaling (mean and
                 spread of x, y, z) from the whole reference path on [0, T].
                 Data bunched in one short piece has a misleadingly tiny
                 spread, which would blow up the scaled residual.
                 "train" uses only the sampled points, like the base solver.
    """

    def __init__(self, train_intervals=((0.0, 0.5),), physics_on="train", scale_from="reference",
                 **solver_kwargs):
        super().__init__(**solver_kwargs)
        # tf.random.set_seed alone does not pin the Keras weight initializer
        # (it also depended on how many models had been built before). This
        # pins Python, NumPy, TF and Keras together so the seed fully decides
        # the starting weights.
        tf.keras.utils.set_random_seed(self.seed)
        if scale_from not in ("reference", "train"):
            raise ValueError("scale_from must be 'reference' or 'train'")
        self.scale_from = scale_from
        if physics_on not in ("train", "full"):
            raise ValueError("physics_on must be 'train' or 'full'")
        self.physics_on = physics_on
        self.train_intervals = clean_intervals(train_intervals, self.T)
        self.lengths = [b - a for a, b in self.train_intervals]
        self.train_length = sum(self.lengths)

        # Physics points split across the pieces by length, so the density
        # matches the base solver's n_colloc per T
        self.colloc_counts = self._split(self.n_colloc)
        self.colloc_counts_lbfgs = self._split(self.n_colloc_lbfgs)

    def _split(self, n_total):
        return [max(2, int(round(n_total * L / self.T))) for L in self.lengths]

    def in_train(self, t):
        """Boolean mask: which times fall inside a data piece."""
        t = np.asarray(t)
        mask = np.zeros(t.shape, dtype=bool)
        for a, b in self.train_intervals:
            mask |= (t >= a) & (t <= b)
        return mask

    def prepare_training_data(self, dt=.0001):
        super().prepare_training_data(dt)
        if self.scale_from == "reference":
            ref = self.lorenz_df.loc[self.lorenz_df["dt"] == dt, ["x_pos", "y_pos", "z_pos"]]
            self.state_mean = tf.constant(ref.mean().values.reshape(1, 3), dtype=DTYPE)
            self.state_std = tf.constant(ref.std().values.reshape(1, 3), dtype=DTYPE)

    # -------- data: stratified sample inside each piece --------

    def sample_system(self, dt=.0001, n_sample=TUNED_N_SAMPLE):
        """n_sample is points per T, so a 0.3-long piece gets 0.3 * n_sample."""
        current_df = self.lorenz_df.loc[self.lorenz_df["dt"] == dt, ].reset_index(drop=True)
        pieces = []
        for (a, b), L in zip(self.train_intervals, self.lengths):
            part = current_df[(current_df["t"] >= a) & (current_df["t"] <= b)]
            n = max(2, int(round(n_sample * L / self.T)))
            bins = pd.cut(part["t"], bins=n)
            pieces.append(part.groupby(bins, observed=True).sample(n=1, random_state=self.seed))
        self.sample_list.append(pd.concat(pieces).sort_values("t").reset_index(drop=True))

    # -------- physics points --------

    def random_colloc(self):
        if self.physics_on == "full":
            return super().random_colloc()
        return tf.concat([tf.random.uniform((n, 1), a, b, dtype=DTYPE)
                          for (a, b), n in zip(self.train_intervals, self.colloc_counts)], axis=0)

    def fixed_colloc(self):
        if self.physics_on == "full":
            return super().fixed_colloc()
        pts = np.concatenate([np.linspace(a, b, n) for (a, b), n
                              in zip(self.train_intervals, self.colloc_counts_lbfgs)])
        return tf.constant(pts.reshape(-1, 1), dtype=DTYPE)

    # -------- scoring --------

    def region_errors(self, mask):
        """Relative L2 (x, y, z combined) and worst single-coordinate error on rows in mask."""
        df = self.pred_df[mask]
        if len(df) == 0:
            return np.nan, np.nan
        ref_3d = np.sqrt((df[["x_pos", "y_pos", "z_pos"]] ** 2).sum(axis=1))
        rel_l2 = np.linalg.norm(df["err_3d"]) / np.linalg.norm(ref_3d)
        max_abs = df[["x_err", "y_err", "z_err"]].abs().values.max()
        return rel_l2, max_abs

    def summary(self):
        """One row of results: the setup plus errors on each region of [0, T].

        train    : times inside a data piece
        held_out : every other time (the cross-validation score)
          gaps   : held-out times between the first and last piece (interpolation)
          beyond : held-out times before the first or after the last (extrapolation)
        full     : all of [0, T]
        """
        t = self.pred_df["t"].values
        train = self.in_train(t)
        first, last = self.train_intervals[0][0], self.train_intervals[-1][1]
        inside_hull = (t >= first) & (t <= last)

        row = {"intervals": "; ".join(f"{a:g}-{b:g}" for a, b in self.train_intervals),
               "n_intervals": len(self.train_intervals),
               "train_length": round(self.train_length, 10),
               "first_start": first, "last_end": last,
               "physics_on": self.physics_on, "scale_from": self.scale_from,
               "n_data": len(self.sample_list[self.dt_list.index(self.train_dt)])}
        for name, mask in [("train", train), ("held_out", ~train), ("gaps", ~train & inside_hull),
                           ("beyond", ~train & ~inside_hull), ("full", np.ones_like(train))]:
            row[f"{name}_rel_l2"], row[f"{name}_max_abs"] = self.region_errors(mask)
        row["final_loss"] = self.loss_history[-1]["total"]
        row["lbfgs_steps"] = len(self.loss_history) - self.first_stage_epochs
        return row
