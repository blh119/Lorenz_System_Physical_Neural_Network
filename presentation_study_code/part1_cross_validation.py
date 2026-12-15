"""
Part 1e.v: cross validation for a PINN. Give the network data on only some
pieces of [0, 1], then grade it on the parts it never saw (held out).

    python part1_cross_validation.py --intervals "0.25-0.5"
    python part1_cross_validation.py --n-intervals 3 --total-length 0.05 --placement centered
    python part1_cross_validation.py --intervals "0-0.1"                 # fails
    python part1_cross_validation.py --intervals "0.25-0.5" --physics-on train   # no physics outside

What was found (physics on all of [0, 1], seeds pinned):
    3 pieces, 5% of the window in total, centered   held-out 1e-6 to 4e-6, works 4 of 4
    [0.25, 0.5]                                     held-out 4e-6 to 6e-6, works 3 of 3
    [0.5, 0.75]                                     works 1 of 4 (on the edge)
    [0, 0.1]                                        ~1.0, fails 3 of 3
    physics only on the pieces ("train")            cannot predict outside them at all

Takeaways: the physics does the predicting once it is checked everywhere;
where the data sits matters far more than how much; failures are total
(about 1e-6 or 100% off), nothing in between.
"""

import argparse
import json
import time

from core.partial_data import (Lorenz_Interval_Validation, TUNED, TUNED_EPOCHS, TUNED_N_SAMPLE,
                               make_intervals, parse_intervals)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--intervals", help='data pieces, e.g. "0-0.3, 0.6-0.8"')
    p.add_argument("--n-intervals", type=int, help="number of equal pieces (with --total-length)")
    p.add_argument("--total-length", type=float, help="their total length")
    p.add_argument("--placement", default="centered", choices=["spread", "centered", "random"])
    p.add_argument("--physics-on", default="full", choices=["full", "train"])
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--lbfgs", type=int, default=5000, help="the sweeps used 5,000; the tuned value is 20,000")
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--epochs", type=int, default=TUNED_EPOCHS, help="Adam steps (lower for a quick test)")
    a = p.parse_args()

    if a.intervals:
        intervals = parse_intervals(a.intervals)
    elif a.n_intervals and a.total_length:
        intervals = make_intervals(a.n_intervals, a.total_length, 0.0, a.T, a.placement)
    else:
        p.error("give --intervals, or --n-intervals with --total-length")

    start = time.time()
    v = Lorenz_Interval_Validation(train_intervals=intervals, physics_on=a.physics_on,
                                   **dict(TUNED, T=a.T, seed=a.seed, lbfgs_iters=a.lbfgs))
    v.pinn_pipeline(dt=TUNED["dt"][0], n_sample=TUNED_N_SAMPLE, epochs=a.epochs, print_every=5000)
    row = v.summary()
    row["seconds"] = round(time.time() - start)
    print(json.dumps(row, indent=2, default=float))


if __name__ == "__main__":
    main()
