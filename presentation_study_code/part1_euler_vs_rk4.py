"""
Part 1b: Forward Euler vs RK4 as the "answer key".

For each step size dt, build the path on [0, 1] with Euler and with RK4 and
measure how far Euler is from RK4 at the same times. RK4's own error at
dt = 1e-4 is below 1e-8, so this is (almost exactly) Euler's true error.

Expected output (matches results/euler_vs_rk4_reference_error.csv):

    dt       worst-variable rel. L2   combined rel. L2   worst point
    1e-3     3.0e-2                   2.0e-2             0.77
    1e-4     3.0e-3                   2.0e-3             0.076
    1e-5     3.0e-4                   2.0e-4             0.0076
    1e-6     3.0e-5                   2.0e-5             0.00076  (slow: a million Python steps)

"Worst-variable" is the relative L2 of x, y and z separately, worst one
quoted (y): this is the 3.0e-3 number in the report. "Combined" treats
(x, y, z) as one point, the score used for the PINN runs later.

Each 10x smaller dt cuts Euler's error exactly 10x: a first-order method.
To reach 1e-4 Euler would need dt around 1e-6 or smaller, so the PINN is
trained on RK4 at dt = 1e-4 instead. Training the PINN on Euler data stops
at ~1.8e-3 whatever optimizer is used (try:
python part1_train_pinn.py --method euler).

    python part1_euler_vs_rk4.py
    python part1_euler_vs_rk4.py --dt 1e-3 1e-4 1e-5 1e-6
"""

import argparse

import numpy as np

from core.lorenz import Lorenz


def path(method, dt, T=1.0):
    lz = Lorenz(dt=[dt], T=T, method=method)
    lz.lorenz_pipeline()
    return lz.lorenz_df[["x_pos", "y_pos", "z_pos"]].values


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dt", type=float, nargs="+", default=[1e-3, 1e-4, 1e-5])
    p.add_argument("--T", type=float, default=1.0)
    a = p.parse_args()

    print(f"{'dt':>8} {'steps':>9} {'worst-var rel L2':>17} {'combined rel L2':>16} {'worst point':>12}")
    for dt in a.dt:
        euler, rk4 = path("euler", dt, a.T), path("rk4", dt, a.T)
        diff = euler - rk4
        per_var = np.linalg.norm(diff, axis=0) / np.linalg.norm(rk4, axis=0)  # x, y, z separately
        combined = np.linalg.norm(diff) / np.linalg.norm(rk4)                 # (x, y, z) as one point
        worst = np.abs(diff).max()                                            # biggest single miss
        print(f"{dt:>8g} {len(rk4) - 1:>9,} {per_var.max():>17.2e} {combined:>16.2e} {worst:>12.2e}")


if __name__ == "__main__":
    main()
