"""
Slide 3 (forecast sensitivity): what a tiny starting error does in the Lorenz system.

Two RK4 runs (dt = 1e-3, t from 0 to 30) that start 1e-4 apart:
    A starts at (1, 1, 1)
    B starts at (1.0001, 1, 1)
The script plots x(t) for both and the 3D gap ||A(t) - B(t)|| on a log scale,
and prints when the gap first passes 1e-3, 1e-2, 0.1, 1 and 10.

What it shows (the numbers it prints):
    the gap passes 1e-3 at t = 0.22, then stays small while the path makes
    calm loops on one wing; it passes 1e-2 at t = 14.0, 0.1 at 18.3, 1 at 21.3
    and 10 at 21.5. The growth is fastest around the wing flips (t = 13.5 to 19),
    which is why errors at a hand-off matter most near a flip.

Run:
    python part1_forecast_sensitivity.py                 # saves runs/sensitivity.png
    python part1_forecast_sensitivity.py --out my.png
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0


def f(u):
    """Lorenz right-hand side for one state u = (x, y, z)."""
    return np.array([SIGMA * (u[1] - u[0]), u[0] * (RHO - u[2]) - u[1], u[0] * u[1] - BETA * u[2]])


def rk4_path(u0, T=30.0, dt=1e-3):
    """Classic RK4 from u0 over [0, T]. Returns times and an (n + 1, 3) array."""
    n = int(round(T / dt))
    U = np.empty((n + 1, 3))
    U[0] = u = np.array(u0, float)
    for i in range(n):
        k1 = f(u)
        k2 = f(u + dt / 2 * k1)
        k3 = f(u + dt / 2 * k2)
        k4 = f(u + dt * k3)
        u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        U[i + 1] = u
    return np.linspace(0, T, n + 1), U


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, default=30.0)
    p.add_argument("--delta", type=float, default=1e-4, help="starting offset in x")
    p.add_argument("--out", default="runs/sensitivity.png")
    a = p.parse_args()

    t, A = rk4_path([1, 1, 1], a.T)
    _, B = rk4_path([1 + a.delta, 1, 1], a.T)
    gap = np.linalg.norm(A - B, axis=1)
    for level in (1e-3, 1e-2, 1e-1, 1, 10):
        hit = np.argmax(gap > level)
        print(f"gap first above {level:g} at t = {t[hit]:.2f}" if gap[hit] > level else f"gap never above {level:g}")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True)
    a1.plot(t, A[:, 0], color="black", lw=1.2, label="start (1, 1, 1)")
    a1.plot(t, B[:, 0], color="tab:pink", lw=1.2, ls="--", label=f"start ({1 + a.delta:g}, 1, 1)")
    a1.set_ylabel("x")
    a1.legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    a2.semilogy(t, gap, color="tab:pink", lw=1.4, label="3D gap between the two paths")
    a2.axhline(1e-4, color="tab:blue", ls="--", lw=0.9, label="project target 1e-4")
    a2.set_xlabel("t")
    a2.set_ylabel("gap (log scale)")
    a2.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
