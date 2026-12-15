"""How accurate are the Euler and RK4 reference solutions of the Lorenz system?

The PINN is scored against a numerically integrated reference path, so the
reference itself has to be much more accurate than the 1e-4 target. This
script measures that error for forward Euler and classic RK4 at several step
sizes.

Setup:
    Lorenz system with sigma = 10, rho = 28, beta = 8/3
    start at (x, y, z) = (1, 1, 1), integrate over t in [0, T] with T = 1

"Truth" is scipy's DOP853 solver at rtol = atol = 1e-14 (scipy raises rtol to
its floor of about 2.2e-14 and warns about it), evaluated on the same time
grid as the fixed-step solvers.

Error metric: relative L2 error over the whole path, computed separately for
x, y and z, and the worst of the three is reported:

    max over j in {x, y, z} of  ||a_j - b_j||_2 / ||b_j||_2

For each dt it prints Euler vs truth, RK4 vs truth, and Euler vs RK4.
This is the table on slide 4. Expected output (also saved in
results/euler_rk4_error_by_dt.csv at the top of this repository):

    dt=0.001   Euler=3.00e-02  RK4=1.62e-09  Euler vs RK4=3.00e-02
    dt=0.0001  Euler=2.96e-03  RK4=1.69e-13  Euler vs RK4=2.96e-03
    dt=1e-05   Euler=2.95e-04  RK4=4.15e-14  Euler vs RK4=2.95e-04

Euler is first order (error falls 10x per 10x smaller dt), RK4 is fourth
order until it hits floating-point round-off near 1e-14. The dt = 1e-6 row
works the same way but takes much longer to run.

Run (from presentation_study_code/):

    python part1_reference_check.py
"""
import numpy as np
from scipy.integrate import solve_ivp

sigma, rho, beta = 10.0, 28.0, 8/3
T, x0 = 1.0, np.array([1.0, 1.0, 1.0])


def f(t, s):
    x, y, z = s
    return np.array([sigma*(y - x), x*(rho - z) - y, x*y - beta*z])


def euler(dt):
    n = round(T/dt); s = np.empty((n+1, 3)); s[0] = x0
    for i in range(n):
        s[i+1] = s[i] + dt*f(0, s[i])
    return s


def rk4(dt):
    n = round(T/dt); s = np.empty((n+1, 3)); s[0] = x0
    for i in range(n):
        k1 = f(0, s[i]); k2 = f(0, s[i] + dt/2*k1)
        k3 = f(0, s[i] + dt/2*k2); k4 = f(0, s[i] + dt*k3)
        s[i+1] = s[i] + dt/6*(k1 + 2*k2 + 2*k3 + k4)
    return s


def worst_rel_l2(a, b):
    """Relative L2 error of a against b, worst of x, y, z."""
    return max(np.linalg.norm(a[:, j] - b[:, j]) / np.linalg.norm(b[:, j])
               for j in range(3))


if __name__ == "__main__":
    for dt in [1e-3, 1e-4, 1e-5, 1e-6]:
        t = np.linspace(0, T, round(T/dt) + 1)
        ref = solve_ivp(f, (0, T), x0, method="DOP853", t_eval=t,
                        rtol=1e-14, atol=1e-14).y.T   # high-accuracy reference
        e, r = euler(dt), rk4(dt)
        print(f"dt={dt:g}  Euler={worst_rel_l2(e, ref):.2e}  "
              f"RK4={worst_rel_l2(r, ref):.2e}  "
              f"Euler vs RK4={worst_rel_l2(e, r):.2e}", flush=True)
