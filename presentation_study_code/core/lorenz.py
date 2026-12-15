"""
The Lorenz system and the two step-by-step solvers (Part 1a and 1b of the talk).

    dx/dt = sigma * (y - x)
    dy/dt = x * (rho - z) - y        (written below as rho*x - y - x*z, same thing)
    dz/dt = x * y - beta * z

sigma = 10, rho = 28, beta = 8/3, starting point (x, y, z) = (1, 1, 1) at t = 0.

There is no formula for x(t), y(t), z(t), so the "true" path has to be built
one small time step at a time. This file does that two ways:

    Forward Euler : new = old + dt * slope_now
                    error shrinks like dt   (10x smaller dt -> 10x smaller error)
    RK4           : take four slope samples across the step and average them
                    error shrinks like dt^4 (10x smaller dt -> 10,000x smaller error)

At dt = 1e-4 over [0, 1], Euler is off by about 3e-3 (relative L2) and RK4 by
less than 1e-8. A PINN trained on Euler data can never beat Euler's own error,
so every PINN in this repo is trained and graded against RK4.

The PINN classes inherit from Lorenz, so a solver object always carries its own
reference path in self.lorenz_df.
"""

import numpy as np
import pandas as pd


class Lorenz:
    """Builds the reference path on [0, T] for one or more step sizes dt.

    sigma, rho, beta : the Lorenz constants
    dt               : list of step sizes; one full path is computed for each
    T                : end time
    x0, y0, z0       : starting point
    method           : "rk4" (default, used everywhere) or "euler"

    After lorenz_pipeline(), self.lorenz_df has one row per time step with
    columns sigma, beta, rho, t, x_pos, y_pos, z_pos, dt. The dt column tells
    you which step size a row belongs to.
    """

    def __init__(self, sigma=10., beta=8/3, rho=28.,
                 dt=[.001, .0001, .00001, .000001],
                 T=1.0, x0=1., y0=1., z0=1., method="rk4"):
        if method not in ("rk4", "euler"):
            raise ValueError("method must be 'rk4' or 'euler'")

        self.method = method
        self.sigma = sigma
        self.beta = beta
        self.rho = rho
        self.dt_list = dt
        self.T = T
        self.x0, self.y0, self.z0 = x0, y0, z0
        self.lorenz_list = []      # one dict of columns per dt
        self.sample_list = []      # filled later by the PINN's sampling step
        self.lorenz_df = pd.DataFrame(data=None)

    def __str__(self):
        return f"Sigma: {self.sigma}\nRho: {self.rho}\nBeta: {self.beta}"

    # ------------------------------------------------------------------
    # The equations
    # ------------------------------------------------------------------

    def derivatives(self, x, y, z):
        """The right-hand side f(x, y, z): how fast each variable changes right now."""
        dx = self.sigma * (y - x)
        dy = self.rho * x - y - x * z
        dz = x * y - self.beta * z
        return dx, dy, dz

    # ------------------------------------------------------------------
    # One step of each solver
    # ------------------------------------------------------------------

    def euler_step(self, x, y, z, dt):
        """Forward Euler: follow the slope at the start of the step for the whole step."""
        dx, dy, dz = self.derivatives(x, y, z)
        return x + dt * dx, y + dt * dy, z + dt * dz

    def rk4_step(self, x, y, z, dt):
        """Classic 4th-order Runge-Kutta.

        k1: slope at the start
        k2: slope at the midpoint, reached using k1
        k3: slope at the midpoint again, reached using k2
        k4: slope at the end, reached using k3
        Step with the weighted average (k1 + 2 k2 + 2 k3 + k4) / 6.
        """
        k1 = self.derivatives(x, y, z)
        k2 = self.derivatives(x + dt / 2 * k1[0], y + dt / 2 * k1[1], z + dt / 2 * k1[2])
        k3 = self.derivatives(x + dt / 2 * k2[0], y + dt / 2 * k2[1], z + dt / 2 * k2[2])
        k4 = self.derivatives(x + dt * k3[0], y + dt * k3[1], z + dt * k3[2])

        x += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        z += dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        return x, y, z

    # ------------------------------------------------------------------
    # A whole path
    # ------------------------------------------------------------------

    def get_ic_list(self, dt=1/10000):
        """Step from (x0, y0, z0) at t = 0 to t = T and keep every point.

        round() instead of int(): 1 / 1e-5 is 99999.99999999999 in floating
        point, and int() would silently drop the last step.
        """
        N = int(round(self.T / dt))
        x, y, z = self.x0, self.y0, self.z0

        self.x_list, self.y_list, self.z_list = [x], [y], [z]
        self.t_list = [0.0]

        for i in range(N):
            if self.method == "rk4":
                x, y, z = self.rk4_step(x, y, z, dt)
            else:
                x, y, z = self.euler_step(x, y, z, dt)
            self.x_list.append(x)
            self.y_list.append(y)
            self.z_list.append(z)
            self.t_list.append((i + 1) * dt)  # step count * dt avoids drift from repeated adding

    def get_lorenz_system(self):
        """Run get_ic_list once for every dt in dt_list."""
        for dt in self.dt_list:
            self.get_ic_list(dt=dt)
            n = len(self.x_list)
            self.lorenz_list.append({"sigma": [self.sigma] * n,
                                     "beta": [self.beta] * n,
                                     "rho": [self.rho] * n,
                                     "t": self.t_list,
                                     "x_pos": self.x_list,
                                     "y_pos": self.y_list,
                                     "z_pos": self.z_list,
                                     "dt": [dt] * n})

    def get_dataframe(self):
        """Stack every dt's path into one table, self.lorenz_df."""
        for current_list in self.lorenz_list:
            self.lorenz_df = pd.concat([self.lorenz_df, pd.DataFrame(current_list)])

    def lorenz_pipeline(self):
        self.get_lorenz_system()
        self.get_dataframe()


def rk4_state_at(t0, dt=1e-4, x0=1., y0=1., z0=1.):
    """The RK4 reference state at time t0 (used to start a window late, e.g. at t = 13)."""
    lz = Lorenz(dt=[dt], T=1.0)
    x, y, z = x0, y0, z0
    for _ in range(int(round(t0 / dt))):
        x, y, z = lz.rk4_step(x, y, z, dt)
    return x, y, z


def wing_flips(t, x):
    """Times where x changes sign between two reference points (the path changes wing)."""
    x = np.asarray(x)
    idx = np.where(np.sign(x[1:]) != np.sign(x[:-1]))[0]
    return np.asarray(t)[idx]
