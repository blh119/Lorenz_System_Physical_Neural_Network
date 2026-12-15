"""
The physics-informed neural network (Part 1c to 1e of the talk).

A PINN here is a small network  t -> (x, y, z)  that is graded on two things:

    1. Data loss    : match a handful of points sampled from the RK4 path
    2. Physics loss : at thousands of other times, the slope of the network's
                      curve, d(network)/dt, must equal the Lorenz right-hand side
                      f(x, y, z). TensorFlow computes d/dt exactly with
                      automatic differentiation (tf.GradientTape).

    total loss = w_data * data + w_phys * physics

The starting point (1, 1, 1) needs no loss term of its own. It is built into
the output formula (the "hard initial condition", see predict_state), so the
network starts there exactly whatever its weights are. An initial-condition
loss would always be 0, so this version leaves it out.

Training is two stages:
    Adam   (10,000 steps, learning rate 1e-2 with cosine decay to 1e-4):
           robust far from the answer, finds the right valley.
    L-BFGS (up to 5,000 to 20,000 steps, via SciPy):
           uses curvature to polish the last digits. Needs a fixed loss, so the
           physics points switch from random-every-step to a fixed grid.

The tuned setup that worked (T = 1):
    4 hidden layers x 64 tanh units (12,803 weights), float64, hard initial
    condition, RK4 data at dt = 1e-4, 200 data points, 2,000 physics points per
    Adam step, 4,000 fixed physics points for L-BFGS, loss weights (1, 1),
    1,000 data-only warm-up steps then 1,000 steps ramping the physics in, seed 99.
    Result: relative L2 1.4e-6, worst point 5.5e-5 (target 1e-4).

Every other experiment in this repo is a subclass that changes only where the
data or physics points go, or which settings are used.
"""

import numpy as np
import pandas as pd
import tensorflow as tf

from core.lorenz import Lorenz

# 64-bit floats everywhere (about 16 significant digits instead of 7), so
# rounding noise stays far below the 1e-4 target.
DTYPE = tf.float64
tf.keras.backend.set_floatx("float64")


class Lorenz_PINN_solver(Lorenz):

    def __init__(self, hidden_layers=4, units=64, learning_rate=1e-2,
                 n_colloc=2000, loss_weights=(1.0, 1.0),
                 warmup_epochs=1000, inverse=False, seed=99,
                 optimizer="adam", lr_final_fraction=0.01, lbfgs_iters=20000,
                 n_colloc_lbfgs=4000, **lorenz_kwargs):
        """
        hidden_layers, units : size of the network (4 x 64 is the tuned size)
        learning_rate        : Adam/SGD starting learning rate
        n_colloc             : physics (collocation) points drawn fresh each Adam step
        loss_weights         : (data weight, physics weight). (1, 1) for T = 1;
                               (100, 1) is the data-weight fix for long T
        warmup_epochs        : data-only steps; then the physics weight ramps
                               0 -> 1 over another warmup_epochs steps
        inverse              : if True, sigma / rho / beta are learned too
        optimizer            : "adam" or "sgd" (plain stochastic gradient descent)
        lr_final_fraction    : cosine decay from learning_rate to learning_rate * this
        lbfgs_iters          : L-BFGS steps after Adam (0 turns it off)
        n_colloc_lbfgs       : fixed, evenly spaced physics points used by L-BFGS
        lorenz_kwargs        : passed to Lorenz (T, dt, x0, y0, z0, method, ...)
        """
        super().__init__(**lorenz_kwargs)

        tf.random.set_seed(seed)
        self.seed = seed
        self.hidden_layers = hidden_layers
        self.units = units
        self.learning_rate = learning_rate
        self.n_colloc = n_colloc
        self.w_data, self.w_phys_target = loss_weights
        self.warmup_epochs = warmup_epochs
        if optimizer not in ("adam", "sgd"):
            raise ValueError("optimizer must be 'adam' or 'sgd'")
        self.optimizer_name = optimizer
        self.lr_final_fraction = lr_final_fraction
        self.lbfgs_iters = lbfgs_iters
        self.n_colloc_lbfgs = n_colloc_lbfgs

        # The physics weight changes during training (warm-up ramp), so it must
        # be a tf.Variable. A Python float would be frozen into the compiled graph.
        self.w_phys = tf.Variable(0.0, dtype=DTYPE, trainable=False)
        self.inverse = inverse
        self.loss_history = []

    # ------------------------------------------------------------------
    # 1. Sampling: which reference points the network gets to see
    # ------------------------------------------------------------------

    def sample_system(self, dt=.0001, n_sample=200):
        """Stratified sampling: cut [0, T] into n_sample equal time bins and take
        one random point from each, so there are no big holes in the data."""
        current_df = self.lorenz_df.loc[self.lorenz_df["dt"] == dt, ].reset_index(drop=True)
        time_bins = pd.cut(current_df["t"], bins=n_sample)
        sample = (current_df.groupby(time_bins, observed=True)
                            .sample(n=1, random_state=self.seed)
                            .sort_values("t")
                            .reset_index(drop=True))
        self.sample_list.append(sample)

    def get_samples(self, n_sample=200):
        for current_dt in self.dt_list:
            self.sample_system(current_dt, n_sample)

    def sample_pipeline(self, n_sample=200):
        self.lorenz_pipeline()   # build the RK4 (or Euler) reference
        self.get_samples(n_sample)

    # ------------------------------------------------------------------
    # 2. Turn the sample into tensors
    # ------------------------------------------------------------------

    def prepare_training_data(self, dt=.0001):
        sample = self.sample_list[self.dt_list.index(dt)]
        self.train_dt = dt
        cols = ["x_pos", "y_pos", "z_pos"]

        # Data points: shape (n, 1) for time, (n, 3) for the state
        self.t_data = tf.constant(sample[["t"]].values, dtype=DTYPE)
        self.state_data = tf.constant(sample[cols].values, dtype=DTYPE)

        # Initial condition (1, 1, 1): built into predict_state exactly
        self.state_ic = tf.constant([[self.x0, self.y0, self.z0]], dtype=DTYPE)

        # Output scaling. z reaches ~48 while x stays near 20, so without
        # dividing by each variable's spread, z would dominate every loss.
        self.state_mean = tf.constant(sample[cols].mean().values.reshape(1, 3), dtype=DTYPE)
        self.state_std = tf.constant(sample[cols].std().values.reshape(1, 3), dtype=DTYPE)

    # ------------------------------------------------------------------
    # 3. The network
    # ------------------------------------------------------------------

    def build_network(self, initial_params=None):
        """1 input (time) -> hidden_layers x units tanh -> 3 outputs.

        tanh, not ReLU: the physics loss takes d/dt of the output, and tanh is
        smooth everywhere while ReLU has corners.
        initial_params: starting (sigma, rho, beta) guesses, only used with inverse=True.
        """
        inputs = tf.keras.Input(shape=(1,))
        h = inputs
        for _ in range(self.hidden_layers):
            h = tf.keras.layers.Dense(self.units, activation="tanh",
                                      kernel_initializer="glorot_normal")(h)
        outputs = tf.keras.layers.Dense(3)(h)   # x, y, z (scaled)
        self.model = tf.keras.Model(inputs, outputs)

        if initial_params is None:
            initial_params = (self.sigma, self.rho, self.beta)
        s0, r0, b0 = initial_params
        self.sigma_tf = tf.Variable(s0, dtype=DTYPE, trainable=self.inverse)
        self.rho_tf = tf.Variable(r0, dtype=DTYPE, trainable=self.inverse)
        self.beta_tf = tf.Variable(b0, dtype=DTYPE, trainable=self.inverse)

        self.train_vars = list(self.model.trainable_variables)
        if self.inverse:
            self.train_vars += [self.sigma_tf, self.rho_tf, self.beta_tf]

    def predict_state(self, t):
        """Physical time in, physical (x, y, z) out.

        Input scaling : t in [0, T] -> [-1, 1]
        Hard IC       : X(t) = X0 + (t / T) * N(t) * std
                        At t = 0 the factor t/T is 0, so X(0) = X0 exactly,
                        whatever the weights are.
        The scaling is inside this function, so when GradientTape takes d/dt
        the chain rule through it is handled automatically.
        """
        t_norm = 2.0 * t / self.T - 1.0
        out = self.model(t_norm)
        return self.state_ic + (t / self.T) * out * self.state_std

    # ------------------------------------------------------------------
    # 4. The physics residual: how badly the curve breaks the equations
    # ------------------------------------------------------------------

    def physics_residual(self, t):
        # Inner tape: derivatives of the state with respect to TIME.
        # persistent=True lets us ask for three gradients from one tape.
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(t)
            state = self.predict_state(t)
            x = state[:, 0:1]
            y = state[:, 1:2]
            z = state[:, 2:3]

        dx_dt = tape.gradient(x, t)
        dy_dt = tape.gradient(y, t)
        dz_dt = tape.gradient(z, t)
        del tape

        # What the slopes SHOULD be, from the Lorenz equations
        f_x = self.sigma_tf * (y - x)
        f_y = self.rho_tf * x - y - x * z
        f_z = x * y - self.beta_tf * z

        residual = tf.concat([dx_dt - f_x, dy_dt - f_y, dz_dt - f_z], axis=1)

        # Put the residual in the same scaled units as the data loss.
        # Raw slopes can be in the hundreds and would swamp the data loss.
        return residual * (self.T / 2.0) / self.state_std

    # ------------------------------------------------------------------
    # 5. Loss and training
    # ------------------------------------------------------------------

    def random_colloc(self):
        """Fresh physics points for one Adam/SGD step, uniform on [0, T]."""
        return tf.random.uniform((self.n_colloc, 1), 0.0, self.T, dtype=DTYPE)

    def fixed_colloc(self):
        """Evenly spaced physics points for L-BFGS on [0, T]."""
        return tf.reshape(tf.linspace(tf.constant(0.0, DTYPE), self.T, self.n_colloc_lbfgs), (-1, 1))

    def compute_loss(self, t_colloc=None):
        # Data loss: mean squared miss at the sampled points, each variable
        # divided by its spread so x, y, z count equally
        pred_data = self.predict_state(self.t_data)
        loss_data = tf.reduce_mean(tf.square((pred_data - self.state_data) / self.state_std))

        # Physics loss: mean squared residual at the collocation points
        if t_colloc is None:
            t_colloc = self.random_colloc()
        loss_phys = tf.reduce_mean(tf.square(self.physics_residual(t_colloc)))

        # No initial-condition term: the hard IC in predict_state makes
        # X(0) = (1, 1, 1) exactly, so such a term would always be 0.
        total = self.w_data * loss_data + self.w_phys * loss_phys
        return total, loss_data, loss_phys

    def _train_step(self):
        # Outer tape: derivatives of the loss with respect to the WEIGHTS
        with tf.GradientTape() as tape:
            total, loss_data, loss_phys = self.compute_loss()
        grads = tape.gradient(total, self.train_vars)
        self.optimizer.apply_gradients(zip(grads, self.train_vars))
        return total, loss_data, loss_phys

    def build_optimizer(self, epochs):
        lr = self.learning_rate
        if self.lr_final_fraction is not None:
            # Cosine decay: big steps early to find the valley, small steps late to settle
            lr = tf.keras.optimizers.schedules.CosineDecay(
                self.learning_rate, decay_steps=epochs, alpha=self.lr_final_fraction)

        if self.optimizer_name == "sgd":
            self.optimizer = tf.keras.optimizers.SGD(learning_rate=lr)
        else:
            self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

        # Compile the step after the optimizer exists so the graph uses it
        self.train_step = tf.function(self._train_step)

    def train(self, epochs=10000, print_every=1000):
        """Stage 1 (Adam or SGD) for `epochs` steps, then stage 2 (L-BFGS)."""
        self.first_stage_epochs = epochs   # L-BFGS steps are numbered after these
        self.build_optimizer(epochs)

        for epoch in range(1, epochs + 1):

            # Physics warm-up: fit the data first, then phase the physics in.
            # Turning physics on at full strength from step 1 tends to trap the
            # network in a smooth, wrong curve that ignores the data.
            if self.warmup_epochs > 0:
                ramp = (epoch - self.warmup_epochs) / self.warmup_epochs
                ramp = min(1.0, max(0.0, ramp))   # 0 for the first phase, then 0 -> 1
            else:
                ramp = 1.0
            self.w_phys.assign(self.w_phys_target * ramp)

            total, l_data, l_phys = self.train_step()

            record = {"epoch": epoch, "total": float(total), "data": float(l_data),
                      "physics": float(l_phys)}
            if self.inverse:
                record.update({"sigma": float(self.sigma_tf), "rho": float(self.rho_tf),
                               "beta": float(self.beta_tf)})
            self.loss_history.append(record)

            if epoch % print_every == 0 or epoch == 1:
                msg = (f"epoch {epoch:6d} | total {record['total']:.3e} | data {record['data']:.3e}"
                       f" | physics {record['physics']:.3e}")
                if self.inverse:
                    msg += f" | sigma {record['sigma']:.3f} rho {record['rho']:.3f} beta {record['beta']:.3f}"
                print(msg)

        if self.lbfgs_iters > 0:
            self.train_lbfgs(start_epoch=epochs, print_every=print_every)

        self.loss_df = pd.DataFrame(self.loss_history)

    def train_lbfgs(self, start_epoch=0, print_every=1000):
        """Stage 2: L-BFGS via scipy.optimize.minimize(method="L-BFGS-B").

        L-BFGS remembers the last 50 (step, change-in-gradient) pairs and uses
        them to estimate the curvature of the loss, so near a minimum it can
        jump most of the way to the bottom in one step. Its curvature estimate
        is built from differences between gradients, so the loss must be the
        same function every call: physics weight at full value and a fixed
        grid of physics points.
        """
        from scipy.optimize import minimize

        self.w_phys.assign(self.w_phys_target)
        t_colloc = self.fixed_colloc()
        shapes = [v.shape for v in self.train_vars]
        sizes = [int(np.prod(sh)) for sh in shapes]

        # SciPy works with one flat vector; these two helpers convert back and forth
        def set_weights(flat):
            parts = tf.split(tf.constant(flat, dtype=DTYPE), sizes)
            for v, part, sh in zip(self.train_vars, parts, shapes):
                v.assign(tf.reshape(part, sh))

        @tf.function
        def loss_and_grad():
            with tf.GradientTape() as tape:
                losses = self.compute_loss(t_colloc)
            grads = tape.gradient(losses[0], self.train_vars)
            flat = tf.concat([tf.reshape(g, [-1]) for g in grads], axis=0)
            return losses, flat

        last = {}

        def fun(flat):
            set_weights(flat)
            losses, grad = loss_and_grad()
            last["losses"] = [float(l) for l in losses]
            return last["losses"][0], grad.numpy()

        step = [start_epoch]

        def callback(_):
            step[0] += 1
            total, l_data, l_phys = last["losses"]
            record = {"epoch": step[0], "total": total, "data": l_data,
                      "physics": l_phys}
            if self.inverse:
                record.update({"sigma": float(self.sigma_tf), "rho": float(self.rho_tf),
                               "beta": float(self.beta_tf)})
            self.loss_history.append(record)
            if (step[0] - start_epoch) % print_every == 0:
                print(f"lbfgs {step[0] - start_epoch:6d} | total {total:.3e} | data {l_data:.3e}"
                      f" | physics {l_phys:.3e}")

        x0 = tf.concat([tf.reshape(v, [-1]) for v in self.train_vars], axis=0).numpy()
        # maxcor = 50 remembered pairs; ftol / gtol tiny so it does not stop early.
        # SciPy also stops at 15,000 loss evaluations (maxfun), which is what
        # ended the tuned run after 13,757 steps.
        result = minimize(fun, x0, jac=True, method="L-BFGS-B", callback=callback,
                          options={"maxiter": self.lbfgs_iters, "maxcor": 50,
                                   "ftol": 1e-16, "gtol": 1e-12})
        set_weights(result.x)
        print(f"L-BFGS stopped after {result.nit} steps: {result.message}")

    # ------------------------------------------------------------------
    # 6. Grade the result against the full reference path
    # ------------------------------------------------------------------

    def predict(self, every=1):
        """Evaluate the PINN at every reference time and compute the errors.

        pred_df columns:
            t, x_pos, y_pos, z_pos        reference (RK4)
            x_pinn, y_pinn, z_pinn        PINN
            x_err, y_err, z_err           PINN - reference (signed), per point
            err_3d                        straight-line distance in (x, y, z) space
        """
        ref = (self.lorenz_df.loc[self.lorenz_df["dt"] == self.train_dt]
                             .iloc[::every]
                             .reset_index(drop=True))

        t = tf.constant(ref[["t"]].values, dtype=DTYPE)
        pred = self.predict_state(t).numpy()

        self.pred_df = ref[["t", "x_pos", "y_pos", "z_pos"]].copy()
        self.pred_df["x_pinn"] = pred[:, 0]
        self.pred_df["y_pinn"] = pred[:, 1]
        self.pred_df["z_pinn"] = pred[:, 2]

        for v in ["x", "y", "z"]:
            self.pred_df[f"{v}_err"] = self.pred_df[f"{v}_pinn"] - self.pred_df[f"{v}_pos"]

        self.pred_df["err_3d"] = np.sqrt(self.pred_df["x_err"] ** 2
                                         + self.pred_df["y_err"] ** 2
                                         + self.pred_df["z_err"] ** 2)

        # Relative L2 per variable: ||pinn - ref|| / ||ref||
        for v in ["x", "y", "z"]:
            err = np.linalg.norm(self.pred_df[f"{v}_err"]) / np.linalg.norm(self.pred_df[f"{v}_pos"])
            print(f"relative L2 error {v}: {err:.3e}")

        # The headline number used everywhere: ||err_3d|| / ||(x, y, z)||
        ref_3d = np.sqrt((self.pred_df[["x_pos", "y_pos", "z_pos"]] ** 2).sum(axis=1))
        print(f"relative L2 error (x, y, z combined): "
              f"{np.linalg.norm(self.pred_df['err_3d']) / np.linalg.norm(ref_3d):.3e}")

        max_abs = self.pred_df[["x_err", "y_err", "z_err"]].abs().values.max()
        print(f"max absolute error (worst single point): {max_abs:.3e}")
        print(f"max 3D distance error: {self.pred_df['err_3d'].max():.3e}")
        return self.pred_df

    # ------------------------------------------------------------------
    # 7. Everything in order
    # ------------------------------------------------------------------

    def pinn_pipeline(self, dt=.0001, n_sample=200, epochs=10000,
                      print_every=1000, initial_params=None):
        self.sample_pipeline(n_sample)       # reference path + data sample
        self.prepare_training_data(dt)       # tensors and scaling
        self.build_network(initial_params)   # the network
        self.train(epochs, print_every)      # Adam, then L-BFGS
        return self.predict()                # errors against the reference


def relative_l2(pred_df, mask=None):
    """Combined relative L2 error (the headline score) on the rows in mask."""
    df = pred_df if mask is None else pred_df[mask]
    ref_3d = np.sqrt((df[["x_pos", "y_pos", "z_pos"]] ** 2).sum(axis=1))
    return float(np.linalg.norm(df["err_3d"]) / np.linalg.norm(ref_3d))


def max_abs_error(pred_df, mask=None):
    """Worst single-coordinate error at any one time."""
    df = pred_df if mask is None else pred_df[mask]
    return float(df[["x_err", "y_err", "z_err"]].abs().values.max())


def relative_l1(pred_df, mask=None):
    """Relative L1 error: sum of the 3D misses / sum of the reference sizes.

    A check on relative_l2. If the two are close, the error is spread evenly
    over time. If L1 is much smaller, a few large misses drive the L2.
    """
    df = pred_df if mask is None else pred_df[mask]
    ref_3d = np.sqrt((df[["x_pos", "y_pos", "z_pos"]] ** 2).sum(axis=1))
    return float(df["err_3d"].sum() / ref_3d.sum())


def max_3d_error(pred_df, mask=None, relative=False):
    """Worst 3D distance error at any one time.

    relative=True divides by the RMS size of the reference path,
    sqrt(mean(x^2 + y^2 + z^2)), so it can be compared with the 1e-4 goal.
    """
    df = pred_df if mask is None else pred_df[mask]
    d_max = float(df["err_3d"].max())
    if relative:
        ref_sq = (df[["x_pos", "y_pos", "z_pos"]] ** 2).sum(axis=1)
        d_max /= float(np.sqrt(ref_sq.mean()))
    return d_max
