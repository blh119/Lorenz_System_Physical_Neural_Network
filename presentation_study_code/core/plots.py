"""
Plots for a trained PINN (Part 1f of the talk).

    plot_errors        pointwise error |PINN - reference| for x, y, z (log scale)
    plot_error_3d      3D distance error over time, plus the path coloured by error
    plot_reference_3d  the RK4 reference in 3D
    plot_predicted_3d  the PINN's path in 3D drawn over the reference
    plot_time_series   x(t), y(t), z(t): PINN vs reference
    plot_losses        every loss term per step, warm-up and L-BFGS shaded
    plot_loss_minima   only the steps where the total loss hit a new low
    animate_prediction the PINN drawing its path (gif / mp4)

Usage:
    vis = Lorenz_Visuals(trained_solver, save_dir="plots")
    vis.plot_all()
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.animation import FuncAnimation


class Lorenz_Visuals:
    """Plots for a trained Lorenz_PINN_solver.

    Takes the solver *after* training and predict() have run, and reads from:
        solver.pred_df  : t, x_pos/y_pos/z_pos (reference), x_pinn/y_pinn/z_pinn (PINN)
        solver.loss_df  : one row per epoch with total, data, physics losses
        solver.sample_list / dt_list / train_dt : the points the PINN trained on

    Every plot method returns its figure, and saves it if you pass save_path.
    """

    VARS = ["x", "y", "z"]
    COLORS = {"x": "tab:blue", "y": "tab:orange", "z": "tab:green"}
    LOSS_COLORS = {"total": "black", "data": "tab:blue", "physics": "tab:red"}

    def __init__(self, solver, save_dir=None):

        if not hasattr(solver, "pred_df"):
            raise ValueError("Run solver.predict() (or pinn_pipeline) before making visuals.")

        self.solver = solver
        self.pred_df = solver.pred_df
        self.loss_df = solver.loss_df
        self.train_dt = solver.train_dt

        # The 200 points the PINN actually trained on, so plots can mark them
        self.sample_df = solver.sample_list[solver.dt_list.index(solver.train_dt)]

        # Physics weight is 0 until warmup_epochs, ramps until 2 * warmup_epochs
        self.warmup_epochs = getattr(solver, "warmup_epochs", 0)

        # Rows after this epoch number are L-BFGS steps, not Adam/SGD epochs
        self.first_stage_epochs = getattr(solver, "first_stage_epochs", None)

        self.save_dir = save_dir
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _slice(self, n_steps):
        """First n_steps rows of pred_df (all rows if None).

        A "step" is one row of pred_df. With dt = 1e-4 and predict(every=1),
        n_steps=2500 means the first 0.25 seconds.
        """
        if n_steps is None:
            return self.pred_df
        return self.pred_df.iloc[:n_steps]

    def _save(self, fig, save_path):
        if save_path is None:
            return
        if self.save_dir is not None and not os.path.isabs(save_path):
            save_path = os.path.join(self.save_dir, save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    def _log_labels(self, ax):
        """Label minor log ticks too. When the data spans only one or two
        decades, matplotlib otherwise shows almost no numbers on the y-axis."""
        ax.yaxis.set_minor_formatter(
            ticker.LogFormatterSciNotation(labelOnlyBase=False, minor_thresholds=(2, 0.5)))
        ax.tick_params(axis="y", which="minor", labelsize=7)

    def _shade_warmup(self, ax):
        """Shade the epochs where the physics weight was 0 or still ramping."""
        w = self.warmup_epochs
        if w and w > 0:
            ax.axvspan(1, w, color="gray", alpha=0.12, label="data only (physics off)")
            ax.axvspan(w, 2 * w, color="gray", alpha=0.06, label="physics ramping up")

    def _shade_lbfgs(self, ax):
        """Shade the L-BFGS stage, which comes after the Adam/SGD epochs."""
        start = self.first_stage_epochs
        end = self.loss_df["epoch"].max()
        if start is not None and end > start:
            ax.axvspan(start, end, color="tab:green", alpha=0.08, label="L-BFGS")

    # ------------------------------------------------------------------
    # 1 & 2. 3D trajectories: reference and predicted
    # ------------------------------------------------------------------

    def plot_reference_3d(self, n_steps=None, show_samples=True, save_path=None):
        """Reference trajectory in (x, y, z) space."""

        df = self._slice(n_steps)
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(projection="3d")

        ax.plot(df["x_pos"], df["y_pos"], df["z_pos"], color="black", lw=1.2, label="reference")

        if show_samples:
            s = self.sample_df[self.sample_df["t"] <= df["t"].iloc[-1]]
            ax.scatter(s["x_pos"], s["y_pos"], s["z_pos"], color="tab:red", s=8,
                       label=f"training samples (n={len(s)})")

        ax.scatter(*df[["x_pos", "y_pos", "z_pos"]].iloc[0], color="green", s=40, label="start")
        self._label_3d(ax, f"Reference solution ({self.solver.method.upper()}, dt = {self.train_dt:g})")
        self._save(fig, save_path)
        return fig

    def plot_predicted_3d(self, n_steps=None, show_reference=False, save_path=None):
        """PINN predicted trajectory in (x, y, z) space.

        show_reference=True draws the reference path faintly underneath for comparison.
        """
        df = self._slice(n_steps)
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(projection="3d")

        if show_reference:
            ax.plot(df["x_pos"], df["y_pos"], df["z_pos"], color="gray", lw=1, alpha=0.5, label="reference")

        ax.plot(df["x_pinn"], df["y_pinn"], df["z_pinn"], color="tab:red", lw=1.4, label="PINN prediction")
        ax.scatter(*df[["x_pinn", "y_pinn", "z_pinn"]].iloc[0], color="green", s=40, label="start")
        self._label_3d(ax, "Predicted solution (PINN)")
        self._save(fig, save_path)
        return fig

    def _label_3d(self, ax, title):
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)

    # ------------------------------------------------------------------
    # 3. x, y, z over time for a chosen number of time steps
    # ------------------------------------------------------------------

    def plot_time_series(self, n_steps=None, show_samples=True, save_path=None):
        """x(t), y(t), z(t): PINN vs reference, one panel per variable.

        n_steps limits the plot to the first n_steps rows, e.g. to zoom in
        on the fast transient around t = 0.3.
        """
        df = self._slice(n_steps)
        t_end = df["t"].iloc[-1]
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

        for ax, v in zip(axes, self.VARS):
            ax.plot(df["t"], df[f"{v}_pos"], color="black", lw=1.5, label="reference")
            ax.plot(df["t"], df[f"{v}_pinn"], color=self.COLORS[v], lw=1.5, ls="--", label="PINN")
            if show_samples:
                s = self.sample_df[self.sample_df["t"] <= t_end]
                ax.scatter(s["t"], s[f"{v}_pos"], color="tab:red", s=8, zorder=3, label="training samples")
            ax.set_ylabel(v)
            ax.grid(alpha=0.3)

        axes[0].legend(loc="upper right", fontsize=8)
        axes[-1].set_xlabel("t")
        axes[0].set_title(f"PINN vs reference over {len(df)} time steps (t = 0 to {t_end:.3f})")
        fig.tight_layout()
        self._save(fig, save_path)
        return fig

    def animate_prediction(self, n_steps=None, frames=200, interval=30, save_path=None):
        """Animate the PINN tracing its trajectory in 3D next to the reference.

        frames   : number of animation frames (n_steps rows are split evenly across them)
        save_path: ".gif" (needs pillow) or ".mp4" (needs ffmpeg). In a Jupyter
                   notebook you can display it with
                   from IPython.display import HTML; HTML(anim.to_jshtml())
        """
        df = self._slice(n_steps)
        idx = np.linspace(1, len(df), frames).astype(int)

        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(projection="3d")

        # Fix the axes up front so the view doesn't jump as the line grows
        for setter, v in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], self.VARS):
            lo = min(df[f"{v}_pos"].min(), df[f"{v}_pinn"].min())
            hi = max(df[f"{v}_pos"].max(), df[f"{v}_pinn"].max())
            pad = 0.05 * (hi - lo)
            setter(lo - pad, hi + pad)

        ref_line, = ax.plot([], [], [], color="gray", lw=1, alpha=0.6, label="reference")
        pinn_line, = ax.plot([], [], [], color="tab:red", lw=1.5, label="PINN")
        head, = ax.plot([], [], [], "o", color="tab:red", ms=5)
        self._label_3d(ax, "")

        def update(k):
            n = idx[k]
            part = df.iloc[:n]
            ref_line.set_data_3d(part["x_pos"], part["y_pos"], part["z_pos"])
            pinn_line.set_data_3d(part["x_pinn"], part["y_pinn"], part["z_pinn"])
            last = part.iloc[-1]
            head.set_data_3d([last["x_pinn"]], [last["y_pinn"]], [last["z_pinn"]])
            ax.set_title(f"PINN prediction, t = {last['t']:.3f}")
            return ref_line, pinn_line, head

        anim = FuncAnimation(fig, update, frames=len(idx), interval=interval, blit=False)

        if save_path is not None:
            if self.save_dir is not None and not os.path.isabs(save_path):
                save_path = os.path.join(self.save_dir, save_path)
            anim.save(save_path, writer="pillow" if save_path.endswith(".gif") else "ffmpeg")
        return anim

    # ------------------------------------------------------------------
    # 4. Error between reference and prediction, log scale
    # ------------------------------------------------------------------

    def plot_errors(self, n_steps=None, show_samples=True, save_path=None):
        """|PINN - reference| for x, y, z over time on a log y-axis.

        Log scale because the error can span several orders of magnitude:
        tiny near the initial condition, much larger in the fast transient.
        Vertical ticks at the bottom mark where training samples were taken,
        so you can see whether error is lower right at the data points.
        """
        df = self._slice(n_steps)
        fig, ax = plt.subplots(figsize=(10, 4.5))

        for v in self.VARS:
            err = np.abs(df[f"{v}_pinn"] - df[f"{v}_pos"])
            # clip at a tiny floor so exact zeros don't break the log axis
            ax.semilogy(df["t"], np.maximum(err, 1e-12), color=self.COLORS[v], lw=1.2, label=f"|{v} error|")

        if show_samples:
            s = self.sample_df[self.sample_df["t"] <= df["t"].iloc[-1]]
            ax.plot(s["t"], np.zeros(len(s)), "|", color="tab:red", ms=8,
                    transform=ax.get_xaxis_transform(), label="training samples")

        ax.set_xlabel("t")
        ax.set_ylabel("absolute error (log scale)")
        ax.set_title("Pointwise error: PINN vs reference")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        fig.tight_layout()
        self._save(fig, save_path)
        return fig

    # ------------------------------------------------------------------
    # 5. Total loss and each term, every epoch
    # ------------------------------------------------------------------

    def plot_losses(self, weighted=False, save_path=None):
        """Total loss and each term across all epochs (log scale).

        weighted=False shows the raw terms (what each loss actually is).
        weighted=True multiplies each by its weight, so you see how much
        each one contributes to the total the optimizer is minimizing.
        """
        df = self.loss_df
        s = self.solver
        fig, ax = plt.subplots(figsize=(10, 5))
        self._shade_warmup(ax)
        self._shade_lbfgs(ax)

        if weighted:
            # physics weight follows the warm-up ramp, so rebuild it per epoch
            w = self.warmup_epochs
            if w and w > 0:
                ramp = np.clip((df["epoch"] - w) / w, 0.0, 1.0)
            else:
                ramp = 1.0
            terms = {"data": s.w_data * df["data"],
                     "physics": s.w_phys_target * ramp * df["physics"]}
        else:
            terms = {"data": df["data"], "physics": df["physics"]}

        ax.semilogy(df["epoch"], df["total"], color=self.LOSS_COLORS["total"], lw=1.5, label="total")
        for name, values in terms.items():
            ax.semilogy(df["epoch"], values, color=self.LOSS_COLORS[name], lw=1, alpha=0.85, label=name)

        ax.set_xlabel("epoch (Adam/SGD), then L-BFGS step")
        ax.set_ylabel("loss (log scale)")
        ax.set_title("Loss terms per epoch" + (" (weighted)" if weighted else " (unweighted)"))
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        fig.tight_layout()
        self._save(fig, save_path)
        return fig

    # ------------------------------------------------------------------
    # 6. Losses only at the epochs where the total hit a new minimum
    # ------------------------------------------------------------------

    def get_minima(self, start_epoch=None):
        """Rows of loss_df where the total loss reached a new lowest value.

        The raw loss bounces around from step to step (Adam steps and fresh
        random collocation points each epoch). Keeping only the epochs where
        the total beat every earlier epoch gives the clean "best so far" path.

        start_epoch defaults to the end of the warm-up. Before that the total
        loss isn't comparable, because the physics weight is still changing.
        """
        df = self.loss_df
        if start_epoch is None:
            start_epoch = 2 * self.warmup_epochs if self.warmup_epochs else 1
        df = df[df["epoch"] >= start_epoch]

        best_before = df["total"].cummin().shift(1, fill_value=np.inf)
        return df[df["total"] < best_before]

    def plot_loss_minima(self, start_epoch=None, save_path=None):
        """Total, physics, and data loss plotted only at new-minimum epochs."""
        minima = self.get_minima(start_epoch)
        fig, ax = plt.subplots(figsize=(10, 5))
        self._shade_lbfgs(ax)

        for name in ["total", "physics", "data"]:
            ax.semilogy(minima["epoch"], minima[name], marker="o", ms=3, lw=1,
                        color=self.LOSS_COLORS[name], label=name)

        ax.set_xlabel("epoch (Adam/SGD), then L-BFGS step")
        ax.set_ylabel("loss (log scale)")
        self._log_labels(ax)
        ax.set_title(f"Losses at new minima of the total loss ({len(minima)} of {len(self.loss_df)} epochs)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        fig.tight_layout()
        self._save(fig, save_path)
        return fig

    # ------------------------------------------------------------------
    # Extra: parameter convergence for the inverse problem
    # ------------------------------------------------------------------

    def plot_parameters(self, true_params=(10.0, 28.0, 8 / 3), save_path=None):
        """sigma, rho, beta per epoch. Only meaningful when inverse=True."""
        if "sigma" not in self.loss_df.columns:
            raise ValueError("No parameter history: this solver was trained with inverse=False.")

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, name, true in zip(axes, ["sigma", "rho", "beta"], true_params):
            ax.plot(self.loss_df["epoch"], self.loss_df[name], color="tab:blue", label="learned")
            ax.axhline(true, color="black", ls="--", lw=1, label=f"true = {true:.3f}")
            ax.set_title(name)
            ax.set_xlabel("epoch")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        self._save(fig, save_path)
        return fig

    # ------------------------------------------------------------------
    # Everything at once
    # ------------------------------------------------------------------


    def plot_all(self, n_steps=None, show=True):
        """Make every static plot. Saves them too if save_dir was given."""
        save = self.save_dir is not None
        figs = {
            "reference_3d": self.plot_reference_3d(n_steps, save_path="reference_3d.png" if save else None),
            "predicted_3d": self.plot_predicted_3d(n_steps, show_reference=True,
                                                   save_path="predicted_3d.png" if save else None),
            "time_series": self.plot_time_series(n_steps, save_path="time_series.png" if save else None),
            "errors": self.plot_errors(n_steps, save_path="errors.png" if save else None),
            "error_3d": self.plot_error_3d(n_steps, save_path="error_3d.png" if save else None),
            "losses": self.plot_losses(save_path="losses.png" if save else None),
            "loss_minima": self.plot_loss_minima(save_path="loss_minima.png" if save else None),
        }
        if "sigma" in self.loss_df.columns:
            figs["parameters"] = self.plot_parameters(save_path="parameters.png" if save else None)
        if show:
            plt.show()
        return figs

    # ------------------------------------------------------------------
    # 3D error: one number per time point
    # ------------------------------------------------------------------

    def plot_error_3d(self, n_steps=None, save_path=None):
        """Left: err_3d = sqrt(x_err^2 + y_err^2 + z_err^2) over time (log scale),
        with the 1e-4 target dashed. Right: the reference path in 3D, coloured by
        that error, so you can see where on the butterfly the network is weakest."""
        df = self._slice(n_steps)
        fig = plt.figure(figsize=(13, 5))
        ax = fig.add_subplot(1, 2, 1)
        ax.semilogy(df["t"], np.maximum(df["err_3d"], 1e-12), color="black", lw=1.2, label="3D distance error")
        ax.axhline(1e-4, color="gray", ls="--", lw=1, label="1e-4 target")
        ax.set_xlabel("t")
        ax.set_ylabel("|PINN - reference| in (x, y, z) space")
        ax.set_title("3D distance error over time")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)

        ax3 = fig.add_subplot(1, 2, 2, projection="3d")
        err = np.log10(np.maximum(df["err_3d"].values, 1e-12))
        sc = ax3.scatter(df["x_pos"], df["y_pos"], df["z_pos"], c=err, cmap="viridis", s=2)
        cb = fig.colorbar(sc, ax=ax3, shrink=0.7, pad=0.1)
        cb.set_label("log10(3D error)")
        ax3.set_xlabel("x")
        ax3.set_ylabel("y")
        ax3.set_zlabel("z")
        ax3.set_title("Reference path coloured by the PINN's 3D error")
        fig.tight_layout()
        self._save(fig, save_path)
        return fig
