"""
Part 1e and 1f: train the single PINN on [0, 1] with the setup that worked,
then make every plot.

Tuned setup (defaults below):
    network    4 hidden layers x 64 tanh units, float64, hard initial condition
    data       200 points from the RK4 path at dt = 1e-4 (2% of 10,001 points)
    physics    2,000 random points per Adam step, 4,000 fixed points for L-BFGS
    loss       data + physics, weights 1 and 1 (physics off for the first
               1,000 steps, then ramped up over steps 1,000 to 2,000).
               The start (1, 1, 1) is built in (hard IC), so there is no
               initial-condition loss term.
    stage 1    Adam, learning rate 1e-2 with cosine decay to 1e-4, 10,000 steps
    stage 2    L-BFGS, up to 20,000 steps (SciPy stopped at 13,757)
    seed       99
Result: relative L2 1.4e-6 (worst of x, y, z), combined 8.9e-7, worst single
point 5.5e-5, largest 3D distance 6.3e-5. About 19 minutes on 4 CPU cores.

Experiments behind the choices (change one flag to re-run them):
    --optimizer sgd --lr 0.005 --lbfgs 0     best SGD: 4.6e-2 (Adam 0.01 alone: 6.5e-5)
    --lr 1e-3 --lbfgs 0                      Adam 1e-3 alone: 1.9e-4
    --method euler                           Euler data: stuck at ~1.8e-3 whatever else
    --epochs 3000 --lbfgs 5000 --lr 1e-3     Adam past ~3,000 steps adds little

    python part1_train_pinn.py                       # the tuned model
    python part1_train_pinn.py --lbfgs 2000 --out quick   # a ~5 minute version
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")

from core.pinn import Lorenz_PINN_solver
from core.plots import Lorenz_Visuals


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--method", choices=["rk4", "euler"], default="rk4", help="solver for the training data")
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=10000, help="Adam/SGD steps")
    p.add_argument("--lbfgs", type=int, default=20000, help="L-BFGS step cap (0 = off)")
    p.add_argument("--n-sample", type=int, default=200, help="data points")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--units", type=int, default=64)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--out", default="runs/tuned_model")
    p.add_argument("--gif", action="store_true", help="also save the animation (slow)")
    a = p.parse_args()

    solver = Lorenz_PINN_solver(T=a.T, dt=[.0001], method=a.method, optimizer=a.optimizer,
                                learning_rate=a.lr, lbfgs_iters=a.lbfgs, seed=a.seed,
                                hidden_layers=a.layers, units=a.units)
    solver.pinn_pipeline(dt=.0001, n_sample=a.n_sample, epochs=a.epochs)

    # The PINN is trained on a.method data, but it is always graded against RK4 here,
    # because an Euler reference is itself 3e-3 off.
    if a.method == "euler":
        from core.lorenz import Lorenz
        rk4 = Lorenz(T=a.T, dt=[.0001], method="rk4")
        rk4.lorenz_pipeline()
        solver.lorenz_df = rk4.lorenz_df
        print("--- graded against RK4 instead of the Euler training path:")
        solver.predict()

    os.makedirs(a.out, exist_ok=True)
    solver.pred_df.to_csv(os.path.join(a.out, "predictions.csv"), index=False)
    solver.loss_df.to_csv(os.path.join(a.out, "loss_history.csv"), index=False)
    vis = Lorenz_Visuals(solver, save_dir=a.out)
    vis.plot_all(show=False)
    if a.gif:
        vis.animate_prediction(save_path="prediction.gif")
    print(f"plots and tables saved to {a.out}/")


if __name__ == "__main__":
    main()
