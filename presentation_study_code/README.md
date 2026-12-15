# Presentation study code

The code behind the final presentation, *Case Study in Forecast Sensitivity
for Physics-Informed Neural Networks: the Lorenz Equations*, and nothing else.
Every slide that shows a result has a script here that produced it. The rest
of this repository (`scripts/`, `results/`, `notes/`) is the full research
history; this folder is the cleaned-up, commented version to study from.

## The loss, as the talk presents it

```
L = w_data * L_data + w_phys * L_phys
```

* `L_data`: mean squared miss at the sampled RK4 points, each variable divided
  by its spread (standard deviation), so x, y and z count equally.
* `L_phys`: mean squared physics residual `dX/dt - f(X)` at random times,
  multiplied by `T/2` and divided by the same spread.
* There is **no initial-condition term**. The start (1, 1, 1) is built into the
  output, `X(t) = X0 + (t/T) * N(t) * std`, so `X(0) = X0` exactly. A separate
  IC loss would always be 0, so this version leaves it out. (Checked: with the
  same weights, the loss and every gradient are identical, to the last digit,
  to the earlier code that kept a zero IC term.)
* Weights `(w_data, w_phys) = (1, 1)` for T = 1. The physics weight is 0 for
  the first 1,000 Adam steps and ramps up over steps 1,000 to 2,000.
  `(100, 1)` is the data-weight fix for T = 3 and longer.

## How the code fits together

```
core/lorenz.py        Lorenz                      Euler and RK4: the reference "answer key"
core/pinn.py          Lorenz_PINN_solver          the PINN: network, data + physics loss, Adam, L-BFGS, errors
core/partial_data.py  Lorenz_Interval_Validation  same PINN, data only on chosen pieces of time
core/plots.py         Lorenz_Visuals              error, 3D and loss plots for a trained PINN
```

Each experiment is a small subclass that changes only where the data goes,
where the physics is checked, or which settings are used:

```
Lorenz -> Lorenz_PINN_solver -> Lorenz_Interval_Validation -> Lorenz_One_Network (part2_one_network.py)
                  |                          |               -> Lorenz_Window      (part2_time_marching.py)
                  |                          +-> Location_Solver                   (part3_data_slices.py)
                  +-> Pct_Solver (part2_data_amount.py)
```

Each script's docstring has the result it produced and the commands that
reproduce it.

## Slide to code

| Slide | What it shows | File (function or flag) |
|---|---|---|
| 2 The Lorenz System | dx/dt = σ(y − x), dy/dt = x(ρ − z) − y, dz/dt = xy − βz; σ = 10, β = 8/3, ρ = 28, start (1, 1, 1) | `core/lorenz.py` (`Lorenz.derivatives`, `wing_flips`) |
| 3 Forecast sensitivity (hidden) | A 1e-4 starting error stays small on one wing, then grows fast through the flips (1e-2 at t = 14, 1 at t = 21) | `part1_forecast_sensitivity.py`, `part3_flip_charts.py` (flip times) |
| 4 Euler vs RK4 | Euler error ∝ dt (3e-3 at dt = 1e-4), RK4 ∝ dt⁴ (1.7e-13) | `part1_reference_check.py` (Euler and RK4 against SciPy's DOP853 at 1e-14: the slide's table), `core/lorenz.py` (`euler_step`, `rk4_step`), `part1_euler_vs_rk4.py` |
| 5 What is a PINN? | `L = w_data L_data + w_phys L_phys`; residual by autodiff | `core/pinn.py` (`physics_residual`, `compute_loss`, `predict_state`) |
| 7 Our setup | 4 × 64 tanh, float64; Adam 10k, lr 0.01 → 0.0001 cosine; Adam vs SGD; L-BFGS; 200 data + 2,000 physics points | `core/pinn.py` (`build_network`, `build_optimizer`, `train`, `train_lbfgs`), `part1_train_pinn.py --optimizer sgd --lr 0.005 --lbfgs 0` |
| 8, 9 Can a PINN model Lorenz to T = 1? | rel. L2 1.4e-6, worst point 5.5e-5, 3D worst 6.3e-5 at t = 0.71 | `part1_train_pinn.py`, `core/plots.py` (`plot_errors`, `plot_error_3d`, `plot_reference_3d`, `plot_predicted_3d`) |
| 12 Limits of one network | T = 1, 1.5, 2, 2.5, 3: 2.5e-6, 3.8e-5, 1.6e-4, 9.7e-4, 0.52 | `part2_one_network.py --T ...` |
| 13 Network size and data amount | Data needed to reach 1e-4 per T; 4 × 128 at T = 3: 0.56; 50–100% data: 0.51–0.55 | `part2_data_amount.py`, `part2_one_network.py --units 128`, `--pct 50` |
| 14 Changing the data weight | Data weight 100 fixes T = 3 (4.0e-5); physics weight 100 does not | `part2_one_network.py --T 3 --w-data 100`, `--w-phys 100` |
| 15 More than one network | 1-unit windows on T = 3: 1.8e-6 | `part2_time_marching.py --T 3 --window 1` |
| 16 Warm vs fresh start | T = 20 fresh: 2.6e-7 / 5.6e-7 / 2.1e-6 for 0.25 / 0.5 / 1-unit windows; warm breaks | `part2_time_marching.py --T 20 --window 0.25 [--no-warm-start]` |
| 17 Warm start gets stuck | Hidden-weight size grows 1 → 4.35 (last good) → 6.45; fresh stays near 1.2 | `part2_time_marching.py --save-dir ...`, then `part2_handoff_weights.py` |
| 19 Data placement on [0, 2] | Seven placements of the same data; only even, first half, first third work | `part3_data_slices.py --T 2 --pct 0.1 --layout ...` |
| 20 Data placement on [13, 15] | Only even and random (both flips covered) work | `part3_data_slices.py --t0 13 --T 2 --layout ...`, `part3_flip_charts.py --window 13 15` |

`part1_cross_validation.py` (train on pieces of [0, 1], grade on the rest) is
the backup for questions about whether the PINN predicts or memorizes.

## Running

```
pip install -r requirements.txt
python part1_reference_check.py             # slide 4 table, about a minute (dt = 1e-6 is slower)
python part1_euler_vs_rk4.py                 # seconds, no TensorFlow needed
python part1_train_pinn.py                   # the tuned T = 1 model, about 20 minutes
python part1_train_pinn.py --lbfgs 2000      # a quicker (about 5 minute) version
python part3_flip_charts.py --gif            # no training, about 30 seconds
```

Run from this folder (scripts import `core.*`). Every training script takes
`--epochs` and `--lbfgs`, so a few-second smoke test is `--epochs 50 --lbfgs 5`.
Outputs go to `runs/`, which git ignores.

Typical run times on 4 CPU cores: T = 1 about 15 to 20 minutes, T = 3 one
network about 2 to 4 hours, T = 20 time-marching about 2.5 to 4 hours.
Long runs repeat to the same order of magnitude, not to every digit:
multithreaded sums over thousands of L-BFGS steps differ slightly between
machines and TensorFlow versions.

## Things to remember when presenting

* The 1e-4 goal is the **relative L2 error against RK4**, not the training loss:
  `||X_PINN − X_RK4|| / ||X_RK4||` over every reference time.
* Most results are single runs from seed 99. Where a second seed was run, the
  docstring says so (T = 3 with data weight 100: seeds 99 and 7, both under 1e-4).
* L-BFGS is quasi-Newton, not plain gradient descent. The model is still a PINN
  either way, because what makes it a PINN is the loss.
