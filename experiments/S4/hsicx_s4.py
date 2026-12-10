"""(S4) Sigmoid benchmark: HSIC-X and HSIC-X-pen baselines.

Port of the runner used for the paper (hsicxpen_causal.py). HSIC-X estimates
f0 by making the residual Y - f(X) independent of the instrument Z, with the
HSIC as dependence measure (Saengkyongam et al., 2022, arXiv:2202.01864).
HSIC-X-pen adds an MSE penalty (lmd = 1e-4). Both start from a least-squares
fit of Y on X. The intercept is set so that the residuals have mean zero.
We report the MSE of the estimated f against f0 on the test grid.

Seeds: seed = 777 + 10000 * n + r for sample size n and run r (numpy and torch).
Both methods restart from the same seed.

The HSIC-X code is not part of this repository (it has no licence file).
Use the authors' code for arXiv:2202.01864 and pass its root folder (the one that
contains helpers/ and models/) via --hsicx-dir or the env HSICX_DIR.
It needs numpy, pandas, torch and pytorch-lightning.

Usage (from the repository root):
  HSICX_DIR=/path/to/HSIC-X python experiments/S4/hsicx_s4.py
  python experiments/S4/hsicx_s4.py --hsicx-dir /path/to/HSIC-X \
      --data-dir results/S4/data --out-dir output/full/S4 --n-runs 40

Output (same format as results/S4/hsic_sigmoid_results.csv):
  <out-dir>/hsic_sigmoid_results.csv   columns method, n_train, run, seed, mse
  <out-dir>/hsic_run_files/            per-run metrics and predictions
"""

import argparse
import gc
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def parse_args():
    quick = os.environ.get("INVDIV_QUICK", "0") == "1"
    out_root = os.environ.get("INVDIV_OUTPUT",
                              os.path.join("output", "quick" if quick else "full"))
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hsicx-dir", default=os.environ.get("HSICX_DIR"),
                   help="root folder of the upstream HSIC-X code (env HSICX_DIR)")
    p.add_argument("--data-dir", default=os.path.join("results", "S4", "data"))
    p.add_argument("--out-dir", default=os.path.join(out_root, "S4"))
    p.add_argument("--n-runs", type=int, default=2 if quick else 40)
    p.add_argument("--sample-sizes", default="1000" if quick else "1000,5000,10000")
    p.add_argument("--base-seed", type=int, default=777)
    return p.parse_args()


# Settings used for the paper.
CONFIG_HSIC_PEN = {"batch_size": 256, "lr": 1e-3, "max_epoch": 700, "num_restart": 3, "lmd": 1e-4}
CONFIG_HSIC_ZERO = {"batch_size": 256, "lr": 1e-3, "max_epoch": 700, "num_restart": 3, "lmd": 0.0}
CONFIG_MSE = {"batch_size": 256, "lr": 5e-4, "max_epoch": 300}


def load_csv(path, required):
    df = pd.read_csv(path)
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    return df.reset_index(drop=True)


def fit_hsicx(config, Xtr, Ytr, Ztr, Xte, seed, kernel_e, kernel_z,
              NNHSICX, train_mse, train_HSIC_IV):
    """Least-squares warm start, then HSIC-X training; predictions on Xte."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    mse_net = NNHSICX(input_dim=1, lr=CONFIG_MSE["lr"], lmd=-99)
    mse_state = train_mse(mse_net, CONFIG_MSE, Xtr, Ytr, Ztr)

    net = NNHSICX(input_dim=1, lr=config["lr"], lmd=config["lmd"],
                  kernel_e=kernel_e, kernel_z=kernel_z)
    net.load_state_dict(mse_state)
    net = train_HSIC_IV(net, config, Xtr, Ytr, Ztr)

    intercept = Ytr.mean() - net(Xtr).mean()
    pred = (intercept + net(Xte)).detach().cpu().numpy().astype(np.float64).reshape(-1)
    del mse_net, net
    return pred


def main():
    args = parse_args()
    if not args.hsicx_dir:
        sys.exit("Set HSICX_DIR or --hsicx-dir to the root of the HSIC-X code.")
    sys.path.insert(0, os.path.abspath(args.hsicx_dir))
    from helpers.trainer import train_mse, train_HSIC_IV
    from models.hsicx import NNHSICX
    from models.kernel import RBFKernel

    sample_sizes = [int(s) for s in args.sample_sizes.split(",")]
    out_dir = Path(args.out_dir)
    run_dir = out_dir / "hsic_run_files"
    run_dir.mkdir(parents=True, exist_ok=True)

    test_df = load_csv(os.path.join(args.data_dir, "sigmoid_test_grid.csv"), ["X", "h_true"])
    Xte = test_df[["X"]].to_numpy(dtype=np.float32)
    h_true = test_df["h_true"].to_numpy(dtype=np.float32)
    kernel_e = RBFKernel(sigma=1)
    kernel_z = RBFKernel(sigma=1)

    methods = {"HSIC-X-pen": CONFIG_HSIC_PEN, "HSIC-X": CONFIG_HSIC_ZERO}

    for n in sample_sizes:
        tr = load_csv(os.path.join(args.data_dir, f"sigmoid_train_n{n}.csv"), ["X", "Y", "Z"])
        Xtr = tr[["X"]].to_numpy(dtype=np.float32)
        Ytr = tr["Y"].to_numpy(dtype=np.float32)
        Ztr = tr[["Z"]].to_numpy(dtype=np.float32)

        for r in range(1, args.n_runs + 1):
            mf = run_dir / f"hsic_sigmoid_n{n}_run{r}_metrics.csv"
            if mf.exists():
                print(f"[skip] n={n}, run={r}", flush=True)
                continue
            seed = args.base_seed + 10000 * n + r
            print(f"\n==== HSIC-X | n = {n} | run {r}/{args.n_runs} | seed {seed} ====", flush=True)

            rows = []
            for method, config in methods.items():
                pred = fit_hsicx(config, Xtr, Ytr, Ztr, Xte, seed, kernel_e, kernel_z,
                                 NNHSICX, train_mse, train_HSIC_IV)
                rows.append({"method": method, "n_train": n, "run": r, "seed": seed,
                             "mse": float(np.mean((h_true - pred) ** 2))})
                pd.DataFrame({"method": method, "n_train": n, "run": r, "seed": seed,
                              "X": test_df["X"].to_numpy(), "h_true": h_true, "pred": pred}
                             ).to_csv(run_dir / f"hsic_sigmoid_{method}_n{n}_run{r}_predictions.csv",
                                      index=False)
            metrics = pd.DataFrame(rows)
            metrics.to_csv(mf, index=False)
            print(metrics, flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    files = sorted(run_dir.glob("hsic_sigmoid_n*_run*_metrics.csv"))
    results = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    results = results.sort_values(["method", "n_train", "run"])
    results_path = out_dir / "hsic_sigmoid_results.csv"
    results.to_csv(results_path, index=False)
    print("Results:", results_path)


if __name__ == "__main__":
    main()
