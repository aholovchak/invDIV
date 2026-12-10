"""
(S1)-(S3): HSIC-X-pen baseline (Saengkyongam et al., 2022, arXiv:2202.01864).

HSIC-X-pen estimates a mean function f by minimising a kernel measure of
dependence (HSIC) between the instrument Z and the residual Y - f(X), plus a
small penalty on the prediction error. It gives a conditional mean only, so
only the MSE is reported (pinball rows are NA).

Ported from the notebook HSIC-X-master/experiments/hsicxpen.ipynb, which
produced the stored results/S1_S3/<S>/losses_hsic.csv. Same settings and
seeds (777 + run).

The HSIC-X code itself is not part of this repository. Get it from the
authors' repository and pass its folder with --hsicx-dir (see
baselines/hsicx/README.md).

Usage (from the repository root):
  python experiments/S1_S3/hsicx_s1_s3.py --setting S1 --hsicx-dir /path/to/HSIC-X [--quick]
Reads   <output>/S1_S3/<S>/data/{train,test}.csv   (from make_data.R)
Writes  <output>/S1_S3/<S>/losses_hsic.csv
        columns run, i, metric, tau, LinHSIC-X-pen, NNHSIC-X-pen
<output> is $INVDIV_OUTPUT, else output/quick (--quick) or output/full.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

p = argparse.ArgumentParser()
p.add_argument("--setting", required=True, choices=["S1", "S2", "S3"])
p.add_argument("--hsicx-dir", required=True, help="folder of the upstream HSIC-X code")
p.add_argument("--quick", action="store_true", help="2 runs, few epochs")
p.add_argument("--B", type=int, default=None, help="number of runs (default 10, quick 2)")
args = p.parse_args()

sys.path.append(os.path.abspath(args.hsicx_dir))
from helpers.trainer import train_mse, train_HSIC_IV  # noqa: E402
from models.hsicx import NNHSICX, LinearHSICX  # noqa: E402
from models.kernel import RBFKernel  # noqa: E402
from models.baselines import PredPolyRidge  # noqa: E402

quick = args.quick or os.environ.get("INVDIV_QUICK") == "1"
out_root = os.environ.get("INVDIV_OUTPUT", os.path.join("output", "quick" if quick else "full"))
base = os.path.join(out_root, "S1_S3", args.setting)
B = args.B if args.B is not None else (2 if quick else 10)
base_seed_train = 777

# Settings of the paper runs
config_hsic_lin = {"batch_size": 256, "lr": 1e-3, "max_epoch": 700, "num_restart": 3, "lmd": 1e-4}
config_hsic_nn = {"batch_size": 256, "lr": 1e-3, "max_epoch": 700, "num_restart": 3, "lmd": 1e-4}
config_mse = {"batch_size": 256, "lr": 5e-4, "max_epoch": 300}
if quick:
    for c in (config_hsic_lin, config_hsic_nn):
        c.update(max_epoch=20, num_restart=1)
    config_mse["max_epoch"] = 20


def cols(df, prefix):
    c = [x for x in df.columns if x.startswith(prefix) and x[len(prefix):].isdigit()]
    return sorted(c, key=lambda x: int(x[len(prefix):]))


tr = pd.read_csv(os.path.join(base, "data", "train.csv")).sort_values("obs").reset_index(drop=True)
te = pd.read_csv(os.path.join(base, "data", "test.csv")).sort_values(["i", "obs"]).reset_index(drop=True)
x_cols, z_cols = cols(tr, "X"), cols(tr, "Z")

Xtr = tr[x_cols].to_numpy(dtype=np.float32)
Ytr = tr["Y"].to_numpy(dtype=np.float32)
Ztr = tr[z_cols].to_numpy(dtype=np.float32)
if Ztr.ndim == 1:
    Ztr = Ztr[:, None]
test_groups = {k: g for k, g in te.groupby("i", sort=True)}

# Gaussian kernels with bandwidth 1 for the residual and the instrument
kernel_e = RBFKernel(sigma=1)
kernel_z = RBFKernel(sigma=1)

loss_rows = []
for b in range(1, B + 1):
    print(f"HSIC-X run {b}/{B} ...")
    np.random.seed(base_seed_train + b)
    torch.manual_seed(base_seed_train + b)

    # initial values: OLS for the linear model, MSE-trained network for the NN
    ols = PredPolyRidge(degree=1, alpha=0., bias=True)
    ols.fit(Xtr, Ytr)
    mse_net = NNHSICX(input_dim=2, lr=config_mse["lr"], lmd=-99)
    mse_net = train_mse(mse_net, config_mse, Xtr, Ytr, Ztr)

    lin = LinearHSICX(input_dim=2, lr=config_hsic_lin["lr"], lmd=config_hsic_lin["lmd"],
                      kernel_e=kernel_e, kernel_z=kernel_z, bias=False)
    lin.load_state_dict(ols.reg.coef_.flatten())
    lin = train_HSIC_IV(lin, config_hsic_lin, Xtr, Ytr, Ztr)
    lin_icpt = Ytr.mean() - lin(Xtr).mean()   # HSIC does not identify the intercept

    nn = NNHSICX(input_dim=2, lr=config_hsic_nn["lr"], lmd=config_hsic_nn["lmd"],
                 kernel_e=kernel_e, kernel_z=kernel_z)
    nn.load_state_dict(mse_net)
    nn = train_HSIC_IV(nn, config_hsic_nn, Xtr, Ytr, Ztr)
    nn_icpt = Ytr.mean() - nn(Xtr).mean()

    for e, g in test_groups.items():
        Xte = g[x_cols].to_numpy(dtype=np.float32)
        Yte = g["Y"].to_numpy(dtype=np.float32)
        lin_pred = (lin_icpt + lin(Xte)).detach().cpu().numpy().astype(np.float64)
        nn_pred = (nn_icpt + nn(Xte)).detach().cpu().numpy().astype(np.float64)
        loss_rows.append({"run": b, "i": e, "metric": "MSE", "tau": np.nan,
                          "LinHSIC-X-pen": float(np.mean((Yte - lin_pred) ** 2)),
                          "NNHSIC-X-pen": float(np.mean((Yte - nn_pred) ** 2))})
        for tau in (0.1, 0.5, 0.9):
            loss_rows.append({"run": b, "i": e, "metric": "Pinball", "tau": tau,
                              "LinHSIC-X-pen": np.nan, "NNHSIC-X-pen": np.nan})

out = os.path.join(base, "losses_hsic.csv")
pd.DataFrame(loss_rows).to_csv(out, index=False)
print("Written:", out)
