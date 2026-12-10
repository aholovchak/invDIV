# HSIC-X-pen baseline (Python)

HSIC-X and HSIC-X-pen are the estimators of Saengkyongam, Henckel, Pfister and
Peters, "Exploiting Independent Instruments: Identification and Distribution
Generalization" (ICML 2022, arXiv:2202.01864). Their code is **not** included
here: the local copy we used has no licence file, so we do not redistribute it.

## Setup

1. Get the authors' HSIC-X code (the repository linked from the paper) and
   note the commit you use. **TODO (authors): add the URL and the commit of the
   copy used for the paper.**
2. Create a Python environment. Versions of the environment used for the
   paper runs (read from its `site-packages`): Python 3.14, torch 2.9.1,
   numpy 2.3.5, pandas 2.3.3, scipy 1.16.3, pytorch_lightning 2.6.0,
   rpy2 3.6.4, joblib 1.5.2, tqdm 4.67.1. The HSIC-X code also imports
   scikit-learn and statsmodels, whose versions were not recorded.

       python3 -m venv .venv-hsicx
       . .venv-hsicx/bin/activate
       pip install -r baselines/hsicx/requirements.txt

3. Run, from the repository root, after `make_data.R`:

       python experiments/S1_S3/hsicx_s1_s3.py --setting S1 --hsicx-dir /path/to/HSIC-X
       python experiments/S4/hsicx_s4.py ...   # see experiments/S4/README.md

The HSIC-X runners have not been run from this repository; the stored
results in `results/` come from the original notebooks with the same settings.
