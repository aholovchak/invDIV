# Data

## VitalDB (real-data experiment)

The VitalDB data are not stored in this repository. `make_vitaldb_data.py`
downloads the waveforms from the VitalDB open dataset (Lee et al., 2022,
*VitalDB, a high-fidelity multi-parameter vital signs database in surgical
patients*, Scientific Data 9, 279; https://vitaldb.net) and builds the three
input files. The data are used under the VitalDB terms of use.

### Building the data

```bash
python3 -m venv .venv-vitaldb
.venv-vitaldb/bin/pip install -r data/requirements.txt
.venv-vitaldb/bin/python data/make_vitaldb_data.py --out-dir data/vitaldb
```

The script loops over the 542 candidate cases in `VitalDB_Data_ID.txt`. Each
case is downloaded with `vitaldb.load_case`, so the run needs internet access.
It writes the three `.npy` files and a pickle with all segment-level columns
(`ppg_segments_papagei_seg10s_freq125hz_preclean.pkl`).

To check a few cases only:

```bash
.venv-vitaldb/bin/python data/make_vitaldb_data.py --out-dir /tmp/vitaldb_check \
    --caseids 17 19 52 --min-segments-per-case 1
```

### Expected files

Put the three files below in `data/vitaldb/`, or set `INVDIV_DATA` to the folder
that contains them. All three are NumPy `.npy` files, little-endian float64
(`<f8`), C order. The shapes are those of the files used for the paper.

| File | Shape | Content |
|---|---|---|
| `X_papagei_PPG.npy` | (54785, 1250) | band-pass filtered and smoothed PPG segments (10 s at 125 Hz), one row per segment |
| `Y_papagei_COraw.npy` | (54785, 1) | mean cardiac output (track `EV1000/CO`) in the segment; not smoothed over segments |
| `caseid_papagei_raw.npy` | (54785,) | VitalDB case id (subject) of the segment, stored as float |

The rows of the three files refer to the same segments. In the paper files there
are 159 subjects with 203 to 500 segments each (median 346), and the rows are
sorted by case id. Rows of one subject are in time order; this matters because
the metrics smooth each subject's series with a causal moving average.

For a smoke test without VitalDB, `experiments/vitaldb/make_synthetic_data.R`
writes synthetic files with the same names and column shapes (these are not
VitalDB data).

### Preprocessing done in the code

- X and Y are centred per subject: one scalar mean per subject for X (over all
  segments and time points) and one for Y.
- Models are fitted on the unsmoothed centred Y.
- Before the metrics are computed, the true Y and the predictions are smoothed
  per subject with a causal exponential moving average (window 16 segments).

### How the segments are built (`make_vitaldb_data.py`)

For each candidate case:

1. Load the tracks `SNUADC/ART` (arterial pressure), `SNUADC/PLETH` (PPG),
   `Solar8000/HR`, `EV1000/SV`, `EV1000/CO` and `EV1000/SVR` on a common
   grid of 1/125 s.
2. Filter the full PPG trace once:
   - fill missing values by linear interpolation;
   - apply a Chebyshev type II band-pass filter, 0.5–12 Hz, order 4, 20 dB
     stop-band attenuation, forward and backward (`filtfilt`);
   - apply a 50 ms moving average.

   This follows the PaPaGei preprocessing order (filter, then segment), which
   is why the files are named "papagei".
3. Discard the first and last 10% of the recording. Then cut 10 s windows
   (1250 samples) that start every 40 s (`stride_segments = 4`) and do not
   overlap.
4. Keep a window only if all of the following hold:
   - HR, CO, SV and SVR each have at least 4 non-missing values in the window;
   - the mean HR is positive;
   - the raw arterial pressure and the raw PPG pass a quality check: no
     missing values; values in [30, 180] mmHg (ART) or [18, 80] (PPG); no jump
     larger than 20 between consecutive samples; and a number of peaks within
     0.5–1.5 times the number expected from the mean HR.
5. Stop after 500 accepted windows per case.

X is the filtered PPG of the window (step 2), and Y is the mean of the
non-missing CO values in the window. Finally, cases with fewer than 200
accepted windows are dropped. This leaves 159 cases.

### Provenance and check

The paper data were built in June 2026 with the segment builder
`ppg_preprocess.py` (version of 29 April 2026) and exported to `.npy` with a
short notebook. That source file was later rewritten. `make_vitaldb_data.py`
was rebuilt from the compiled bytecode of the April version. Its six functions
compile (Python 3.12) to the same instructions, variable names and constants
as that bytecode.

Check against the paper files: cases 17, 19 and 52 were rebuilt with the
script (numpy 2.1.2, scipy 1.16.2, pandas 2.3.2, vitaldb 1.5.8). Results:

- The same windows were accepted: 383, 500 and 272.
- Y is identical.
- X agrees up to float32 rounding: the maximum absolute difference is
  1.9e-6, for values up to 34 in absolute value.
- Case 25, a candidate that is not in the paper data, gives no accepted
  window.

The full run over all 542 cases has not been repeated.
