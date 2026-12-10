# Data

## VitalDB (real-data experiment)

The VitalDB data are **not** included in this repository.

Source: the VitalDB open dataset (Lee et al., 2022, *VitalDB, a high-fidelity
multi-parameter vital signs database in surgical patients*, Scientific Data 9, 279;
https://vitaldb.net). Users must obtain the data themselves from VitalDB and use
them under the VitalDB terms of use.

### Expected files

Put the three files below in `data/vitaldb/`, or set `INVDIV_DATA` to the folder
that contains them. All three are NumPy `.npy` files, little-endian float64
(`<f8`), C order. The shapes are those of the files used for the paper.

| File | Shape | Content |
|---|---|---|
| `X_papagei_PPG.npy` | (54785, 1250) | raw PPG segments, one row per segment |
| `Y_papagei_COraw.npy` | (54785, 1) | cardiac output (CO) of the segment, unsmoothed |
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

### Preprocessing steps (to be completed by the authors)

<!-- TODO(authors): describe how the three .npy files were built from VitalDB. -->

Known:
- The PPG sampling rate stated in the paper is 125 Hz. With 1250 samples per
  segment this is consistent with segments of 10 s (to be confirmed).
- Subjects are VitalDB cases; `caseid` is the VitalDB case id.

Unknown (TODO):
- Selection of cases (inclusion/exclusion criteria, why 159 cases).
- Segment length and overlap, and how segments were cut from the recordings.
- Filtering of the PPG signal (band-pass, artefact removal, resampling to 125 Hz).
- Which VitalDB variable is used as CO (device/track name), and how a CO value
  is attached to a segment (alignment in time, interpolation).
- Any rejection of segments (quality checks, missing values).
- The name "papagei" in the file names (whether the segments follow the
  PaPaGei preprocessing).
