"""Build the VitalDB data used in the invDIV paper (PPG -> cardiac output).

Produces, in --out-dir:
    X_papagei_PPG.npy        (n, 1250) preprocessed 10 s PPG segments at 125 Hz
    Y_papagei_COraw.npy      (n, 1)    mean cardiac output (EV1000/CO) in the segment
    caseid_papagei_raw.npy   (n,)      VitalDB case id of each segment (the subject)
    ppg_segments_papagei_seg10s_freq125hz_preclean.pkl   all segment-level columns

The waveforms are downloaded from the VitalDB open dataset with the `vitaldb`
Python package (https://vitaldb.net). Candidate cases are listed in
VitalDB_Data_ID.txt (542 case ids).

Provenance. The functions below are the segment builder that produced the
paper data (Apple/clean_pipeline/ppg_preprocess.py, version of 29 April 2026,
run through run_all_ridgeNEW.py, then exported to .npy by vitalDBnpy.ipynb).
That source file was later rewritten; this file was rebuilt from its compiled
bytecode (ppg_preprocess.cpython-312.pyc), keeping variable names, constants
and control flow. Only the functions needed for the PaPaGei (125 Hz, 10 s)
segments are included.

Usage (from the repo root):
    python data/make_vitaldb_data.py --out-dir data/vitaldb
    python data/make_vitaldb_data.py --out-dir /tmp/check --caseids 17 19 25
"""

import argparse
import os

import numpy as np
import pandas as pd
import vitaldb
from scipy.signal import find_peaks, cheby2, filtfilt


def is_clean_ppg(data, hr, sampling_frequency=65, min_value=30, max_value=180, max_diff=20):
    """
    Checks if the PPG (or ART) data is clean.
    Validates:
      - no NaNs
      - reasonable range
      - no huge jumps
      - peak count matches HR estimate
    """
    if np.any(np.isnan(data)):
        return False

    if np.any(data < min_value) or np.any(data > max_value):
        return False

    if np.any(np.abs(np.diff(data)) > max_diff):
        return False

    duration = len(data) / sampling_frequency
    expected_peaks = int(hr / 60 * duration)

    if expected_peaks <= 0:
        return False

    peaks, _ = find_peaks(
        data,
        distance=sampling_frequency / (hr / 60) / 2,
    )

    if len(peaks) < expected_peaks * 0.5 or len(peaks) > expected_peaks * 1.5:
        return False

    return True


def has_enough_valid_measures(data, threshold=2):
    return np.sum(~np.isnan(data)) >= threshold


def compute_mean(arr):
    return np.nanmean(arr)


def fill_nan_1d(x):
    """
    Fill NaNs for filtering.
    Important: quality checks are still done on the raw segment,
    so this does not make invalid segments valid.
    """
    x = np.asarray(x, dtype=float)

    if len(x) == 0:
        return x

    if not np.isnan(x).any():
        return x

    s = pd.Series(x)
    return (
        s.interpolate(limit_direction="both")
        .ffill()
        .bfill()
        .to_numpy(dtype=float)
    )


def preprocess_ppg_papagei_125(
    ppg,
    fs=125,
    fL=0.5,
    fH=12,
    order=4,
    smooth_ms=50,
):
    """
    Minimal PaPaGei-style PPG preprocessing at 125 Hz.

    This should be applied to the full continuous PPG waveform,
    not separately to already-cut 10 s segments.

    Steps:
      - fill NaNs for filtering
      - Chebyshev Type-II bandpass, 0.5-12 Hz
      - 50 ms moving-average smoothing
    """
    ppg = fill_nan_1d(ppg)

    if len(ppg) == 0:
        return np.asarray([], dtype=np.float32)

    nyq = 0.5 * fs
    low = fL / nyq
    high = fH / nyq

    b, a = cheby2(
        N=order,
        rs=20,
        Wn=[low, high],
        btype="bandpass",
    )

    # filtfilt needs a signal longer than its padding length
    min_len = 3 * max(len(a), len(b))
    if len(ppg) <= min_len:
        return ppg.astype(np.float32)

    ppg_filt = filtfilt(b, a, ppg)

    win = int(round(smooth_ms / 1000.0 * fs))
    win = max(1, win)

    kernel = np.ones(win, dtype=float) / win
    ppg_smooth = np.convolve(ppg_filt, kernel, mode="same")

    return ppg_smooth.astype(np.float32)


def build_papagei_segments_from_vitaldb(
    caseids,
    frequency=125,
    seconds=10,
    max_segments_per_case=500,
    min_segments_per_case=200,
    output_path=None,
    discard_fraction=0.1,
    stride_segments=1,
):
    """
    Extract PaPaGei-compatible PPG segments from VitalDB.

    Difference from build_ppg_segments_from_vitaldb:
      - loads full waveform at 125 Hz
      - preprocesses the full PPG trace once
      - then cuts 10 s segments from the preprocessed trace
      - quality checks are still applied to the raw ART/PPG segment
      - stores cleaned ppg_wave segments of length 1250

    This is closer to the PaPaGei tutorial order:
        full signal -> preprocess -> segment -> model
    """
    if frequency != 125:
        raise ValueError(
            "This PaPaGei-specific builder is intended for frequency=125."
        )

    ppg_data = []

    print(f"Processing {len(caseids)} cases for PaPaGei...")

    segment_len = int(frequency * seconds)
    step = segment_len * stride_segments

    for caseid in caseids:
        print(f"\nProcessing caseid: {caseid}")

        data = vitaldb.load_case(
            caseid,
            [
                "SNUADC/ART",
                "SNUADC/PLETH",
                "Solar8000/HR",
                "EV1000/SV",
                "EV1000/CO",
                "EV1000/SVR",
            ],
            1 / frequency,
        )

        if data is None or len(data) == 0:
            print(f"  No data found for caseid: {caseid}")
            continue

        art_full = data[:, 0]
        ppg_raw_full = data[:, 1]

        # Preprocess the full PPG trace once, then cut segments from it.
        try:
            ppg_clean_full = preprocess_ppg_papagei_125(
                ppg_raw_full,
                fs=frequency,
            )
        except Exception as e:
            print(f"  Failed full-signal PaPaGei preprocessing: {e}")
            continue

        found_clean_segment = False
        seg_count = 0

        discard_range = int(len(data) * discard_fraction)

        for off in range(discard_range, len(data) - discard_range, step):
            if seg_count >= max_segments_per_case:
                break

            plot_range = slice(off, off + segment_len)

            if plot_range.stop > len(data):
                break

            selected_data = data[plot_range]

            art = selected_data[:, 0]
            ppg_raw = selected_data[:, 1]
            ppg_clean = ppg_clean_full[plot_range]

            hr = selected_data[:, 2]
            sv = selected_data[:, 3]
            co = selected_data[:, 4]
            svr = selected_data[:, 5]

            # minimum number of valid (non-NaN) numeric measurements per segment
            valid_thresh = 4

            if not (
                has_enough_valid_measures(hr, threshold=valid_thresh)
                and has_enough_valid_measures(co, threshold=valid_thresh)
                and has_enough_valid_measures(sv, threshold=valid_thresh)
                and has_enough_valid_measures(svr, threshold=valid_thresh)
            ):
                continue

            hr_mean = hr[~np.isnan(hr)].mean()

            if np.isnan(hr_mean) or hr_mean <= 0:
                continue

            # quality checks on the raw segments
            raw_art_ok = is_clean_ppg(
                art,
                hr_mean,
                sampling_frequency=frequency,
            )

            raw_ppg_ok = is_clean_ppg(
                ppg_raw,
                hr_mean,
                sampling_frequency=frequency,
                min_value=18,
                max_value=80,
            )

            if not raw_art_ok:
                continue
            if not raw_ppg_ok:
                continue

            ppg_data.append({
                "caseid": caseid,
                "start_idx": off,
                "start_sec": off / frequency,

                # ART raw segment
                "apw_wave": art.astype(np.float32),

                # cleaned PPG segment (cut from the preprocessed full trace)
                "ppg_wave": ppg_clean.astype(np.float32),

                # raw PPG segment
                "ppg_raw_wave": ppg_raw.astype(np.float32),

                "HR": hr,
                "SV": sv,
                "CO": co,
                "SVR": svr,
            })

            found_clean_segment = True
            seg_count += 1

        print(f"  Number of accepted segments: {seg_count}")

        if not found_clean_segment:
            print(f"  No clean segment found for caseid: {caseid}")

    ppg_df = pd.DataFrame(ppg_data)

    if len(ppg_df) == 0:
        print("\nNo clean PaPaGei segments extracted.")
        return ppg_df

    ppg_df["HR"] = ppg_df["HR"].apply(compute_mean)
    ppg_df["CO"] = ppg_df["CO"].apply(compute_mean)
    ppg_df["SV"] = ppg_df["SV"].apply(compute_mean)
    ppg_df["SVR"] = ppg_df["SVR"].apply(compute_mean)

    caseid_counts = ppg_df["caseid"].value_counts()
    valid_caseids = caseid_counts[caseid_counts >= min_segments_per_case].index

    ppg_df_filtered = (
        ppg_df[ppg_df["caseid"].isin(valid_caseids)]
        .reset_index(drop=True)
    )

    print(f"\nTotal extracted PaPaGei segments: {len(ppg_df)}")
    print(
        f"Segments after filtering (≥{min_segments_per_case}/case): "
        f"{len(ppg_df_filtered)}"
    )

    if output_path is not None:
        ppg_df_filtered.to_pickle(output_path)
        print(f"\nSaved PaPaGei dataset → {output_path}")

    return ppg_df_filtered


# ----------------------------------------------------------------------------
# Paper settings and .npy export (run_all_ridgeNEW.py + vitalDBnpy.ipynb)
# ----------------------------------------------------------------------------
PAPER_SETTINGS = dict(
    frequency=125,
    seconds=10,
    max_segments_per_case=500,
    min_segments_per_case=200,
    stride_segments=4,
)


def load_caseids(filename):
    with open(filename, "r") as f:
        return [int(line.strip()) for line in f if line.strip()]


def export_npy(df, out_dir):
    X = np.vstack(df["ppg_wave"].to_numpy()).astype(np.float64)
    Y = df["CO"].to_numpy(dtype=np.float64).reshape(-1, 1)
    caseid = df["caseid"].to_numpy(dtype=np.float64)
    np.save(os.path.join(out_dir, "X_papagei_PPG.npy"), X)
    np.save(os.path.join(out_dir, "Y_papagei_COraw.npy"), Y)
    np.save(os.path.join(out_dir, "caseid_papagei_raw.npy"), caseid)
    print("X", X.shape, "Y", Y.shape, "caseid", caseid.shape,
          "subjects", len(np.unique(caseid)))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=os.path.join(here, "vitaldb"))
    p.add_argument("--caseid-file", default=os.path.join(here, "VitalDB_Data_ID.txt"))
    p.add_argument("--caseids", type=int, nargs="*",
                   help="only these case ids (for checks); default: all in --caseid-file")
    p.add_argument("--min-segments-per-case", type=int,
                   default=PAPER_SETTINGS["min_segments_per_case"],
                   help="paper: 200; use 1 when checking a few cases")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    caseids = args.caseids if args.caseids else load_caseids(args.caseid_file)
    settings = dict(PAPER_SETTINGS, min_segments_per_case=args.min_segments_per_case)

    df = build_papagei_segments_from_vitaldb(
        caseids=caseids,
        output_path=os.path.join(
            args.out_dir, "ppg_segments_papagei_seg10s_freq125hz_preclean.pkl"),
        **settings,
    )
    export_npy(df, args.out_dir)


if __name__ == "__main__":
    main()
