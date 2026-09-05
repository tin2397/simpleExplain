"""
measure_pitch.py
================
Measure pitch on every window of a dataset with scikit-maad, and write
features.csv into each split folder so dim_feature_table.py runs unchanged.

Why scikit-maad rather than librosa.yin. yin estimates a FUNDAMENTAL frequency,
which assumes the sound is periodic. Measured on Chipping Sparrow windows it
separated the species at Cohen's d = 0.48 while maad's spectral quantiles reached
0.77 to 0.79, and 4 of 67 windows sat at yin's 500 Hz floor, which is an octave
error rather than a bird. The maad measures instead describe WHERE THE ENERGY IS,
which is well defined whether or not a fundamental exists.

What is measured (all in Hz):
    pitch_peak_hz   the single loudest frequency. Simple, but fragile: when two
                    spikes are nearly equal a small change flips which one wins.
    pitch_q25_hz    walk up the frequency axis accumulating energy; q25 is where
    pitch_q50_hz    25 percent has accumulated, q50 half (the median frequency),
    pitch_q75_hz    q75 three quarters. Stable, because every bit of energy
                    contributes rather than one bin deciding everything.
    pitch_iqr_hz    q75 - q25, a robust bandwidth: small for a tone, large for a
                    broadband rasp.

q50 is the one to treat as primary. On a pitch-shift validation it tracked the
true shift to within 0.5 percent across a full octave, where peak_frequency drifted
up to 2.4 percent.

Alignment
---------
features.csv MUST line up row-for-row with X.npy. Rather than assuming the
dataset was built in a particular order, this measures every window into a lookup
keyed by (recording, window), then emits rows in the order given by that split's
own groups.npy and win_index.npy. Order changes cannot silently misalign it.

Audio comes from the clips written by extract_target_windows.py where they exist,
and is cut from the source recording otherwise (a final window shorter than half
a window has no clip).

Usage
-----
    python src/measure_pitch.py \
        --data datasets/Australian_Raven_vs_Little_Raven \
        --species "Corvus coronoides_Australian Raven" "Corvus mellori_Little Raven"

    # restrict to the band the species actually calls in
    python src/measure_pitch.py ... --band 300 4000
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

SEG_SEC = 3.0
SR = 32000

FEATURES = ["pitch_peak_hz", "pitch_q25_hz", "pitch_q50_hz",
            "pitch_q75_hz", "pitch_iqr_hz"]


def measure(y, sr, band=None, nperseg=1024):
    """maad pitch measures for one clip. Returns NaNs if the clip is unusable."""
    from maad import features, sound
    if y.size < 512 or not np.isfinite(y).all() or np.allclose(y, 0):
        return dict.fromkeys(FEATURES, np.nan)
    if band is not None:
        y = sound.select_bandwidth(y, sr, fcut=list(band), forder=6, ftype="bandpass")
    # the analysis window must fit inside the signal, else maad's spectrogram
    # produces a single frame and cannot compute a time step
    while nperseg > 64 and y.size < 3 * nperseg:
        nperseg //= 2
    try:
        q = np.atleast_1d(features.spectral_quantile(
            y, sr, q=[0.25, 0.5, 0.75], nperseg=nperseg)).astype(float)
        pk = float(np.atleast_1d(features.peak_frequency(y, sr, nperseg=nperseg))[0])
    except Exception:
        return dict.fromkeys(FEATURES, np.nan)
    return {"pitch_peak_hz": pk, "pitch_q25_hz": q[0], "pitch_q50_hz": q[1],
            "pitch_q75_hz": q[2], "pitch_iqr_hz": q[2] - q[0]}


def main():
    ap = argparse.ArgumentParser(description="Measure pitch with scikit-maad.")
    ap.add_argument("--data", required=True, help="dataset folder with train/ and test/.")
    ap.add_argument("--species", nargs="+", required=True,
                    help="embeddings/ subfolders holding windows.csv and clips/.")
    ap.add_argument("--emb-dir", default="embeddings")
    ap.add_argument("--band", type=float, nargs=2, default=None,
                    metavar=("LOW", "HIGH"),
                    help="optional band-pass in Hz before measuring, to stop "
                         "low-frequency rumble dragging the quantiles down.")
    args = ap.parse_args()

    # ---------------- measure every window into a lookup ----------------
    table = {}
    for sp in args.species:
        folder = Path(args.emb_dir) / sp
        W = pd.read_csv(folder / "windows.csv")
        n_clip = n_cut = 0
        for _, r in W.iterrows():
            clip = r.get("clip", "")
            y = None
            if isinstance(clip, str) and clip and (folder / clip).exists():
                y, sr = librosa.load(folder / clip, sr=SR, mono=True)
                n_clip += 1
            else:                                   # no clip: cut from the source
                try:
                    y, sr = librosa.load(r.source_path, sr=SR, mono=True,
                                         offset=float(r.start_sec), duration=SEG_SEC)
                    n_cut += 1
                except Exception:
                    y = None
            vals = (measure(y, SR, args.band) if y is not None
                    else dict.fromkeys(FEATURES, np.nan))
            table[(str(r.recording), int(r.window))] = vals
        print(f"  {sp:<38} {len(W):4d} windows  ({n_clip} from clips, "
              f"{n_cut} cut from source)")

    # ---------------- emit in each split's own order ----------------
    data = Path(args.data)
    for split in ["train", "test"]:
        d = data / split
        g = np.load(d / "groups.npy")
        w = np.load(d / "win_index.npy")
        X = np.load(d / "X.npy")
        rows = [table.get((str(gi), int(wi)), dict.fromkeys(FEATURES, np.nan))
                for gi, wi in zip(g, w)]
        F = pd.DataFrame(rows, columns=FEATURES)
        assert len(F) == len(X), f"{split}: {len(F)} feature rows vs {len(X)} embeddings"
        F.to_csv(d / "features.csv", index=False)
        miss = int(F.isna().any(axis=1).sum())
        print(f"\n{split}: {len(F)} rows written"
              + (f", {miss} with a missing measurement" if miss else ", none missing"))

    # ---------------- sanity: does the feature separate the species? ----------------
    print("\npitch by species (all windows):")
    Fall = pd.concat([pd.read_csv(data / s / "features.csv") for s in ["train", "test"]],
                     ignore_index=True)
    yall = np.concatenate([np.load(data / s / "y.npy") for s in ["train", "test"]])
    print(f"  {'species':<36} {'n':>4} " +
          " ".join(f"{f.replace('pitch_', '').replace('_hz', ''):>9}" for f in FEATURES))
    for sp in np.unique(yall):
        k = yall == sp
        print(f"  {sp:<36} {int(k.sum()):4d} " +
              " ".join(f"{Fall.loc[k, f].median():9.0f}" for f in FEATURES))
    if len(np.unique(yall)) == 2:
        a, b = np.unique(yall)
        print(f"\n  separation (Cohen's d, {a.split('_')[-1]} minus {b.split('_')[-1]}):")
        for f in FEATURES:
            x, z = Fall.loc[yall == a, f].dropna(), Fall.loc[yall == b, f].dropna()
            d_ = (x.mean() - z.mean()) / np.sqrt((x.var() + z.var()) / 2)
            print(f"    {f:<16} d = {d_:+.2f}")
        print("\n  within-species spread (5th to 95th percentile), which the "
              "within-species\n  control needs in order to mean anything:")
        for sp in np.unique(yall):
            k = yall == sp
            q = Fall.loc[k, "pitch_q50_hz"].quantile([.05, .95])
            print(f"    {sp:<36} q50 {q.iloc[0]:6.0f} to {q.iloc[1]:6.0f} Hz")


if __name__ == "__main__":
    main()
