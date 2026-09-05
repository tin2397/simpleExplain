"""
find_notes.py
=============
Locate individual notes inside a recording, using the scikit-maad ROI pipeline
(Alexander et al. 2025, Ecological Informatics 90: 103222).

Why: every feature in measure_features.py is currently computed over a whole
3-second window, silence and background included. That is fine for trill rate,
which is a property of the window, but it drags a pitch estimate around badly:
half a window of wind contributes to the answer as much as the bird does.
Finding the note first means pitch is measured on the note.

The three steps, all plain image processing on the spectrogram:

 1. BAND-PASS   keep only the frequency band the species sings in, so the rest
                of the soundscape is gone before anything else runs. The owl
                paper used a 1 kHz low-pass; a Chipping Sparrow needs roughly
                2.5-9 kHz, so this is a per-species setting.

 2. MEDIAN      per frequency row, subtract the median energy over time.
    SUBTRACT    Background (wind, hiss, traffic) is steady, so its median IS the
                background level. A note is brief, so the median ignores it.
                Median, not mean: a mean would be dragged up by the loud note
                and would partly subtract the bird from itself.

 3. BINARY      decide per pixel: signal or not. maad.rois.create_mask uses a
    MASK        DOUBLE threshold (hysteresis) rather than one cutoff: pixels
                above the high threshold seed a region, then neighbours above
                the low threshold are absorbed into it. That keeps the quiet
                edges of a note attached to its loud core instead of shattering
                one note into several fragments.

Connected blobs in the mask become regions of interest, each a box of
(min_t, max_t, min_f, max_f). Those boxes are the note annotations.

Usage
-----
    # look at what the settings do before trusting them
    python src/find_notes.py --input "data/audio/Chipping Sparrow_(Spizella_passerina)" \
        --band 2500 9000 --limit 4 --plot

    # write one row per detected note
    python src/find_notes.py --input "data/audio/Chipping Sparrow_(Spizella_passerina)" \
        --band 2500 9000 --out results/notes/sparrow_notes.csv

Tuning
------
--bin-std raises or lowers BOTH thresholds together: higher means fussier, fewer
notes. --min-roi discards blobs smaller than N pixels, which is what stops the
speckle of background noise becoming thousands of junk boxes. Always run with
--plot on a few files before trusting a setting on a whole folder.
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from maad import rois, sound, util

LOAD_SR = 22050


def note_rois(y, sr, band=(2500, 9000), bin_std=5.0, bin_per=0.5,
              min_roi=40, max_roi=None, nperseg=512, noverlap=384):
    """Return (rois_dataframe, spectrogram, extent) for one signal.

    The dataframe has min_t, max_t, min_f, max_f: one row per detected note.
    """
    # ---- 1. band-pass to the species' own frequency range ----
    if band is not None:
        y = sound.select_bandwidth(y, sr, fcut=list(band), forder=6, ftype="bandpass")

    Sxx, tn, fn, ext = sound.spectrogram(y, sr, nperseg=nperseg, noverlap=noverlap)
    Sxx_db = util.power2dB(Sxx, db_range=70) + 70

    # ---- 2. subtract each frequency row's own steady background ----
    Sxx_db = np.clip(Sxx_db - np.median(Sxx_db, axis=1, keepdims=True), 0, None)

    # ---- 3. double-threshold binary mask, then connected blobs ----
    mask = rois.create_mask(Sxx_db, mode_bin="relative",
                            bin_std=bin_std, bin_per=bin_per)
    _, df = rois.select_rois(mask, min_roi=min_roi, max_roi=max_roi)
    if len(df):
        df = util.format_features(df, tn, fn)
    return df, Sxx_db, mask, ext


def main():
    ap = argparse.ArgumentParser(description="Find individual notes via scikit-maad ROIs.")
    ap.add_argument("--input", required=True, help="audio file OR folder.")
    ap.add_argument("--band", type=float, nargs=2, default=[2500, 9000],
                    metavar=("LOW", "HIGH"),
                    help="species frequency band in Hz (default 2500 9000, a Chipping "
                         "Sparrow; the Powerful Owl paper used roughly 0 1000).")
    ap.add_argument("--bin-std", type=float, default=5.0,
                    help="threshold height: higher = fussier, fewer notes (default 5).")
    ap.add_argument("--bin-per", type=float, default=0.5,
                    help="second, lower threshold as a proportion (default 0.5).")
    ap.add_argument("--min-roi", type=int, default=40,
                    help="discard blobs smaller than this many pixels (default 40).")
    ap.add_argument("--duration", type=float, default=None,
                    help="seconds to read from each file (default: the whole file).")
    ap.add_argument("--limit", type=int, default=None, help="stop after N files.")
    ap.add_argument("--out", default=None, help="CSV path, one row per note.")
    ap.add_argument("--plot", action="store_true",
                    help="save a 4-panel figure per file showing each step.")
    ap.add_argument("--plot-dir", default="results/maad_demo")
    args = ap.parse_args()

    p = Path(args.input)
    files = sorted(p.rglob("*.wav")) if p.is_dir() else [p]
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"no .wav found at {p}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)

    rows = []
    for f in files:
        y, sr = librosa.load(str(f), sr=LOAD_SR, mono=True, duration=args.duration)
        df, Sxx_db, mask, ext = note_rois(
            y, sr, band=tuple(args.band), bin_std=args.bin_std,
            bin_per=args.bin_per, min_roi=args.min_roi)

        for _, r in df.iterrows():
            rows.append({"recording": f.stem,
                         "min_t": r.min_t, "max_t": r.max_t,
                         "min_f": r.min_f, "max_f": r.max_f,
                         "duration_s": r.max_t - r.min_t,
                         "bandwidth_hz": r.max_f - r.min_f})
        dur = (df.max_t - df.min_t).mean() * 1000 if len(df) else float("nan")
        print(f"  {f.name[:52]:52s} {len(df):4d} notes, mean {dur:6.0f} ms")

        if args.plot:
            fig, ax = plt.subplots(1, 2, figsize=(13, 4))
            ax[0].imshow(Sxx_db, origin="lower", aspect="auto", extent=ext, cmap="magma")
            ax[0].set_title("after band-pass + median subtraction", fontsize=10)
            ax[1].imshow(mask, origin="lower", aspect="auto", extent=ext, cmap="gray_r")
            for _, r in df.iterrows():
                ax[1].add_patch(plt.Rectangle((r.min_t, r.min_f), r.max_t - r.min_t,
                                              r.max_f - r.min_f, fill=False,
                                              ec="#e6194b", lw=1.4))
            ax[1].set_title(f"binary mask + {len(df)} note boxes", fontsize=10)
            for a in ax:
                a.set_xlabel("time (s)")
            ax[0].set_ylabel("frequency (Hz)")
            plt.tight_layout()
            plt.savefig(Path(args.plot_dir) / f"{f.stem[:40]}_notes.png",
                        dpi=140, bbox_inches="tight")
            plt.close()

    if not rows:
        raise SystemExit("no notes found: lower --bin-std or --min-roi, or check --band")

    out_df = pd.DataFrame(rows)
    print(f"\n{len(out_df)} notes from {out_df.recording.nunique()} recording(s)")
    print(f"  duration  : median {out_df.duration_s.median()*1000:.0f} ms")
    print(f"  bandwidth : median {out_df.bandwidth_hz.median():.0f} Hz")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.out, index=False)
        print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
