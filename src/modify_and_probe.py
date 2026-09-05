"""
modify_and_probe.py
===================
Causal test: slow a real trill down and watch which embedding dimensions follow.

Everything else in this project is observational. We know dim380 and trill rate
move together across recordings (correlation +0.52), but that could mean dim380
tracks trill rate, or that it tracks something else about Chipping Sparrows that
happens to travel with fast trills. This script separates those: it takes real
clips, changes ONLY their trill rate, and re-embeds. Anything that moves was
caused by the change.

How the rate is changed
-----------------------
librosa.effects.time_stretch, a phase vocoder, changes tempo while leaving pitch
untouched. That isolation is exactly what a causal test needs, but it only works
if the vocoder's analysis window is SHORTER than the gap between notes.

At librosa's default n_fft=2048 the window is 93 ms, longer than the ~47 ms gap
in a 21 Hz trill, so the vocoder cannot resolve individual notes and smears them
together: every stretched clip came back unmeasurable, in both directions. At
n_fft=256 (11.6 ms) the trill survives and the rate scales accurately, verified
against our own estimator: 0.85x gave 17.87 Hz (17.93 expected) and 1.5x gave
31.49 Hz (31.65 expected).

Resampling was tried as a fallback and also scales the rate correctly, but it
shifts PITCH by the same factor, confounding the test. The short-window vocoder
avoids that, so pitch is held constant here and only the rhythm changes.

Design
------
- Several source windows are used, not one, so a single odd clip cannot carry
  the result.
- Within each clip we measure the CHANGE from its own rate=1.0 baseline, which
  removes clip-to-clip differences and isolates the effect of the manipulation.
- Every stretched version is re-measured with our own trill estimator, so a
  failed manipulation is detected rather than silently believed.
- Control dimensions (those least correlated with trill rate) are included: if
  they move as much as the trill dimensions, the effect is not specific.

Prediction
----------
Slowing the trill down lowers the trill rate. Dimensions with a POSITIVE
observed correlation to trill rate (380, 37, 731, 922) should therefore go DOWN,
and dim299 (negative correlation) should go UP.

Usage
-----
    python src/modify_and_probe.py
    python src/modify_and_probe.py --n-clips 8 --rates 0.5 0.6 0.7 0.85 1.0
    python src/modify_and_probe.py --input "data/audio/<species>/<file>.wav" --start 6
"""

import _quiet_tf  # noqa: F401  -- sets TF env vars; must precede `import birdnet`

import argparse
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import birdnet

from measure_features import trill_rate

SEG_SEC = 3.0
LOAD_SR = 22050
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
STRETCH_NFFT = 256   # vocoder window (11.6 ms): must be shorter than the note gap

# dimensions the observational table flagged as tracking trill rate
TRILL_DIMS = [380, 37, 731, 922, 299]
# the probe's most discriminative dimensions (largest |coefficient|)
TOP_DIMS = [731, 527, 922, 299, 380, 815, 642, 868]
# dimensions that track PITCH: resampling shifts pitch too, so these tell us
# whether a response is about rhythm or about the pitch side effect
PITCH_DIMS = [196, 101, 527]


def rescaled_window(y, sr, rate, n_fft=STRETCH_NFFT):
    """A 3-second window whose tempo is scaled by `rate`, PITCH UNCHANGED.

    rate > 1 speeds the trill up, rate < 1 slows it down.

    The analysis window must be SHORTER than the gap between notes, or the
    vocoder cannot resolve them and smears the trill instead of rescaling it.
    librosa's default n_fft=2048 is 93 ms, longer than the ~47 ms gap in a
    21 Hz trill, and every stretch came back unmeasurable. At n_fft=256
    (11.6 ms) the rate scales accurately in both directions:
    0.85x -> 17.87 Hz (17.93 expected), 1.5x -> 31.49 Hz (31.65 expected).
    """
    want = int(round(SEG_SEC * sr))
    # Take `rate` times as much source, so after stretching the result is
    # exactly 3 seconds. Taking a fixed 3 s and padding afterwards would append
    # digital silence when speeding up (1 full second of zeros at 1.5x), an
    # artifact BirdNET would see and react to.
    need = int(round(SEG_SEC * rate * sr))
    src = y[:need]
    if src.size < need:
        src = np.pad(src, (0, need - src.size))
    out = librosa.effects.time_stretch(src, rate=rate, n_fft=n_fft)
    return out[:want] if out.size >= want else np.pad(out, (0, want - out.size))


def pick_source_clips(n, data_dir, audio_dir):
    """Windows with a clean, well-measured trill, from the built dataset."""
    d = Path(data_dir)
    F = pd.concat([pd.read_csv(d / s / "features.csv") for s in ["train", "test"]],
                  ignore_index=True)
    g = np.concatenate([np.load(d / s / "groups.npy") for s in ["train", "test"]]).astype(str)
    wi = np.concatenate([np.load(d / s / "win_index.npy") for s in ["train", "test"]])
    yl = np.concatenate([np.load(d / s / "y.npy") for s in ["train", "test"]]).astype(str)
    F["rec"], F["wi"] = g, wi
    F["sp"] = [s.split("_(")[0] for s in yl]

    idx = {p.stem: p for p in Path(audio_dir).rglob("*") if p.suffix.lower() in AUDIO_EXTS}
    cand = F.dropna(subset=["trill_rate_hz"])
    cand = cand[(cand.trill_rate_hz > 8) & (cand.trill_rate_hz < 30)]
    cand = cand.sample(frac=1.0, random_state=0)          # shuffle for variety

    picks, seen = [], set()
    for _, r in cand.iterrows():
        if r.rec in seen or r.rec not in idx:
            continue
        picks.append({"rec": r.rec, "path": idx[r.rec], "start": float(r.wi) * SEG_SEC,
                      "sp": r.sp, "listed_trill": float(r.trill_rate_hz)})
        seen.add(r.rec)
        if len(picks) >= n:
            break
    return picks


def main():
    ap = argparse.ArgumentParser(description="Change the trill rate, watch the embedding.")
    ap.add_argument("--input", default=None, help="single source file (else auto-pick).")
    ap.add_argument("--start", type=float, default=0.0, help="offset for --input.")
    ap.add_argument("--n-clips", type=int, default=6, help="source clips when auto-picking.")
    ap.add_argument("--rates", type=float, nargs="*", default=[0.85, 0.9, 1.0, 1.15, 1.3, 1.5],
                    help="tempo factors; >1 faster, <1 slower (pitch is unchanged).")
    ap.add_argument("--controls", type=int, default=5,
                    help="control dims (weakest trill correlation) to include.")
    ap.add_argument("--data", default="datasets/window_dataset")
    ap.add_argument("--audio-dir", default="data/audio")
    ap.add_argument("--model", default="results/probe/model.joblib")
    ap.add_argument("--corr-table",
                    default="results/dim_feature_table/dim_feature_correlations.csv")
    ap.add_argument("--out-dir", default="results/intervention")
    args = ap.parse_args()

    if min(args.rates) < 0.5 or max(args.rates) > 2.0:
        raise SystemExit("keep rates within ~0.5-2.0; beyond that the vocoder "
                         "artifacts dominate and the trill stops being measurable.")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # control dimensions: least related to trill rate in the observational table
    controls = []
    if Path(args.corr_table).exists() and args.controls > 0:
        t = pd.read_csv(args.corr_table)
        t = t.reindex(t["trill_rate_hz"].abs().sort_values().index)
        controls = [int(v) for v in t["dim"].head(args.controls)]

    watched = list(dict.fromkeys(TRILL_DIMS + TOP_DIMS + PITCH_DIMS + controls))

    if args.input:
        clips = [{"rec": Path(args.input).stem, "path": Path(args.input),
                  "start": args.start, "sp": "?", "listed_trill": np.nan}]
    else:
        clips = pick_source_clips(args.n_clips, args.data, args.audio_dir)
    print(f"{len(clips)} source clip(s); rates {args.rates}")
    print(f"watching {len(watched)} dims "
          f"(trill {TRILL_DIMS}, top {TOP_DIMS}, controls {controls})\n")

    clf = joblib.load(args.model) if Path(args.model).exists() else None
    if clf is not None:
        neg, pos = (c.split("_(")[0] for c in clf.classes_)
    model = birdnet.load("acoustic", "2.4", "tf")

    rows = []
    with model.encode_session(n_workers=1) as session:
        for ci, c in enumerate(clips, 1):
            y, sr = librosa.load(str(c["path"]), sr=LOAD_SR, mono=True,
                                 offset=c["start"], duration=SEG_SEC * max(args.rates) + 1)
            if y.size < int(SEG_SEC * sr):
                print(f"  [{ci}] {c['rec'][:40]}: too short, skipped")
                continue
            print(f"  [{ci}/{len(clips)}] {c['sp']:16s} {c['rec'][:40]}")
            for rate in args.rates:
                clip = rescaled_window(y, sr, rate)
                if ci == 1:
                    sf.write(out / f"example_rate_{rate:.2f}.wav", clip, sr, subtype="PCM_16")
                measured = trill_rate(clip, sr)
                emb = np.asarray(session.run_arrays((clip, sr)).embeddings)
                if emb.ndim == 3:
                    emb = emb[0]
                emb = emb[0]
                row = {"clip": c["rec"], "species": c["sp"], "rate": rate,
                       "trill_rate_hz": measured}
                for d in watched:
                    row[f"dim{d}"] = float(emb[d])
                if clf is not None:
                    row["score"] = float(clf.decision_function(emb.reshape(1, -1))[0])
                row["_emb"] = emb
                rows.append(row)
                print(f"        rate {rate:.2f} -> trill {measured:6.2f} Hz"
                      + (f"   score {row['score']:+.2f}" if clf is not None else ""))

    df = pd.DataFrame(rows)
    embs = np.vstack(df.pop("_emb").values)
    df.to_csv(out / "intervention.csv", index=False)

    # ---- did the manipulation actually work? ----
    base = df[df.rate == 1.0].set_index("clip")["trill_rate_hz"]
    df["expected"] = df.apply(                      # r["clip"], not r.clip:
        lambda r: base.get(r["clip"], np.nan) * r["rate"], axis=1)  # .clip is a method
    ok = df.dropna(subset=["trill_rate_hz", "expected"])
    print("\n=== did slowing down actually lower the trill rate? ===")
    if len(ok) > 2:
        err = (ok.trill_rate_hz - ok.expected).abs() / ok.expected * 100
        print(f"  {len(ok)} verified points, median error vs expected: {err.median():.1f}%")
        print(f"  correlation measured vs expected: "
              f"{ok.trill_rate_hz.corr(ok.expected):+.2f}  (1.00 = perfect)")
    else:
        print("  too few verified points; the manipulation could not be confirmed")

    # ---- within-clip change from each clip's own rate=1.0 baseline ----
    d_trill, d_dims, d_score = [], [], []
    for clip, grp in df.groupby("clip"):
        b = grp[grp.rate == 1.0]
        if b.empty:
            continue
        b = b.iloc[0]
        for _, r in grp.iterrows():
            if r.rate == 1.0 or not np.isfinite(r.trill_rate_hz) or not np.isfinite(b.trill_rate_hz):
                continue
            d_trill.append(r.trill_rate_hz - b.trill_rate_hz)
            d_dims.append([r[f"dim{d}"] - b[f"dim{d}"] for d in watched])
            if clf is not None:
                d_score.append(r["score"] - b["score"])
    d_trill = np.array(d_trill)
    d_dims = np.array(d_dims)

    print(f"\n=== how each dimension responded ({len(d_trill)} paired changes) ===")
    print("  prediction: positive-correlation dims should FALL as the trill slows\n")
    print(f"  {'dim':>6} {'group':<9} {'mean change':>12} {'corr with trill change':>24}")
    res = []
    for j, dd in enumerate(watched):
        grp = ("trill" if dd in TRILL_DIMS else
               "pitch" if dd in PITCH_DIMS else
               "top" if dd in TOP_DIMS else "control")
        mean_ch = d_dims[:, j].mean() if len(d_trill) else np.nan
        c = (np.corrcoef(d_trill, d_dims[:, j])[0, 1]
             if len(d_trill) > 2 and d_dims[:, j].std() > 1e-9 else np.nan)
        res.append({"dim": dd, "group": grp, "mean_change": mean_ch, "corr": c})
        print(f"  {dd:6d} {grp:<9} {mean_ch:+12.4f} {c:+24.2f}")
    pd.DataFrame(res).to_csv(out / "dim_response.csv", index=False)

    if len(d_trill) > 2:
        for grp in ["trill", "top", "pitch", "control"]:
            cs = [r["corr"] for r in res if r["group"] == grp and np.isfinite(r["corr"])]
            if cs:
                print(f"\n  mean |corr| for {grp:<8}: {np.mean(np.abs(cs)):.2f}")
        print("  (if trill dims move more than controls, the response is specific)")

    if clf is not None and d_score:
        print(f"\n=== probe score ===")
        print(f"  mean change when slowed: {np.mean(d_score):+.2f}  "
              f"(positive = shifted toward {pos})")

    # ---- plots ----
    ok2 = df.dropna(subset=["trill_rate_hz"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for dd in TRILL_DIMS:
        for clip, grp in ok2.groupby("clip"):
            axes[0].plot(grp["trill_rate_hz"], grp[f"dim{dd}"], "o-", alpha=0.5, lw=1)
    axes[0].set_title(f"trill-rate dims {TRILL_DIMS}\n(one line per clip)")
    axes[0].set_xlabel("measured trill rate (Hz)"); axes[0].set_ylabel("dimension value")

    xs = [r["dim"] for r in res]
    cols = {"trill": "tab:red", "top": "tab:blue", "pitch": "tab:green", "control": "tab:grey"}
    axes[1].bar(range(len(xs)), [abs(r["corr"]) if np.isfinite(r["corr"]) else 0 for r in res],
                color=[cols[r["group"]] for r in res])
    axes[1].set_xticks(range(len(xs))); axes[1].set_xticklabels(xs, rotation=90, fontsize=7)
    axes[1].set_ylabel("|corr| with trill change")
    axes[1].set_title("red=trill  blue=top  green=pitch  grey=control")

    if clf is not None:
        for clip, grp in ok2.groupby("clip"):
            axes[2].plot(grp["trill_rate_hz"], grp["score"], "o-", alpha=0.6)
        axes[2].axhline(0, ls="--", c="grey", lw=1)
        axes[2].set_xlabel("measured trill rate (Hz)")
        axes[2].set_ylabel(f"probe score (+ = {pos})")
        axes[2].set_title("does the species prediction shift?")
    plt.tight_layout()
    plt.savefig(out / "intervention.png", dpi=150, bbox_inches="tight")
    print(f"\nsaved -> {out}\\  (intervention.csv, dim_response.csv, "
          f"intervention.png, example WAVs)")


if __name__ == "__main__":
    main()
