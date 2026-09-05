"""
compare_clips.py
================
Embed a folder of audio clips, run the probe on each, and export the predictions
and embedding dimensions so before/after versions can be compared side by side.

Intended for a hand-made A/B test, e.g.

    testONLY/
        before/  original.wav
        after/   original_but_faster.wav

Each sub-folder becomes a group label, so "before" and "after" are compared
directly. Files sitting loose in the top folder are grouped as "root".

For every clip it reports the measured trill rate (so you can confirm your edit
did what you intended), the probe's predicted species, its decision score and
probability, and the values of the watched dimensions.

Outputs (into --out-dir):
    comparison.csv   one row per clip: group, trill rate, prediction, watched dims
    all_dims.csv     one row per clip with all 1024 dimensions
    delta.csv        after minus before, per dimension, sorted by size
                     (only when exactly two groups are present)

Usage
-----
    python src/compare_clips.py --input testONLY
    python src/compare_clips.py --input testONLY --window 1 --top-changed 30
"""

import _quiet_tf  # noqa: F401  -- sets TF env vars; must precede `import birdnet`

import argparse
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import birdnet

from measure_features import trill_rate

SEG_SEC = 3.0
LOAD_SR = 22050
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

TRILL_DIMS = [380, 37, 731, 922, 299]          # flagged as tracking trill rate
TOP_DIMS = [731, 527, 922, 299, 380, 815, 642, 868]   # probe's most discriminative
PITCH_DIMS = [196, 101]                        # track pitch


def main():
    ap = argparse.ArgumentParser(description="Compare clips: predictions + dimensions.")
    ap.add_argument("--input", default=None, help="folder of clips (sub-folders = groups).")
    ap.add_argument("--dataset", default=None,
                    help="instead of audio, export from a built dataset folder "
                         "(e.g. datasets/window_dataset). No BirdNET needed: the "
                         "embeddings are already saved.")
    ap.add_argument("--split", default="test", choices=["train", "test"],
                    help="which split to export when using --dataset.")
    ap.add_argument("--window", type=int, default=0,
                    help="which 3-second window of each clip to use (default the first).")
    ap.add_argument("--model", default="results/probe/model.joblib")
    ap.add_argument("--out-dir", default="results/compare")
    ap.add_argument("--top-changed", type=int, default=20,
                    help="how many most-changed dimensions to print/save.")
    args = ap.parse_args()

    if not args.input and not args.dataset:
        raise SystemExit("give either --input <folder of clips> or --dataset <dataset folder>")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    clf = joblib.load(args.model) if Path(args.model).exists() else None
    if clf is not None:
        neg, pos = (c.split("_(")[0] for c in clf.classes_)

    watched = list(dict.fromkeys(TRILL_DIMS + TOP_DIMS + PITCH_DIMS))
    rows, embs = [], []

    # ---------------- mode A: export straight from a built dataset ----------------
    if args.dataset:
        d = Path(args.dataset) / args.split
        E = np.load(d / "X.npy")
        yl = np.load(d / "y.npy").astype(str)
        g = np.load(d / "groups.npy").astype(str)
        wi = (np.load(d / "win_index.npy") if (d / "win_index.npy").exists()
              else np.zeros(len(E), int))
        feats = (pd.read_csv(d / "features.csv") if (d / "features.csv").exists() else None)
        print(f"exporting {len(E)} {args.split} windows from {args.dataset} "
              f"(embeddings already saved, BirdNET not needed)\n")

        scores = (clf.decision_function(E) if clf is not None else np.zeros(len(E)))
        for i in range(len(E)):
            row = {"group": yl[i].split("_(")[0], "recording": g[i],
                   "window": int(wi[i]), "start_sec": float(wi[i]) * SEG_SEC}
            if feats is not None:
                row["trill_rate_hz"] = float(feats["trill_rate_hz"].iloc[i])
            if clf is not None:
                s = float(scores[i])
                p = 1.0 / (1.0 + np.exp(-s))
                row["prediction"] = pos if s >= 0 else neg
                row["correct"] = (row["prediction"] == row["group"])
                row["score"] = s
                row["confidence"] = p if s >= 0 else 1.0 - p
            for dd in watched:
                row[f"dim{dd}"] = float(E[i, dd])
            rows.append(row)
            embs.append(E[i])

        df = pd.DataFrame(rows)
        df.to_csv(out / f"{args.split}_predictions.csv", index=False)
        alld = pd.DataFrame(np.vstack(embs), columns=[f"dim{i}" for i in range(E.shape[1])])
        alld.insert(0, "recording", df["recording"]); alld.insert(0, "group", df["group"])
        alld.to_csv(out / f"{args.split}_all_dims.csv", index=False)

        if clf is not None:
            print(f"window accuracy: {df['correct'].mean():.3f}  "
                  f"({int(df['correct'].sum())}/{len(df)})")
            print("\nper species:")
            for sp, grp in df.groupby("group"):
                print(f"  {sp:16s} {int(grp['correct'].sum()):4d}/{len(grp):<4d} correct "
                      f"({grp['correct'].mean()*100:5.1f}%)   "
                      f"mean score {grp['score'].mean():+7.2f}")
            wrong = df[~df["correct"]]
            print(f"\n{len(wrong)} misclassified window(s)"
                  + (f", from {wrong['recording'].nunique()} recording(s)" if len(wrong) else ""))
            for _, r in wrong.head(12).iterrows():
                tr = r.get("trill_rate_hz", float("nan"))
                print(f"  {r['group']:16s} -> {r['prediction']:16s} score {r['score']:+6.2f} "
                      f"trill {tr:6.2f} Hz  t={r['start_sec']:.0f}s  {r['recording'][:38]}")
        print(f"\nsaved -> {out}\\  ({args.split}_predictions.csv, {args.split}_all_dims.csv)")
        return

    # ---------------- mode B: embed a folder of audio clips ----------------
    root = Path(args.input)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        raise SystemExit(f"no audio found under {root}")
    model = birdnet.load("acoustic", "2.4", "tf")

    print(f"{len(files)} clip(s) under {root}\n")
    with model.encode_session(n_workers=1) as session:
        for f in files:
            # group = the sub-folder directly under the input root
            rel = f.relative_to(root)
            group = rel.parts[0] if len(rel.parts) > 1 else "root"

            y, sr = librosa.load(str(f), sr=LOAD_SR, mono=True,
                                 offset=args.window * SEG_SEC, duration=SEG_SEC)
            want = int(round(SEG_SEC * sr))
            if y.size < want:
                y = np.pad(y, (0, want - y.size))

            measured = trill_rate(y, sr)
            emb = np.asarray(session.run_arrays((y, sr)).embeddings)
            if emb.ndim == 3:
                emb = emb[0]
            emb = emb[0]
            embs.append(emb)

            row = {"group": group, "file": f.name, "trill_rate_hz": measured}
            if clf is not None:
                score = float(clf.decision_function(emb.reshape(1, -1))[0])
                prob = 1.0 / (1.0 + np.exp(-score))
                row["prediction"] = pos if score >= 0 else neg
                row["score"] = score
                row["confidence"] = prob if score >= 0 else 1.0 - prob
            for d in watched:
                row[f"dim{d}"] = float(emb[d])
            rows.append(row)

            print(f"  [{group:>7}] {f.name[:46]:46s} trill {measured:6.2f} Hz"
                  + (f"   {row['prediction']:16s} score {row['score']:+7.2f} "
                     f"({row['confidence']*100:5.1f}%)" if clf is not None else ""))

    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison.csv", index=False)

    E = np.vstack(embs)
    alld = pd.DataFrame(E, columns=[f"dim{i}" for i in range(E.shape[1])])
    alld.insert(0, "file", df["file"])
    alld.insert(0, "group", df["group"])
    alld.to_csv(out / "all_dims.csv", index=False)

    # ---- before/after delta, when there are exactly two groups ----
    groups = list(dict.fromkeys(df["group"]))
    if len(groups) == 2:
        # "before" first if it is named that way, else folder order
        a, b = (("before", "after") if set(groups) == {"before", "after"}
                else (groups[0], groups[1]))
        ea = E[df["group"] == a].mean(axis=0)
        eb = E[df["group"] == b].mean(axis=0)
        delta = eb - ea
        dd = pd.DataFrame({"dim": np.arange(len(delta)), a: ea, b: eb,
                           "delta": delta, "abs_delta": np.abs(delta)})
        dd = dd.sort_values("abs_delta", ascending=False)
        dd.to_csv(out / "delta.csv", index=False)

        print(f"\n=== {b} minus {a} ===")
        ta = df.loc[df["group"] == a, "trill_rate_hz"].mean()
        tb = df.loc[df["group"] == b, "trill_rate_hz"].mean()
        print(f"  trill rate : {ta:.2f} -> {tb:.2f} Hz   "
              f"({'faster' if tb > ta else 'slower'})")
        if clf is not None:
            sa = df.loc[df["group"] == a, "score"].mean()
            sb = df.loc[df["group"] == b, "score"].mean()
            print(f"  probe score: {sa:+.2f} -> {sb:+.2f}   "
                  f"(shift {sb - sa:+.2f} toward "
                  f"{pos if sb > sa else neg})")

        print(f"\n  watched dimensions:")
        print(f"  {'dim':>6} {'group':<7} {a:>9} {b:>9} {'change':>9}")
        for d in watched:
            grp = ("trill" if d in TRILL_DIMS else
                   "pitch" if d in PITCH_DIMS else "top")
            print(f"  {d:6d} {grp:<7} {ea[d]:9.3f} {eb[d]:9.3f} {delta[d]:+9.3f}")

        print(f"\n  {args.top_changed} most-changed dimensions overall:")
        for _, r in dd.head(args.top_changed).iterrows():
            tag = ("  <- trill dim" if int(r["dim"]) in TRILL_DIMS else
                   "  <- top dim" if int(r["dim"]) in TOP_DIMS else "")
            print(f"    dim {int(r['dim']):4d}: {r[a]:7.3f} -> {r[b]:7.3f} "
                  f"({r['delta']:+.3f}){tag}")
        n_top = sum(1 for d in dd.head(args.top_changed)["dim"] if int(d) in TOP_DIMS)
        print(f"\n  of the {args.top_changed} most-changed dims, {n_top} are "
              f"probe top dims (by chance you would expect "
              f"~{args.top_changed * len(TOP_DIMS) / E.shape[1]:.1f})")

    print(f"\nsaved -> {out}\\  (comparison.csv, all_dims.csv"
          + (", delta.csv" if len(groups) == 2 else "") + ")")


if __name__ == "__main__":
    main()
