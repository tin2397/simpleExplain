"""
Assemble a single-window training set from BirdNET embeddings, labelled by
species (folder name) and cleaned by BirdNET's own per-window confidence, then
split by recording so no recording leaks across train/test.

Each 3-second window is one sample (1024 features). A window is kept only if
BirdNET detected the recording's own species there with confidence >= --thresh
(use --thresh 0 to keep every window, for the unfiltered comparison).

Usage
-----
    python src/build_window_dataset.py                       # thresh 0.2 -> datasets/window_dataset/
    python src/build_window_dataset.py --thresh 0.0          # keep all windows
    python src/build_window_dataset.py --out-dir datasets/pairA_unfiltered --thresh 0.0

Output layout
-------------
    <out-dir>/
        train/  X.npy  y.npy  groups.npy  win_index.npy
        test/   X.npy  y.npy  groups.npy  win_index.npy
        train_manifest.csv, test_manifest.csv  (one row per recording: recording, species, windows)
        meta.json    (threshold, seed, classes, counts)
    win_index.npy is the window index within its recording; start time = win_index * 3 s.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SEG_SEC = 3.0  # BirdNET v2.4 window length (seconds)


def to_seconds(t: str) -> float:
    """'00:00:03.00' -> 3.0"""
    h, m, s = str(t).split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def rec_id_from_path(p: str) -> str:
    """Filename stem from a Windows-or-POSIX path string, no extension."""
    return Path(str(p).replace("\\", "/")).stem


def build_confidence_lookup(pred_dir: Path) -> dict:
    """{(rec_id, window_index): {species_name: confidence}} from prediction CSVs."""
    need = {"input", "start_time", "end_time", "species_name", "confidence"}
    lookup = defaultdict(dict)
    csvs = list(pred_dir.rglob("*_predictions.csv"))
    for csv in csvs:
        df = pd.read_csv(csv)
        if not need.issubset(df.columns):
            print(f"  skip (unexpected columns): {csv}")
            continue
        for _, row in df.iterrows():
            start, end = to_seconds(row["start_time"]), to_seconds(row["end_time"])
            if start >= end:                 # drop phantom/garbage rows
                continue
            rec = rec_id_from_path(row["input"])
            win = int(round(start / SEG_SEC))
            sp = str(row["species_name"])
            c = float(row["confidence"])
            lookup[(rec, win)][sp] = max(lookup[(rec, win)].get(sp, 0.0), c)
    print(f"read {len(csvs)} prediction file(s); "
          f"{len(lookup)} (recording, window) entries")
    return lookup


def assemble(emb_dir: Path, conf_lookup: dict):
    """Walk embeddings -> X, y (species), groups (recording), conf, win_index.

    win_index is the window's index WITHIN its recording (0, 1, 2, ...), so its
    start time in the original audio is win_index * 3 seconds. That lets a window
    be traced back to the exact 3-second clip it came from.
    """
    X, y, groups, conf, win = [], [], [], [], []
    for npy in emb_dir.rglob("*_emb.npy"):
        if npy.parent == emb_dir:            # skip stray flat files in the root
            continue
        arr = np.load(npy)                   # (n_segments, 1024)
        folder = npy.parent.name             # species folder
        common = folder.split("_(")[0]       # common name -> matches species_name
        rec = npy.stem.removesuffix("_emb")  # match the prediction rec_id
        for i in range(len(arr)):
            wc = conf_lookup.get((rec, i), {})
            c = max((cf for sp, cf in wc.items() if common in sp), default=0.0)
            X.append(arr[i]); y.append(folder); groups.append(rec)
            conf.append(c); win.append(i)
    if not X:
        raise SystemExit(f"No *_emb.npy found under species sub-folders of {emb_dir}")
    return (np.asarray(X), np.array(y), np.array(groups),
            np.array(conf), np.array(win))


def main():
    ap = argparse.ArgumentParser(description="Build the single-window probe dataset.")
    ap.add_argument("--emb-dir", default="embeddings")
    ap.add_argument("--pred-dir", default="outputs")
    ap.add_argument("--thresh", type=float, default=0.2,
                    help="min per-window target confidence (0 keeps all windows).")
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="datasets/window_dataset",
                    help="folder to write train/ and test/ splits into.")
    args = ap.parse_args()

    conf_lookup = build_confidence_lookup(Path(args.pred_dir))
    X, y, groups, conf, win = assemble(Path(args.emb_dir), conf_lookup)
    print(f"assembled {len(X)} windows from {len(set(groups))} recordings, "
          f"{len(np.unique(y))} class(es)")

    keep = conf >= args.thresh
    Xf, yf, gf, wf = X[keep], y[keep], groups[keep], win[keep]
    print(f"kept {int(keep.sum())}/{len(keep)} windows at thresh={args.thresh}")
    for cls in np.unique(yf):
        m = yf == cls
        print(f"  {cls}: {int(m.sum())} windows / {len(set(gf[m]))} recordings")

    if len(np.unique(yf)) < 2:
        raise SystemExit("Need >= 2 classes after filtering; lower --thresh.")

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=args.test_size,
                                    random_state=args.seed).split(Xf, yf, gf))
    X_tr, X_te, y_tr, y_te, g_tr, g_te = (Xf[tr], Xf[te], yf[tr], yf[te],
                                          gf[tr], gf[te])
    w_tr, w_te = wf[tr], wf[te]
    assert set(g_tr).isdisjoint(set(g_te)), "recording leaked across split!"
    print(f"train: {len(X_tr)} windows / {len(set(g_tr))} recs | "
          f"test: {len(X_te)} windows / {len(set(g_te))} recs")

    out = Path(args.out_dir)
    for name, (Xs, ys, gs, ws) in {"train": (X_tr, y_tr, g_tr, w_tr),
                                   "test":  (X_te, y_te, g_te, w_te)}.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "X.npy", Xs)          # (n, 1024) embeddings
        np.save(d / "y.npy", ys)          # (n,) species label per window
        np.save(d / "groups.npy", gs)     # (n,) recording id per window
        np.save(d / "win_index.npy", ws)  # (n,) window index within its recording
        # one manifest CSV per split: one row per recording (not per window)
        recs = sorted(set(gs))
        pd.DataFrame({
            "recording": recs,
            "species": [ys[gs == r][0].split("_(")[0] for r in recs],
            "windows": [int((gs == r).sum()) for r in recs],
        }).to_csv(out / f"{name}_manifest.csv", index=False, encoding="utf-8")
    meta = {
        "thresh": args.thresh,
        "test_size": args.test_size,
        "seed": args.seed,
        "n_features": int(X.shape[1]),
        "classes": sorted(np.unique(yf).tolist()),
        "train": {"windows": int(len(X_tr)), "recordings": len(set(g_tr))},
        "test": {"windows": int(len(X_te)), "recordings": len(set(g_te))},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved split -> {out}\\  "
          f"(train/, test/, meta.json, train_manifest.csv, test_manifest.csv)")


if __name__ == "__main__":
    main()
