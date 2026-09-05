"""
build_dataset_from_windows.py
=============================
Turn per-window embeddings from extract_target_windows.py into the SAME dataset
layout that build_window_dataset.py produces, so train_probe.py and
explain_shap.py run on it unchanged.

Why this exists rather than build_pair_dataset.py: that script assumes row i of a
*_emb.npy is window i of the recording, which is true for extract_embeddings.py
(it saves every window) but not for extract_target_windows.py (it saves only the
windows that passed the confidence filter, so a 6-row array can hold windows
0, 3, 5, 8, 11, 14). The mapping lives in windows.csv as emb_row -> window, and
this reads that instead of assuming it.

No further confidence filtering happens here: it was already applied during
extraction. The threshold used is recorded in meta.json for the write-up.

Output (matching datasets/window_dataset exactly):
    train/  X.npy  y.npy  groups.npy  win_index.npy
    test/   X.npy  y.npy  groups.npy  win_index.npy
    train_manifest.csv, test_manifest.csv   one row per recording
    meta.json

Split
-----
Grouped by RECORDING. Windows from one recording share a bird, a microphone, a
distance and a background, so a recording appearing in both halves would let the
probe memorise the recording rather than learn the species. Asserted disjoint.

Usage
-----
    python src/build_dataset_from_windows.py \
        --species "Corvus coronoides_Australian Raven" "Corvus mellori_Little Raven" \
        --out-dir datasets/Australian_Raven_vs_Little_Raven
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def load_species(emb_dir, species):
    """Stack kept windows for one species using windows.csv for the row mapping."""
    folder = Path(emb_dir) / species
    wcsv = folder / "windows.csv"
    if not wcsv.exists():
        raise SystemExit(f"missing {wcsv}\nrun src/extract_target_windows.py first")
    W = pd.read_csv(wcsv)
    X, rows = [], []
    for emb_name, grp in W.groupby("emb_path"):
        arr = np.load(folder / emb_name)
        for _, r in grp.iterrows():
            j = int(r.emb_row)
            if j >= len(arr):
                print(f"  skipping {r.recording} window {r.window}: "
                      f"emb_row {j} past end of {emb_name} ({len(arr)} rows)")
                continue
            X.append(arr[j])
            rows.append({"species": species, "recording": str(r.recording),
                         "window": int(r.window),
                         "confidence": float(r.confidence)})
    if not X:
        raise SystemExit(f"no embeddings loaded for {species}")
    return np.asarray(X, dtype=np.float32), pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(
        description="Build a train/test dataset from per-window embeddings.")
    ap.add_argument("--species", nargs=2, required=True, metavar=("A", "B"),
                    help="the two embeddings/ subfolder names.")
    ap.add_argument("--emb-dir", default="embeddings")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thresh", type=float, default=0.2,
                    help="recorded in meta.json only; filtering already happened "
                         "during extraction.")
    args = ap.parse_args()

    Xs, Ms = [], []
    for sp in args.species:
        x, m = load_species(args.emb_dir, sp)
        print(f"  {sp:<38} {len(m):5d} windows, {m.recording.nunique():3d} recordings")
        Xs.append(x)
        Ms.append(m)

    X = np.vstack(Xs)
    M = pd.concat(Ms, ignore_index=True)
    # Write real unicode arrays, not object arrays. pandas .values on a string
    # column gives dtype=object, and np.load refuses object arrays unless
    # allow_pickle=True, which train_probe.py does not pass. Going via a list
    # forces numpy to pick a proper <U dtype, matching datasets/window_dataset.
    y = np.array(M.species.tolist(), dtype=np.str_)
    g = np.array(M.recording.tolist(), dtype=np.str_)
    w = np.array(M.window.tolist(), dtype=np.int64)
    print(f"\ntotal {len(y)} windows, {len(np.unique(g))} recordings, "
          f"{X.shape[1]} dimensions")

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=args.test_size,
                                    random_state=args.seed).split(X, y, g))
    assert set(g[tr]).isdisjoint(set(g[te])), "recording leaked across split!"

    out = Path(args.out_dir)
    meta_splits = {}
    for name, idx in [("train", tr), ("test", te)]:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "X.npy", X[idx])              # (n, 1024) embeddings
        np.save(d / "y.npy", y[idx])              # (n,) species label per window
        np.save(d / "groups.npy", g[idx])         # (n,) recording id per window
        np.save(d / "win_index.npy", w[idx])      # (n,) window index in its recording

        man = (M.iloc[idx].groupby(["recording", "species"])
                 .size().reset_index(name="windows")
                 .sort_values(["species", "recording"]))
        man.to_csv(out / f"{name}_manifest.csv", index=False, encoding="utf-8")

        counts = {s: int((y[idx] == s).sum()) for s in args.species}
        meta_splits[name] = {"windows": int(len(idx)),
                             "recordings": int(len(set(g[idx]))),
                             "class_counts": counts}
        print(f"\n{name}: {len(idx)} windows from {len(set(g[idx]))} recordings")
        for s in args.species:
            print(f"    {s:<38} {counts[s]:5d}")

    meta = {"thresh": args.thresh, "test_size": args.test_size, "seed": args.seed,
            "n_features": int(X.shape[1]), "classes": sorted(args.species),
            "source": "extract_target_windows.py per-window embeddings "
                      "(windows.csv emb_row mapping)",
            **meta_splits}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\nsaved -> {out}\\")
    for p in sorted(out.rglob("*")):
        if p.is_file():
            print(f"    {p.relative_to(out)}")


if __name__ == "__main__":
    main()
