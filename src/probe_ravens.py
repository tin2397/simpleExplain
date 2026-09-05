"""
probe_ravens.py
===============
Split, train and explain in one pass for a pair whose embeddings were produced by
extract_target_windows.py. Split by recording, fit a logistic-regression probe,
report accuracy, then run exact SHAP over the 1024 dimensions.

Everything lands in --out-dir under a --prefix, so a second pair can share a
folder with the first without overwriting it. The Pair A (Sparrow vs Junco)
results already live in results/probe/ with unprefixed names; this writes
ravens_* alongside them and touches nothing existing.

Why it does not use build_pair_dataset.py
-----------------------------------------
That script assumes row i of a *_emb.npy is window i of the recording. It is
right for extract_embeddings.py, which saves every window. extract_target_windows.py
saves ONLY the windows that passed the confidence filter, so a 6-row array can
hold windows 0, 3, 5, 8, 11, 14 and row 3 is not window 3. The mapping lives in
windows.csv (emb_row -> window), which is what this reads.

The confidence filter was already applied during extraction, so no further
filtering happens here.

Split
-----
Grouped by RECORDING. Windows from one recording are highly correlated (the same
bird, microphone, distance and background), so letting a recording appear in both
train and test would inflate accuracy by letting the probe memorise the recording
rather than learn the species. The split is asserted disjoint.

Usage
-----
    python src/probe_ravens.py
    python src/probe_ravens.py --C 0.1 --penalty l1 --top 30
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_SPECIES = ["Corvus coronoides_Australian Raven",
                   "Corvus mellori_Little Raven"]


def load_species(emb_dir, species):
    """Stack the kept windows for one species, using windows.csv for the mapping."""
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
            if j >= len(arr):                   # defensive: stale csv vs npy
                continue
            X.append(arr[j])
            rows.append({"species": species, "recording": r.recording,
                         "window": int(r.window), "start_sec": float(r.start_sec),
                         "confidence": float(r.confidence)})
    if not X:
        raise SystemExit(f"no embeddings loaded for {species}")
    return np.asarray(X, dtype=np.float32), pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Split, probe and SHAP for a raven pair.")
    ap.add_argument("--species", nargs=2, default=DEFAULT_SPECIES)
    ap.add_argument("--emb-dir", default="embeddings")
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--penalty", default="l2", choices=["l1", "l2"])
    ap.add_argument("--C", type=float, default=1.0,
                    help="inverse regularisation strength; smaller = simpler model.")
    ap.add_argument("--top", type=int, default=20, help="dimensions to print/plot.")
    ap.add_argument("--out-dir", default="results/probe")
    ap.add_argument("--prefix", default="ravens_",
                    help="filename prefix so this does not overwrite another pair.")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    P = args.prefix

    # ---------------- load ----------------
    Xs, Ms = [], []
    for sp in args.species:
        x, m = load_species(args.emb_dir, sp)
        print(f"  {sp:<36} {len(m):5d} windows, {m.recording.nunique():3d} recordings")
        Xs.append(x)
        Ms.append(m)
    X = np.vstack(Xs)
    M = pd.concat(Ms, ignore_index=True)
    y = M.species.values
    groups = M.recording.values
    print(f"\ntotal {len(y)} windows, {len(np.unique(groups))} recordings, "
          f"{X.shape[1]} dimensions")
    print(f"class balance: " + ", ".join(
        f"{s.split('_')[-1]} {int((y == s).sum())}" for s in args.species))

    # ---------------- split by recording ----------------
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=args.test_size,
                                    random_state=args.seed).split(X, y, groups))
    assert set(groups[tr]).isdisjoint(set(groups[te])), "recording leaked across split!"
    print(f"\nsplit by recording: train {len(tr)} windows "
          f"({len(set(groups[tr]))} recs), test {len(te)} windows "
          f"({len(set(groups[te]))} recs)")

    # ---------------- fit ----------------
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(penalty=args.penalty, C=args.C, max_iter=2000,
                           class_weight="balanced",
                           solver="liblinear" if args.penalty == "l1" else "lbfgs"))
    clf.fit(X[tr], y[tr])
    pred = clf.predict(X[te])
    acc = float((pred == y[te]).mean())
    train_acc = float((clf.predict(X[tr]) == y[tr]).mean())

    # per-recording vote
    T = pd.DataFrame({"recording": groups[te], "true": y[te], "pred": pred})
    votes = T.groupby("recording").agg(
        true=("true", "first"),
        pred=("pred", lambda s: s.value_counts().idxmax()))
    rec_acc = float((votes.true == votes.pred).mean())

    print(f"\nwindow accuracy   : {acc:.3f}  ({int((pred == y[te]).sum())}/{len(te)})"
          f"      [train {train_acc:.3f}]")
    print(f"recording accuracy: {rec_acc:.3f}  "
          f"({int((votes.true == votes.pred).sum())}/{len(votes)})")

    print("\nconfusion (test windows):")
    cm = pd.crosstab(pd.Series(y[te], name="true"), pd.Series(pred, name="predicted"))
    print(cm.to_string())
    print("\nper species:")
    for s in args.species:
        k = y[te] == s
        if k.sum():
            print(f"  {s:<36} {int((pred[k] == s).sum()):4d}/{int(k.sum()):<4d} "
                  f"({100*(pred[k] == s).mean():5.1f}%)")

    # ---------------- coefficients ----------------
    lr = clf.steps[-1][1]
    w = lr.coef_[0]
    C = pd.DataFrame({"dim": np.arange(len(w)), "weight": w,
                      "abs_weight": np.abs(w)}).sort_values("abs_weight",
                                                            ascending=False)
    C.to_csv(out / f"{P}coefficients.csv", index=False)
    neg, pos = clf.classes_
    print(f"\nclasses: negative = {neg}, positive = {pos}")
    print(f"largest |coefficient| {np.abs(w).max():.3f}; "
          f"sum of all |coefficients| {np.abs(w).sum():.1f}  "
          f"-> top dim carries {100*np.abs(w).max()/np.abs(w).sum():.2f}% of the total")
    print(f"\ntop {args.top} dimensions by |coefficient|:")
    for _, r in C.head(args.top).iterrows():
        side = pos if r.weight > 0 else neg
        print(f"  dim{int(r.dim):<5d} {r.weight:+.4f}   -> {side.split('_')[-1]}")

    metrics = {"species": args.species, "n_windows": int(len(y)),
               "n_recordings": int(len(np.unique(groups))),
               "class_counts": {s: int((y == s).sum()) for s in args.species},
               "penalty": args.penalty, "C": args.C, "seed": args.seed,
               "test_size": args.test_size,
               "train_windows": int(len(tr)), "test_windows": int(len(te)),
               "train_accuracy": train_acc, "window_accuracy": acc,
               "recording_accuracy": rec_acc,
               "max_abs_coefficient": float(np.abs(w).max()),
               "sum_abs_coefficients": float(np.abs(w).sum()),
               "classes": list(clf.classes_)}
    (out / f"{P}metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(clf, out / f"{P}model.joblib")

    # ---------------- SHAP ----------------
    # LinearExplainer is EXACT for a linear model: no sampling, no approximation.
    # It runs on the SCALED features, which is what the coefficients act on.
    import shap
    Xtr_s = clf.steps[0][1].transform(X[tr])
    Xte_s = clf.steps[0][1].transform(X[te])
    expl = shap.LinearExplainer(lr, Xtr_s)
    sv = expl.shap_values(Xte_s)
    names = [f"dim{i}" for i in range(X.shape[1])]

    imp = pd.DataFrame({"dim": np.arange(X.shape[1]),
                        "mean_abs_shap": np.abs(sv).mean(0),
                        "mean_shap": sv.mean(0),
                        "coefficient": w}).sort_values("mean_abs_shap",
                                                       ascending=False)
    imp.to_csv(out / f"{P}shap_importance.csv", index=False)

    plt.figure()
    shap.summary_plot(sv, Xte_s, feature_names=names, plot_type="bar",
                      max_display=args.top, show=False)
    plt.title(f"SHAP importance, {args.species[0].split('_')[-1]} vs "
              f"{args.species[1].split('_')[-1]}", fontsize=11)
    plt.tight_layout()
    plt.savefig(out / f"{P}shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(sv, Xte_s, feature_names=names, max_display=args.top,
                      show=False)
    plt.title(f"SHAP beeswarm (positive pushes toward "
              f"{clf.classes_[1].split('_')[-1]})", fontsize=11)
    plt.tight_layout()
    plt.savefig(out / f"{P}shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # how concentrated is the explanation?
    o = np.sort(imp.mean_abs_shap.values)[::-1]
    frac = np.cumsum(o) / o.sum()
    n50 = int(np.searchsorted(frac, 0.50) + 1)
    n90 = int(np.searchsorted(frac, 0.90) + 1)
    print(f"\nSHAP: {n50} dimensions carry 50% of the total attribution, "
          f"{n90} carry 90% (of {X.shape[1]})")
    metrics["shap_dims_for_50pct"] = n50
    metrics["shap_dims_for_90pct"] = n90
    (out / f"{P}metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nsaved -> {out}\\{P}*")
    for f in sorted(out.glob(f"{P}*")):
        print(f"    {f.name}")


if __name__ == "__main__":
    main()
