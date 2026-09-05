"""
dim_feature_table.py
====================
Correlate EVERY embedding dimension with every measured acoustic feature
(from measure_features.py) to give each dimension a tentative meaning.

For each of the 1024 dims: Pearson correlation with each feature across all
windows (train + test), the best-matching feature, and its strength. Also the
reverse view: for each feature, the dims that carry it most strongly.

Outputs (results/dim_feature_table/):
  dim_feature_correlations.csv  one row per dim: corr with every feature,
                                best_feature, best_abs_corr  (sorted by best_abs_corr)
  feature_top_dims.csv          per feature: the top-|corr| dimensions
  (console) the table rows for the probe's top dims, to close the loop
            between "separates the species" and "tracks a named feature"

Usage
-----
    python src/dim_feature_table.py
    python src/dim_feature_table.py --top-dims 10 --top-per-feature 12
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Dim-to-feature correlation table.")
    ap.add_argument("--data", default="datasets/window_dataset")
    ap.add_argument("--coef", default="results/probe/coefficients.csv")
    ap.add_argument("--out-dir", default="results/dim_feature_table")
    ap.add_argument("--top-dims", type=int, default=10,
                    help="probe top dims to report on the console.")
    ap.add_argument("--top-per-feature", type=int, default=10)
    args = ap.parse_args()

    d = Path(args.data)
    X = np.vstack([np.load(d / "train" / "X.npy"), np.load(d / "test" / "X.npy")])
    F = pd.concat([pd.read_csv(d / "train" / "features.csv"),
                   pd.read_csv(d / "test" / "features.csv")], ignore_index=True)
    assert len(X) == len(F), "features not aligned with embeddings; re-run measure_features"
    feats = list(F.columns)

    # keep rows where every feature is measured
    ok = np.isfinite(F.values).all(axis=1)
    Xo, Fo = X[ok], F.values[ok]
    print(f"correlating {X.shape[1]} dims x {len(feats)} features "
          f"over {ok.sum()}/{len(ok)} windows")

    # Pearson correlation dims x features (guard constant dims)
    Xs = (Xo - Xo.mean(0)) / np.where(Xo.std(0) < 1e-8, np.nan, Xo.std(0))
    Fs = (Fo - Fo.mean(0)) / np.where(Fo.std(0) < 1e-8, np.nan, Fo.std(0))
    C = np.nan_to_num(Xs.T @ Fs / len(Xo))            # (1024, n_feats)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tab = pd.DataFrame(C, columns=feats)
    tab.insert(0, "dim", np.arange(X.shape[1]))
    best = np.abs(C).argmax(axis=1)
    tab["best_feature"] = [feats[j] for j in best]
    tab["best_corr"] = C[np.arange(len(C)), best]
    tab["best_abs_corr"] = np.abs(tab["best_corr"])
    tab = tab.sort_values("best_abs_corr", ascending=False)
    tab.to_csv(out / "dim_feature_correlations.csv", index=False)

    rows = []
    for j, f in enumerate(feats):
        top = np.argsort(np.abs(C[:, j]))[::-1][:args.top_per_feature]
        rows += [{"feature": f, "rank": r + 1, "dim": int(t), "corr": float(C[t, j])}
                 for r, t in enumerate(top)]
    pd.DataFrame(rows).to_csv(out / "feature_top_dims.csv", index=False)

    # summary: how much of the embedding do the measured features explain?
    strong, weak = (tab["best_abs_corr"] >= 0.5).sum(), (tab["best_abs_corr"] < 0.2).sum()
    print(f"\ndims with |corr| >= 0.5 to some feature: {strong}/{len(tab)}")
    print(f"dims with |corr| <  0.2 to every feature: {weak}/{len(tab)} "
          f"(not explained by these features)")

    print("\n=== the probe's top dims: what do they track? ===")
    coefs = pd.read_csv(args.coef).sort_values("abs_weight", ascending=False)
    look = tab.set_index("dim")
    for dim in coefs["dim"].head(args.top_dims):
        r = look.loc[dim]
        also = sorted((f for f in feats if abs(r[f]) >= 0.4 and f != r["best_feature"]),
                      key=lambda f: -abs(r[f]))
        extra = f"   also {', '.join(f'{f}({r[f]:+.2f})' for f in also)}" if also else ""
        print(f"  dim {dim:4d}: {r['best_feature']:18s} corr {r['best_corr']:+.2f}{extra}")

    print("\n=== strongest dim per feature ===")
    for j, f in enumerate(feats):
        t = int(np.abs(C[:, j]).argmax())
        print(f"  {f:18s}: dim {t:4d} ({C[t, j]:+.2f})")

    # ---------------- one CSV per feature, with the species controls ----------------
    # A pooled correlation is not interpretable on its own here. The two species
    # differ in the feature, so ANY dimension that separates them will correlate
    # with it whether or not it encodes it: two flat lines at different heights,
    # pooled, manufacture a slope out of the gap between them. On Pair A this
    # inflated four of the probe's top five dims, all of which collapsed to a
    # partial correlation near zero once species was regressed out.
    y = np.concatenate([np.load(d / "train" / "y.npy"), np.load(d / "test" / "y.npy")])[ok]
    species = sorted(np.unique(y).tolist())
    per_dir = out / "by_feature"
    per_dir.mkdir(parents=True, exist_ok=True)

    coef_map = dict(zip(coefs["dim"], coefs["weight"]))
    rank_map = {int(dd): i + 1 for i, dd in enumerate(coefs["dim"])}

    def corr(a, b):
        if a.std() < 1e-12 or b.std() < 1e-12:
            return np.nan
        return float(np.corrcoef(a, b)[0, 1])

    for j, f in enumerate(feats):
        fv = Fo[:, j]
        rows_f = []
        # species as a centred dummy, for the partial correlation
        D_ = (y == species[0]).astype(float)
        D_ = D_ - D_.mean()
        ft = fv - fv.mean()
        ft = ft - (ft @ D_) / (D_ @ D_) * D_
        for i in range(Xo.shape[1]):
            xv = Xo[:, i]
            xr = xv - xv.mean()
            xr = xr - (xr @ D_) / (D_ @ D_) * D_
            rec = {"dim": i, "pooled_r": corr(fv, xv)}
            for s in species:
                k = y == s
                rec[f"within_{s.split('_')[-1].replace(' ', '_')}"] = corr(fv[k], xv[k])
            rec["partial_r"] = corr(ft, xr)
            rec["probe_coef"] = float(coef_map.get(i, 0.0))
            rec["probe_rank"] = int(rank_map.get(i, 0))
            rows_f.append(rec)
        T = pd.DataFrame(rows_f)
        T["abs_pooled"] = T.pooled_r.abs()
        T = T.sort_values("abs_pooled", ascending=False).drop(columns="abs_pooled")
        T.insert(2, "pooled_rank", np.arange(1, len(T) + 1))
        T.to_csv(per_dir / f"{f}.csv", index=False)

        w_cols = [c for c in T.columns if c.startswith("within_")]
        survives = T[(T.pooled_r.abs() >= 0.2) & (T.partial_r.abs() >= 0.2) &
                     (np.sign(T.partial_r) == np.sign(T.pooled_r))]
        print(f"\n  --- {f} ---")
        print(f"    {'dim':>5} {'pooled':>7} {'rank':>5} " +
              " ".join(f"{c.replace('within_', '')[:12]:>13}" for c in w_cols) +
              f" {'partial':>8} {'coef':>7}")
        for _, r in T.head(5).iterrows():
            print(f"    {int(r.dim):5d} {r.pooled_r:+7.2f} {int(r.pooled_rank):5d} " +
                  " ".join(f"{r[c]:+13.2f}" for c in w_cols) +
                  f" {r.partial_r:+8.2f} {r.probe_coef:+7.3f}")
        print(f"    dims surviving the species control (|pooled| and |partial| "
              f">= 0.2, same sign): {len(survives)}")

    print(f"\nsaved -> {out}\\  (dim_feature_correlations.csv, feature_top_dims.csv)")
    print(f"         {per_dir}\\  (one CSV per feature, with within-species and "
          f"partial columns)")


if __name__ == "__main__":
    main()
