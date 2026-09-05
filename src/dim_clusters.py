"""
dim_clusters.py
===============
Group ALL 1024 embedding dimensions by how they behave, and export the result.

dim_relationships.py answers "what is dimension 380 related to" for a handful of
query dimensions. This answers the same question for every dimension at once, and
writes tables you can look things up in later.

Method
------
A dimension is a COLUMN of X: its value across every window. Two dimensions are
related when those columns rise and fall together, so:

    C = np.corrcoef(X, rowvar=False)      # 1024 x 1024, 523,776 unique pairs
    D = 1 - |C|                           # distance: 0 = identical behaviour

The absolute value is deliberate. It treats r = -0.9 as related as r = +0.9, on
the grounds that a dimension moving exactly opposite to another carries the same
information with a flipped sign. Pass --signed to use 1 - C instead, which pushes
anti-correlated dimensions apart.

Clusters come from average-linkage agglomerative clustering. By default a
DISTANCE THRESHOLD is used rather than a fixed cluster count, because fixing the
count produces one enormous group: at 40 clusters, half the embedding lands in a
single blob whose mean internal correlation is 0.14 against 0.10 for a random
group of the same size, which is barely better than chance.

Nothing about the features is used to form the clusters. Feature correlations are
attached afterwards, purely to interpret groups that were found blind.

Outputs (into --out-dir)
------------------------
    dim_clusters.csv     one row per dimension: its cluster, that cluster's size,
                         how strongly it sits in it, its nearest neighbours, the
                         probe coefficient, and its correlation with each feature
    cluster_summary.csv  one row per cluster: size, internal tightness, and mean
                         correlation with each feature
    corr_matrix.npy      the full 1024 x 1024 correlation matrix

Usage
-----
    python src/dim_clusters.py
    python src/dim_clusters.py --threshold 0.75 --k 8
    python src/dim_clusters.py --n-clusters 200
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from measure_features import FEATURES


def main():
    ap = argparse.ArgumentParser(description="Cluster all embedding dimensions.")
    ap.add_argument("--data", default="datasets/window_dataset")
    ap.add_argument("--coef", default="results/probe/coefficients.csv",
                    help="probe coefficients, joined on for reference.")
    ap.add_argument("--threshold", type=float, default=0.80,
                    help="merge dimensions closer than this distance, i.e. |r| above "
                         "1 - threshold (default 0.80, so |r| > 0.20).")
    ap.add_argument("--n-clusters", type=int, default=None,
                    help="fixed cluster count instead of --threshold. Produces one "
                         "huge group at small values; use with care.")
    ap.add_argument("--signed", action="store_true",
                    help="use 1 - r instead of 1 - |r|, keeping anti-correlated "
                         "dimensions apart.")
    ap.add_argument("--k", type=int, default=6, help="how many neighbours to list.")
    ap.add_argument("--out-dir", default="results/dim_clusters")
    args = ap.parse_args()

    d = Path(args.data)
    X = np.vstack([np.load(d / s / "X.npy") for s in ["train", "test"]])
    F = pd.concat([pd.read_csv(d / s / "features.csv") for s in ["train", "test"]],
                  ignore_index=True)
    print(f"{X.shape[0]} windows x {X.shape[1]} dimensions")

    # ---- correlation between every pair of dimensions ----
    C = np.nan_to_num(np.corrcoef(X, rowvar=False))
    n = C.shape[0]
    D = (1 - C) if args.signed else (1 - np.abs(C))
    np.fill_diagonal(D, 0.0)
    D = np.clip(D, 0, None)
    print(f"correlation matrix {C.shape}, {n*(n-1)//2:,} unique pairs")

    # ---- cluster ----
    if args.n_clusters:
        model = AgglomerativeClustering(n_clusters=args.n_clusters,
                                        metric="precomputed", linkage="average")
    else:
        model = AgglomerativeClustering(n_clusters=None, distance_threshold=args.threshold,
                                        metric="precomputed", linkage="average")
    lab = model.fit_predict(D)
    sizes = np.bincount(lab)
    print(f"{len(sizes)} clusters: largest {sizes.max()} dims "
          f"({100*sizes.max()/n:.0f}%), {(sizes == 1).sum()} singletons, "
          f"median size {int(np.median(sizes))}")

    # ---- is each cluster tighter than chance? ----
    rng = np.random.default_rng(0)

    def tightness(idx):
        if len(idx) < 2:
            return np.nan
        sub = np.abs(C[np.ix_(idx, idx)])
        return float(sub[np.triu_indices(len(idx), 1)].mean())

    def chance(size):
        if size < 2:
            return np.nan
        r = rng.choice(n, size, replace=False)
        sub = np.abs(C[np.ix_(r, r)])
        return float(sub[np.triu_indices(size, 1)].mean())

    # ---- interpretation layer: features are attached AFTER clustering ----
    feat_r = {}
    for f in FEATURES:
        v = F[f].values
        m = np.isfinite(v)
        feat_r[f] = np.array([np.corrcoef(v[m], X[m][:, i])[0, 1]
                              if X[m][:, i].std() > 0 else np.nan for i in range(n)])

    coef = pd.Series(dtype=float)
    if Path(args.coef).exists():
        coef = pd.read_csv(args.coef).set_index("dim")["weight"]

    # ---- per-dimension table ----
    order = np.argsort(-np.abs(C), axis=1)
    rows = []
    for i in range(n):
        idx = np.where(lab == lab[i])[0]
        others = [j for j in idx if j != i]
        rows.append({
            "dim": i,
            "cluster": int(lab[i]),
            "cluster_size": len(idx),
            "mean_r_to_own_cluster": (float(np.abs(C[i, others]).mean())
                                      if others else np.nan),
            "probe_coef": float(coef.get(i, np.nan)),
            "neighbours": " ".join(f"{j}({C[i, j]:+.2f})"
                                   for j in order[i, 1:args.k + 1]),
            **{f"r_{f}": float(feat_r[f][i]) for f in FEATURES},
        })
    dims_df = pd.DataFrame(rows)

    # ---- per-cluster table ----
    crows = []
    for c in range(len(sizes)):
        idx = np.where(lab == c)[0]
        crows.append({
            "cluster": c,
            "size": len(idx),
            "internal_mean_abs_r": tightness(idx),
            "chance_mean_abs_r": chance(len(idx)),
            "members": " ".join(map(str, idx[:40])) + (" ..." if len(idx) > 40 else ""),
            **{f"mean_r_{f}": float(np.nanmean(feat_r[f][idx])) for f in FEATURES},
        })
    cl_df = pd.DataFrame(crows).sort_values("size", ascending=False)
    cl_df["tighter_than_chance"] = cl_df.internal_mean_abs_r - cl_df.chance_mean_abs_r

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dims_df.to_csv(out / "dim_clusters.csv", index=False)
    cl_df.to_csv(out / "cluster_summary.csv", index=False)
    np.save(out / "corr_matrix.npy", C)

    print(f"\nthe 12 largest clusters:")
    print(f"  {'id':>4} {'size':>5} {'internal|r|':>11} {'chance':>7} {'gain':>6} "
          + " ".join(f"{f[:9]:>10}" for f in FEATURES[:3]))
    for _, r in cl_df.head(12).iterrows():
        print(f"  {int(r.cluster):4d} {int(r['size']):5d} {r.internal_mean_abs_r:11.2f} "
              f"{r.chance_mean_abs_r:7.2f} {r.tighter_than_chance:+6.2f} "
              + " ".join(f"{r['mean_r_'+f]:10.2f}" for f in FEATURES[:3]))

    print(f"\nsaved -> {out}\\dim_clusters.csv, cluster_summary.csv, corr_matrix.npy")


if __name__ == "__main__":
    main()
