"""
dim_relationships.py
====================
Find related embedding dimensions: which dimensions activate together across
windows. Two dimensions are "related" if their values across the windows are
correlated (they rise and fall together). This helps un-spread the distributed
encoding into groups.

For each query dimension (default: the top dims by |coefficient|) it prints the
most-correlated other dimensions ("neighbour dimensions"), clusters all varying
dimensions into groups, reports which query dims share a group, and saves a
correlation heatmap of the query dimensions.

Comparing dimensions means comparing COLUMNS of X: dimension i is described by
its value across every window, X[:, i].

Usage
-----
    python src/dim_relationships.py
    python src/dim_relationships.py --dims 731 380 527 --k 10
    python src/dim_relationships.py --n-clusters 40 --top-query 10
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering


def main():
    ap = argparse.ArgumentParser(description="Relationships between embedding dims.")
    ap.add_argument("--data", default="datasets/window_dataset")
    ap.add_argument("--coef", default="results/probe/coefficients.csv",
                    help="source of top query dims (columns dim,weight,abs_weight).")
    ap.add_argument("--dims", type=int, nargs="*", default=None,
                    help="query dimensions (default: top --top-query by |weight|).")
    ap.add_argument("--top-query", type=int, default=8)
    ap.add_argument("--k", type=int, default=8, help="neighbour dims to show per query.")
    ap.add_argument("--n-clusters", type=int, default=40)
    ap.add_argument("--out-dir", default="results/dim_relationships")
    args = ap.parse_args()

    d = Path(args.data)
    X = np.vstack([np.load(d / "train" / "X.npy"),
                   np.load(d / "test" / "X.npy")])          # (N, 1024)
    n_dims = X.shape[1]

    # correlation between dimensions (columns). Constant dims give NaN, so drop them.
    active = X.std(axis=0) > 1e-8
    idx_active = np.where(active)[0]
    Ca = np.corrcoef(X[:, active], rowvar=False)            # (n_active, n_active)
    C = np.full((n_dims, n_dims), np.nan)
    C[np.ix_(idx_active, idx_active)] = Ca
    print(f"{active.sum()}/{n_dims} dimensions vary "
          f"(the rest are constant/zero and cannot be correlated).")

    # query dimensions
    if args.dims:
        query = [q for q in args.dims if active[q]]
    else:
        df = pd.read_csv(args.coef).sort_values("abs_weight", ascending=False)
        query = [q for q in df["dim"].tolist() if active[q]][:args.top_query]
    print(f"\nquery dims: {query}")

    # ---- nearest (most correlated) dimensions per query ----
    print("\n=== most-correlated dimensions for each query dim ===")
    for q in query:
        c = np.nan_to_num(C[q].copy())
        c[q] = 0.0                                          # skip self
        order = np.argsort(np.abs(c))[::-1][:args.k]        # relate either sign
        pairs = ", ".join(f"{int(j)}({c[j]:+.2f})" for j in order)
        print(f"  dim {q:4d}: {pairs}")

    # ---- cluster all varying dims: distance = 1 - |corr| ----
    dist = 1.0 - np.abs(np.nan_to_num(Ca))
    np.fill_diagonal(dist, 0.0)
    lab_active = AgglomerativeClustering(
        n_clusters=args.n_clusters, metric="precomputed", linkage="average"
    ).fit_predict(dist)
    labels = np.full(n_dims, -1)
    labels[idx_active] = lab_active

    print(f"\n=== clusters of the query dims (into {args.n_clusters} groups) ===")
    for q in query:
        same = [int(j) for j in query if j != q and labels[j] == labels[q]]
        note = f"shares group with {same}" if same else "no other query dim in its group"
        print(f"  dim {q:4d}: group {labels[q]:3d}   ({note})")

    # ---- heatmap of query-dim correlations ----
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sub = C[np.ix_(query, query)]
    plt.figure(figsize=(6, 5))
    im = plt.imshow(sub, vmin=-1, vmax=1, cmap="coolwarm")
    plt.colorbar(im, label="correlation")
    plt.xticks(range(len(query)), query, rotation=90)
    plt.yticks(range(len(query)), query)
    plt.title("Correlation between the top dimensions")
    plt.tight_layout()
    plt.savefig(out / "query_corr_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nsaved heatmap -> {out}\\query_corr_heatmap.png")


if __name__ == "__main__":
    main()
