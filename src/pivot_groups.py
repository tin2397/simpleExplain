"""
pivot_groups.py
===============
Extract a stable group of related dimensions around each "pivot" dimension,
without having to choose one global number of clusters.

The problem this solves
-----------------------
Clustering all 1024 dimensions needs a cluster count k, and there is no
principled way to pick one. Internal correlation cannot choose it: splitting more
always raises the mean |r| inside groups, from 0.101 at k=2 to 0.611 at k=1000,
because the weakest pairs keep getting removed. Silhouette never rises above 0.04
at any k, so the embedding has no natural cluster structure to find. Any single k
is arbitrary.

The way out is to stop asking for one k. Take the dimensions you actually care
about (the probe's top dimensions), and for each one find the scale at which its
own neighbourhood stops changing. Different pivots settle at different scales,
which is exactly why one global k was wrong.

Stopping condition: STABILITY
-----------------------------
Sweep k. At each k, record which dimensions share a group with the pivot. A real
group survives across a wide span of k; an artefact appears at one k and dissolves
at the next. The longest run of consecutive k values giving identical membership
is the pivot's group.

Quality gate: CONTRAST
----------------------
    contrast = (mean |r| among group members) / (mean |r| from members to outsiders)

Unlike internal |r| on its own, contrast can FALL when a group is over-split,
because fragments end up as close to outsiders as to each other. It is also
measured against a real comparison rather than the 0.101 population baseline.
Groups below --min-contrast are rejected.

Two things this deliberately does NOT do
----------------------------------------
1. It does not force pivots apart. dim731 and dim922 correlate at +0.610 and stay
   in one group even at k=1000, where the largest group in the embedding is 4
   dimensions. When pivots share a stable group they are merged and reported once,
   because the data does not support splitting them.
2. It does not remove a group and re-cluster before handling the next pivot. That
   would make the answer depend on pivot order, since deleting dimensions changes
   the remaining distances. Every group is read off the SAME sweep instead.

Usage
-----
    python src/pivot_groups.py
    python src/pivot_groups.py --pivots 380 731 922 --min-contrast 2.5
    python src/pivot_groups.py --corr results/dim_correlations/corr_matrix.npy
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

# Sweep every 10 clusters. A coarse grid gives WRONG plateaus: jumping
# 250 -> 300 -> 350 -> 400 reported dim380's group as 14 dimensions stable over 2
# grid points, when a step of 10 shows the real plateau is 12 dimensions holding
# unbroken from k=310 to k=420. Plateau width is only meaningful if the grid is
# fine enough to resolve where membership actually changes.
DEFAULT_KS = list(range(50, 701, 10))


def contrast(A, members):
    """(mean |r| inside the group, mean |r| to everything outside)."""
    members = np.asarray(members)
    if members.size < 2:
        return np.nan, np.nan
    inside = A[np.ix_(members, members)][np.triu_indices(members.size, 1)]
    outside = A[np.ix_(members, np.setdiff1d(np.arange(A.shape[0]), members))]
    return float(np.nanmean(inside)), float(np.nanmean(outside))


def stable_group(groups, ks, min_size):
    """Longest run of consecutive k giving identical membership.

    Returns (members, k_lo, k_hi, span) or None if nothing qualifies.
    """
    best = None
    i = 0
    while i < len(ks):
        j = i
        while j + 1 < len(ks) and groups[ks[j + 1]] == groups[ks[i]]:
            j += 1
        span = j - i + 1
        if len(groups[ks[i]]) >= min_size and (best is None or span > best[3]):
            best = (sorted(groups[ks[i]]), ks[i], ks[j], span)
        i = j + 1
    return best


def main():
    ap = argparse.ArgumentParser(description="Stable dimension groups around pivots.")
    ap.add_argument("--corr", default="results/dim_correlations/corr_matrix.npy",
                    help="1024x1024 correlation matrix from dim_correlations.py.")
    ap.add_argument("--coef", default="results/probe/coefficients.csv",
                    help="source of default pivots (top dims by |coefficient|).")
    ap.add_argument("--pivots", type=int, nargs="*", default=None,
                    help="dimensions to build groups around (default: top 10 by |coef|).")
    ap.add_argument("--n-pivots", type=int, default=10)
    ap.add_argument("--ks", type=int, nargs="*", default=DEFAULT_KS,
                    help="cluster counts to sweep.")
    ap.add_argument("--min-contrast", type=float, default=2.0,
                    help="reject groups below this inside/outside ratio (default 2).")
    ap.add_argument("--min-size", type=int, default=3,
                    help="reject groups with fewer members than this (default 3).")
    ap.add_argument("--out-dir", default="results/dim_correlations")
    args = ap.parse_args()

    C = np.load(args.corr).astype(np.float64)
    n = C.shape[0]
    A = np.abs(C).copy()
    np.fill_diagonal(A, np.nan)
    D = 1 - np.abs(C)
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2                       # enforce exact symmetry for sklearn

    pop = float(np.nanmean(A[np.triu_indices(n, 1)]))

    pivots = args.pivots
    if pivots is None:
        w = pd.read_csv(args.coef)
        pivots = [int(v) for v in w.head(args.n_pivots).dim]
    print(f"{n} dimensions, population mean |r| = {pop:.3f}")
    print(f"pivots: {pivots}")
    print(f"sweeping k = {args.ks[0]} to {args.ks[-1]} ({len(args.ks)} values)\n")

    # ---- one sweep, reused for every pivot (so pivot order cannot matter) ----
    labs = {}
    for k in args.ks:
        labs[k] = AgglomerativeClustering(
            n_clusters=k, metric="precomputed", linkage="average").fit_predict(D)

    # ---- find each pivot's stable group ----
    found = {}
    for p in pivots:
        groups = {k: frozenset(np.where(labs[k] == labs[k][p])[0]) for k in args.ks}
        hit = stable_group(groups, args.ks, args.min_size)
        if hit is None:
            print(f"  dim{p:<5d} no group of >= {args.min_size} was stable; skipped")
            continue
        members, k0, k1, span = hit
        ins, outs = contrast(A, members)
        ratio = ins / outs if outs else np.nan
        if ratio < args.min_contrast:
            print(f"  dim{p:<5d} rejected: contrast {ratio:.2f}x "
                  f"below --min-contrast {args.min_contrast}")
            continue
        found[p] = dict(members=members, k_lo=k0, k_hi=k1, span=span,
                        inside=ins, outside=outs, contrast=ratio)

    # ---- merge pivots that share a group; do NOT force them apart ----
    merged = {}
    for p, info in found.items():
        merged.setdefault(frozenset(info["members"]), []).append(p)

    rows = []
    print(f"\n{len(merged)} distinct group(s) from {len(found)} pivot(s)\n")
    print(f"{'pivots':>24} {'k-range':>11} {'width':>6} {'size':>5} {'inside':>7} "
          f"{'outside':>8} {'contrast':>9}")
    for members, ps in sorted(merged.items(), key=lambda kv: -len(kv[0])):
        info = found[ps[0]]
        width = info["k_hi"] - info["k_lo"]
        print(f"{','.join('dim'+str(p) for p in ps):>24} "
              f"{f'{info["k_lo"]}-{info["k_hi"]}':>11} {width:6d} {len(members):5d} "
              f"{info['inside']:7.3f} {info['outside']:8.3f} {info['contrast']:8.2f}x")
        rows.append({"pivots": " ".join(str(p) for p in ps),
                     "n_pivots": len(ps),
                     "k_lo": info["k_lo"], "k_hi": info["k_hi"],
                     "k_width": width,
                     "k_span": info["span"], "size": len(members),
                     "inside_abs_r": round(info["inside"], 4),
                     "outside_abs_r": round(info["outside"], 4),
                     "contrast": round(info["contrast"], 3),
                     "vs_population": round(info["inside"] / pop, 2),
                     "members": " ".join(str(m) for m in sorted(members))})

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "pivot_groups.csv", index=False)

    # long format: one row per (group, member), easier to join onto other tables
    long = []
    for r in rows:
        for m in r["members"].split():
            long.append({"group_pivots": r["pivots"], "dim": int(m),
                         "group_size": r["size"], "contrast": r["contrast"]})
    pd.DataFrame(long).to_csv(out / "pivot_group_members.csv", index=False)

    print(f"\nsaved -> {out}\\pivot_groups.csv  ({len(rows)} groups)")
    print(f"         {out}\\pivot_group_members.csv  ({len(long)} rows)")
    print(f"\nreminder: 'inside' is meaningless on its own (it always rises with k). "
          f"Judge a group by CONTRAST and by how wide its stable k-range is.")


if __name__ == "__main__":
    main()
