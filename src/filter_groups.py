"""
filter_groups.py
================
Cut each stable group from pivot_groups.py down to a fixed number of dimensions,
keeping the members most strongly tied to that group's pivots.

Why: stability finds groups of honest but awkward sizes. The 731/527/922/37 group
has 75 members, which is too many to reason about or to put in a figure. This
picks the strongest N.

Ranking: for every member of a group, take its correlation with each of that
group's pivots, and average the ABSOLUTE values.

    score(d) = mean over pivots p of |r(d, p)|

Absolute, not signed, because the grouping itself was built on |r| (distance was
1 - |r|), so a dimension that moves opposite to a pivot is still "related" to it.
The trade-off is that a dimension correlating +0.5 with one pivot and -0.5 with
another scores as highly as one correlating +0.5 with both, even though the second
is far more coherent. The `sign_coherent` column flags this: it is False when a
dimension's correlations with the pivots do not all share a sign. Check it before
trusting a member.

Pivots are always kept, and count toward the total. A group already at or below
--top-n is passed through untouched.

This does NOT modify pivot_groups.csv. It writes a separate filtered view.

Usage
-----
    python src/filter_groups.py                 # 10 dimensions per group
    python src/filter_groups.py --top-n 6
    python src/filter_groups.py --rank-by members   # rank by ties to the whole
                                                    # group, not just the pivots
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Trim pivot groups to their strongest members.")
    ap.add_argument("--groups", default="results/dim_correlations/pivot_groups.csv")
    ap.add_argument("--corr", default="results/dim_correlations/corr_matrix.npy")
    ap.add_argument("--top-n", type=int, default=10,
                    help="dimensions to keep per group, pivots included (default 10).")
    ap.add_argument("--rank-by", choices=["pivots", "members"], default="pivots",
                    help="'pivots': mean |r| to that group's pivots (default). "
                         "'members': mean |r| to every other member of the group.")
    ap.add_argument("--out", default="results/dim_correlations/filtered_groups.csv")
    args = ap.parse_args()

    C = np.load(args.corr).astype(np.float64)
    A = np.abs(C)
    G = pd.read_csv(args.groups)

    def contrast(members):
        members = np.asarray(members)
        if members.size < 2:
            return np.nan, np.nan
        Aq = A.copy(); np.fill_diagonal(Aq, np.nan)
        inside = Aq[np.ix_(members, members)][np.triu_indices(members.size, 1)]
        outside = Aq[np.ix_(members, np.setdiff1d(np.arange(A.shape[0]), members))]
        return float(np.nanmean(inside)), float(np.nanmean(outside))

    rows, longrows = [], []
    print(f"trimming {len(G)} group(s) to {args.top_n} dimensions each, "
          f"ranked by mean |r| to {args.rank_by}\n")

    for _, g in G.iterrows():
        pivots = [int(v) for v in str(g.pivots).split()]
        members = [int(v) for v in str(g.members).split()]
        others = [m for m in members if m not in pivots]

        if args.rank_by == "pivots":
            ref = pivots
        else:
            ref = members

        scored = []
        for d in others:
            r_to = np.array([C[d, p] for p in ref if p != d])
            scored.append((d, float(np.abs(r_to).mean()),
                           bool(np.all(r_to >= 0) or np.all(r_to <= 0))))
        scored.sort(key=lambda t: -t[1])

        room = max(0, args.top_n - len(pivots))
        keep = pivots + [d for d, _, _ in scored[:room]]
        dropped = len(members) - len(keep)
        ins, outs = contrast(sorted(keep))
        ins_before, outs_before = float(g.inside_abs_r), float(g.outside_abs_r)

        print(f"  pivots {' '.join(str(p) for p in pivots):<18} "
              f"{len(members):3d} -> {len(keep):2d}  (dropped {dropped:2d})   "
              f"contrast {float(g.contrast):.2f}x -> {ins/outs:.2f}x")

        rows.append({
            "pivots": g.pivots, "n_pivots": len(pivots),
            "size_before": len(members), "size_after": len(keep),
            "dropped": dropped,
            "inside_abs_r_before": round(ins_before, 4),
            "inside_abs_r_after": round(ins, 4),
            "outside_abs_r_after": round(outs, 4),
            "contrast_before": round(float(g.contrast), 3),
            "contrast_after": round(ins / outs, 3),
            "k_lo": g.k_lo, "k_hi": g.k_hi,
            "members": " ".join(str(m) for m in sorted(keep)),
        })
        for d, s, coh in [(p, np.nan, True) for p in pivots] + scored[:room]:
            longrows.append({"group_pivots": g.pivots, "dim": d,
                             "is_pivot": d in pivots,
                             "mean_abs_r_to_pivots": (None if np.isnan(s) else round(s, 4)),
                             "sign_coherent": coh})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    long_path = out.with_name(out.stem + "_members.csv")
    L = pd.DataFrame(longrows)
    L.to_csv(long_path, index=False)

    bad = L[(~L.is_pivot) & (~L.sign_coherent)]
    if len(bad):
        print(f"\n{len(bad)} kept dimension(s) are NOT sign-coherent with their "
              f"pivots (they correlate positively with some and negatively with "
              f"others). Check these before using them:")
        for _, b in bad.iterrows():
            print(f"    group [{b.group_pivots}]  dim{int(b.dim)}  "
                  f"mean |r| {b.mean_abs_r_to_pivots}")
    else:
        print("\nall kept dimensions are sign-coherent with their pivots.")

    print(f"\nsaved -> {out}")
    print(f"         {long_path}")


if __name__ == "__main__":
    main()
