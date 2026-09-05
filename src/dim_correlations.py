"""
dim_correlations.py
===================
Extract the relationship between every pair of embedding dimensions. No
clustering, no interpretation: just the raw numbers, saved in three forms so
later analysis can start from whichever is convenient.

A dimension is a COLUMN of X: dimension i is described by its value across every
window, X[:, i]. Two dimensions are "related" when those columns rise and fall
together, measured by Pearson correlation, the same formula used everywhere else
in this project (see acoustic_features.docx section 5.1).

Nothing about the acoustic features enters this calculation. The only input is
the embedding matrix, so the result would be identical on a dataset with no
measured features at all. That matters: any later finding of the form "this
group of dimensions tracks trill rate" is then a genuine discovery rather than a
consequence of how the groups were built.

Outputs (into --out-dir):
    corr_matrix.npy    1024 x 1024 float32, C[i, j] = r between dim i and dim j
    corr_matrix.csv    the same, with dim labels, for opening in Excel
    dim_pairs.csv      every unique pair as one row, sorted by |r| descending
    dim_summary.csv    per dimension: how connected it is to the rest
    corr_heatmap.png   overview of the whole matrix

Usage
-----
    python src/dim_correlations.py
    python src/dim_correlations.py --species "Chipping Sparrow"
    python src/dim_correlations.py --min-abs 0.3      # only save the strong pairs
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_split(data_dir):
    """Stack train and test back together; this is a descriptive analysis, not a fit."""
    d = Path(data_dir)
    X = np.vstack([np.load(d / s / "X.npy") for s in ["train", "test"]])
    y = np.concatenate([np.load(d / s / "y.npy", allow_pickle=True)
                        for s in ["train", "test"]]).astype(str)
    g = np.concatenate([np.load(d / s / "groups.npy", allow_pickle=True)
                        for s in ["train", "test"]]).astype(str)
    return X, y, g


def main():
    ap = argparse.ArgumentParser(description="All pairwise dimension correlations.")
    ap.add_argument("--data", default="datasets/window_dataset")
    ap.add_argument("--species", default=None,
                    help="restrict to one species (substring match on the label); "
                         "default is both Pair A species together.")
    ap.add_argument("--min-abs", type=float, default=0.0,
                    help="only write pairs with |r| at least this (default 0 = all "
                         "523,776 pairs).")
    ap.add_argument("--out-dir", default="results/dim_correlations")
    args = ap.parse_args()

    X, y, g = load_split(args.data)
    if args.species:
        k = pd.Series(y).str.contains(args.species, case=False).values
        if not k.any():
            raise SystemExit(f'no windows match "{args.species}"; labels are {set(y)}')
        X, y, g = X[k], y[k], g[k]

    n_win, n_dim = X.shape
    print(f"{n_win} windows x {n_dim} dimensions, "
          f"{len(np.unique(g))} recordings, {len(np.unique(y))} species")
    for lab in sorted(set(y)):
        print(f"    {lab.split('_(')[0]:<24} {(y == lab).sum():5d} windows")

    # dimensions that never vary cannot be correlated: corrcoef returns NaN for them
    sd = X.std(axis=0)
    dead = np.where(sd == 0)[0]
    if len(dead):
        print(f"\n{len(dead)} dimension(s) are constant and have no correlation: "
              f"{list(dead[:10])}{' ...' if len(dead) > 10 else ''}")

    # ---- the whole matrix in one call. rowvar=False -> variables are COLUMNS ----
    C = np.corrcoef(X, rowvar=False)
    C = np.nan_to_num(C, nan=0.0).astype(np.float32)
    np.fill_diagonal(C, 1.0)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = [f"dim{i}" for i in range(n_dim)]
    np.save(out / "corr_matrix.npy", C)
    pd.DataFrame(C, index=labels, columns=labels).to_csv(out / "corr_matrix.csv")

    # ---- long format: one row per unique pair (i < j), so nothing is duplicated ----
    iu = np.triu_indices(n_dim, k=1)
    r = C[iu]
    pairs = pd.DataFrame({"dim_a": iu[0].astype(np.int16),
                          "dim_b": iu[1].astype(np.int16),
                          "r": r, "abs_r": np.abs(r)})
    kept = pairs[pairs.abs_r >= args.min_abs].sort_values("abs_r", ascending=False)
    kept.to_csv(out / "dim_pairs.csv", index=False)

    # ---- per-dimension summary: how connected is each one? ----
    A = np.abs(C.copy())
    np.fill_diagonal(A, np.nan)
    summary = pd.DataFrame({
        "dim": np.arange(n_dim),
        "mean_abs_r": np.nanmean(A, axis=1),
        "max_abs_r": np.nanmax(A, axis=1),
        "closest_dim": np.nanargmax(A, axis=1),
        "n_partners_above_0.3": (A >= 0.3).sum(axis=1),
        "n_partners_above_0.5": (A >= 0.5).sum(axis=1),
        "activation_mean": X.mean(axis=0),
        "activation_sd": sd,
        "pct_windows_active": 100 * (X > 0).mean(axis=0),
    })
    coef_path = Path("results/probe/coefficients.csv")
    if coef_path.exists():
        w = pd.read_csv(coef_path).set_index("dim").weight
        summary["probe_coef"] = [float(w.get(i, 0.0)) for i in summary.dim]
    summary.to_csv(out / "dim_summary.csv", index=False)

    # ---- heatmap of the whole matrix ----
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    plt.colorbar(im, label="correlation")
    ax.set_xlabel("dimension"); ax.set_ylabel("dimension")
    ax.set_title(f"All {n_dim} x {n_dim} dimension correlations\n"
                 f"{n_win} windows"
                 + (f", {args.species}" if args.species else ", Sparrow + Junco"),
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(out / "corr_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ---- what the distribution looks like ----
    print(f"\n{len(r):,} unique pairs")
    print(f"  mean |r| : {np.abs(r).mean():.3f}")
    print(f"  {'|r| >= 0.3':>12}: {(np.abs(r) >= 0.3).sum():7,d} pairs "
          f"({100*(np.abs(r) >= 0.3).mean():5.2f}%)")
    print(f"  {'|r| >= 0.5':>12}: {(np.abs(r) >= 0.5).sum():7,d} pairs "
          f"({100*(np.abs(r) >= 0.5).mean():5.2f}%)")
    print(f"  {'|r| >= 0.7':>12}: {(np.abs(r) >= 0.7).sum():7,d} pairs "
          f"({100*(np.abs(r) >= 0.7).mean():5.2f}%)")
    print(f"  most negative pair: {r.min():+.3f}   most positive (off-diagonal): {r.max():+.3f}")

    print(f"\nstrongest 10 pairs:")
    for _, p in kept.head(10).iterrows():
        print(f"    dim{int(p.dim_a):<4d} <-> dim{int(p.dim_b):<4d}  r = {p.r:+.3f}")

    print(f"\nsaved -> {out}\\")
    for f in sorted(out.iterdir()):
        print(f"    {f.name:<20} {f.stat().st_size/1e6:7.2f} MB")


if __name__ == "__main__":
    main()
