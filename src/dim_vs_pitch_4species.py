"""
dim_vs_pitch_4species.py
========================
Plot chosen dimensions against measured pitch across all four species, using
ORIGINAL unmodified recording windows only. No shifting, no synthesis.

Why one band for everything. Pitch is measured after a band-pass, and the right
band differs per species: ravens call near 1500 Hz, Chipping Sparrows sing near
5500 Hz. Measuring each species with its own band would put four different
quantities on one axis. A single wide band (400-11000 Hz by default) treats every
species identically at the cost of letting a little more background into the raven
measurements. Comparability matters more here than per-species precision.

Reads the per-window clips written by extract_target_windows.py, so nothing else
on disk is touched or overwritten.

Usage
-----
    python src/dim_vs_pitch_4species.py --dims 223 380
    python src/dim_vs_pitch_4species.py --dims 223 380 --band 400 11000 --limit 400
"""

import argparse
import sys
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from measure_pitch import measure  # noqa: E402
from measure_features import trill_rate  # noqa: E402

SR = 32000

# folder -> (short label, colour). Each must hold windows.csv and clips/.
SOURCES = [
    ("embeddings/Corvus coronoides_Australian Raven", "Australian Raven", "#c0392b"),
    ("embeddings/Corvus mellori_Little Raven",        "Little Raven",     "#2471a3"),
    ("embeddings_pairA_clips/Spizella passerina_Chipping Sparrow",
                                                      "Chipping Sparrow", "#e67e22"),
    ("embeddings_pairA_clips/Junco hyemalis_Dark-eyed Junco",
                                                      "Dark-eyed Junco",  "#8e44ad"),
]


def load(folder, label, dims, band, limit, seed):
    f = Path(folder)
    W = pd.read_csv(f / "windows.csv")
    W = W[W["clip"].astype(str).str.len() > 0]
    if limit and len(W) > limit:
        W = W.sample(limit, random_state=seed)
    rows = []
    cache = {}
    for _, r in W.iterrows():
        p = f / r["clip"]
        if not p.exists():
            continue
        y, _ = librosa.load(p, sr=SR, mono=True)
        m = measure(y, SR, band)
        if not np.isfinite(m["pitch_q50_hz"]):
            continue
        # trill rate is measured on the UNFILTERED clip at 22050 Hz, which is what
        # measure_features.trill_rate was written and validated for. It is a
        # property of how notes are spaced in time, so the frequency band-pass
        # used for pitch is irrelevant to it and would only remove energy the
        # onset envelope needs.
        try:
            y22 = librosa.resample(y, orig_sr=SR, target_sr=22050)
            tr = trill_rate(y22, 22050)
        except Exception:
            tr = np.nan
        if r.emb_path not in cache:
            cache[r.emb_path] = np.load(f / r.emb_path)
        arr = cache[r.emb_path]
        j = int(r.emb_row)
        if j >= len(arr):
            continue
        rec = {"species": label, "recording": r.recording, "window": int(r.window),
               "q50": m["pitch_q50_hz"], "iqr": m["pitch_iqr_hz"],
               "trill_rate_hz": tr}
        for d in dims:
            rec[f"dim{d}"] = float(arr[j, d])
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Dimensions vs pitch, four species.")
    ap.add_argument("--dims", type=int, nargs="+", default=[223, 380])
    ap.add_argument("--band", type=float, nargs=2, default=[400, 11000],
                    metavar=("LOW", "HIGH"))
    ap.add_argument("--limit", type=int, default=400,
                    help="max windows per species (default 400); the Sparrow and "
                         "Junco sets are far larger than the ravens'.")
    ap.add_argument("--features", nargs="+", default=None,
                    help="one feature per --dim, e.g. 'q50 trill_rate_hz' to plot "
                         "dim223 against pitch and dim380 against trill rate. "
                         "Defaults to q50 for every dimension.")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to species whose label contains one of "
                         "these, e.g. --only Raven.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/dim_vs_pitch")
    args = ap.parse_args()

    LABEL = {"q50": "measured pitch q50 (Hz)",
             "log2_q50": "measured pitch, log2 Hz (1 unit = 1 octave)",
             "trill_rate_hz": "measured trill rate (Hz)",
             "iqr": "bandwidth, q75-q25 (Hz)"}
    feats = args.features or ["q50"] * len(args.dims)
    if len(feats) != len(args.dims):
        raise SystemExit(f"--features needs one entry per --dim "
                         f"({len(args.dims)} dims, {len(feats)} features)")

    sources = SOURCES
    if args.only:
        sources = [s for s in SOURCES
                   if any(t.lower() in s[1].lower() for t in args.only)]
        if not sources:
            raise SystemExit(f"--only {args.only} matched none of "
                             f"{[s[1] for s in SOURCES]}")
        print(f"restricted to: {[s[1] for s in sources]}")

    parts = []
    for folder, label, _ in sources:
        if not (Path(folder) / "windows.csv").exists():
            print(f"  SKIP {label}: no windows.csv under {folder}")
            continue
        d = load(folder, label, args.dims, tuple(args.band), args.limit, args.seed)
        print(f"  {label:<20} {len(d):5d} windows, "
              f"q50 median {d.q50.median():6.0f} Hz "
              f"(5-95%: {d.q50.quantile(.05):.0f}-{d.q50.quantile(.95):.0f})")
        parts.append(d)
    D = pd.concat(parts, ignore_index=True)
    # Log pitch, because the intervention manipulates SEMITONES (a log step) while
    # a linear-Hz correlation implicitly weights high-frequency variation more.
    # In Hz the Sparrow's range looks wider than the Australian Raven's; in
    # octaves the raven spans more than twice as much (19.9 vs 9.3 semitones).
    D["log2_q50"] = np.log2(D.q50.where(D.q50 > 0))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "windows_pitch_dims.csv", index=False)

    cols = {lab: c for _, lab, c in SOURCES}
    order = [lab for _, lab, _ in sources if lab in set(D.species)]

    fig, axes = plt.subplots(len(args.dims), 2, figsize=(15, 5.2 * len(args.dims)),
                             squeeze=False)
    print()
    for i, (dd, feat) in enumerate(zip(args.dims, feats)):
        col = f"dim{dd}"
        xlab = LABEL.get(feat, feat)
        a0, a1 = axes[i][0], axes[i][1]
        Dv = D[np.isfinite(D[feat])]          # trill rate is NaN on some windows
        for lab in order:
            g = Dv[Dv.species == lab]
            a0.scatter(g[feat], g[col], s=9, alpha=.28, color=cols[lab],
                       edgecolors="none")
        for lab in order:
            g = Dv[Dv.species == lab].sort_values(feat)
            if len(g) < 10:
                continue
            edges = np.percentile(g[feat], np.linspace(0, 100, 8))
            cx, mu = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                k = (g[feat] >= a) & (g[feat] < b)
                if k.sum() >= 8:
                    cx.append((a + b) / 2)
                    mu.append(g.loc[k, col].mean())
            r = np.corrcoef(g[feat], g[col])[0, 1]
            a0.plot(cx, mu, "o-", color=cols[lab], lw=2.6, ms=6, zorder=5,
                    label=f"{lab}  (r = {r:+.2f}, n = {len(g)})")
            print(f"  dim{dd} vs {feat}, {lab:<20} r = {r:+.2f}   "
                  f"mean activation {g[col].mean():.3f}")
        a0.set_xlabel(xlab)
        a0.set_ylabel(f"dim{dd} activation")
        a0.set_title(f"dim{dd} vs {feat}, PER SPECIES\n"
                     f"(original unmodified windows)", fontsize=11)
        a0.legend(fontsize=8.5)
        a0.grid(alpha=.25)

        # all species on one binned curve: is there a single tuning shape?
        # bin count and minimum both scale with the sample: a fixed minimum of 15
        # produced zero bins when --limit was small, and the panel then crashed.
        nbin = int(np.clip(len(Dv) // 12, 5, 14)) + 1
        minn = max(3, len(Dv) // 40)
        edges = np.percentile(Dv[feat], np.linspace(0, 100, nbin))
        cx, mu, se = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            k = (Dv[feat] >= a) & (Dv[feat] < b)
            if k.sum() >= minn:
                cx.append((a + b) / 2)
                mu.append(Dv.loc[k, col].mean())
                se.append(Dv.loc[k, col].std() / np.sqrt(k.sum()))
        if not mu:
            a1.text(.5, .5, "too few windows to bin", ha="center",
                    transform=a1.transAxes, fontsize=10, color="0.4")
            mu = [0.0]
        a1.errorbar(cx, mu, yerr=se, fmt="o-", color="black", lw=2.6, ms=6, capsize=3)
        for lab in order:
            q = Dv.loc[Dv.species == lab, feat]
            if len(q) < 5:
                continue
            a1.axvspan(q.quantile(.05), q.quantile(.95), color=cols[lab], alpha=.10)
            a1.text(q.median(), max(mu) * 1.02, lab.split()[-1], fontsize=7.5,
                    ha="center", color=cols[lab])
        a1.set_xlabel(xlab)
        a1.set_ylabel(f"dim{dd} activation")
        a1.set_title(f"dim{dd}: all {len(Dv)} windows POOLED\n"
                     f"(shaded bands = where each species sits)", fontsize=11)
        a1.grid(alpha=.25)
        print(f"  dim{dd} pooled over all four species: "
              f"r = {np.corrcoef(Dv[feat], Dv[col])[0, 1]:+.2f}\n")

    fig.suptitle("Each dimension against the feature it was claimed to encode, original unmodified "
                 "windows, four species", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out / "dim_vs_pitch_4species.png", dpi=150, bbox_inches="tight")
    print(f"saved -> {out}\\dim_vs_pitch_4species.png")
    print(f"         {out}\\windows_pitch_dims.csv  ({len(D)} rows)")


if __name__ == "__main__":
    main()
