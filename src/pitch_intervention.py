"""
pitch_intervention.py
=====================
Causal test: take real windows, shift ONLY their pitch, re-embed, and see which
dimensions follow.

Hypothesis under test. dim223 correlates with pitch at +0.44 pooled, +0.45 within
Australian Raven, +0.36 within Little Raven and +0.42 partial, so it looks like a
pitch dimension. If that is right, shifting a window's pitch UP must push dim223
UP, in every clip, at every step. The prediction is directional and is stated
before the run.

Design
------
Within-subject. Each window is shifted to several semitone levels and compared
against ITSELF, so recording conditions, distance, equipment and background are
identical across the comparison and cannot explain a difference. This is the
control that pooled correlations never had.

Dose-response, not before/after. A single pair moving the right way is weak
evidence; activation rising monotonically across five levels is not.

The 0-semitone level goes through the SAME code path as the others (librosa's
pitch_shift with n_steps=0), because on Pair A a nominally null edit moved dim380
by 0.9 through export effects alone. If the pipeline itself perturbs the
embedding, this level shows it.

Baseline. Pitch-shifting changes the audio, so many dimensions will move. A
dimension is only interesting if it moves MORE than an arbitrary dimension does,
so every score is reported against the distribution over all 1024.

Score
-----
For each dimension, the Pearson correlation between its activation and the
MEASURED q50, computed within each clip separately and then averaged. Measured,
not requested, because the shift is not exact. Within-clip, so between-clip
differences cannot contribute.

Usage
-----
    python src/pitch_intervention.py --n 20
    python src/pitch_intervention.py --n 30 --semitones -6 -3 0 3 6 --seed 1
"""

import _quiet_tf  # noqa: F401  -- sets TF env vars; must precede `import birdnet`

import argparse
import sys
from pathlib import Path

import birdnet
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from measure_pitch import measure  # noqa: E402
from measure_features import trill_rate  # noqa: E402

SR = 32000
# Default band suits the ravens (calls sit around 1500 Hz). It must be widened for
# high singers: a Chipping Sparrow sits near 6700 Hz and a 400-4000 Hz band-pass
# would remove the bird and measure the background. Override with --band.
BAND = [400, 4000]


def main():
    ap = argparse.ArgumentParser(description="Shift pitch, re-embed, see what follows.")
    ap.add_argument("--species", nargs="+",
                    default=["Corvus coronoides_Australian Raven",
                             "Corvus mellori_Little Raven"])
    ap.add_argument("--emb-dir", default="embeddings")
    ap.add_argument("--n", type=int, default=20,
                    help="windows to sample, split evenly across species.")
    ap.add_argument("--frac", type=float, default=None,
                    help="instead of --n, sample this FRACTION of each species' "
                         "windows (e.g. 0.10 for 10 percent). Keeps the natural "
                         "class imbalance rather than forcing an even split.")
    ap.add_argument("--top-dims", type=int, default=10,
                    help="how many dims from --feature-csv to watch (default 10).")
    ap.add_argument("--semitones", type=float, nargs="+", default=[-6, -3, 0, 3, 6])
    ap.add_argument("--mode", choices=["pitch", "tempo"], default="pitch",
                    help="pitch: librosa.effects.pitch_shift, moves frequency and "
                         "leaves timing alone. tempo: librosa.effects.time_stretch, "
                         "moves note spacing (so trill rate) and leaves pitch alone. "
                         "The two are complements and together give a 2x2 causal test.")
    ap.add_argument("--rates", type=float, nargs="+",
                    default=[0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0],
                    help="tempo mode only: playback rate factors. >1 speeds up, so "
                         "the trill rate rises.")
    ap.add_argument("--target", default=None,
                    help="feature to correlate against; defaults to q50 in pitch "
                         "mode and trill_rate_hz in tempo mode.")
    ap.add_argument("--dims", type=int, nargs="*", default=None,
                    help="dimensions to highlight (default: top 5 for pitch_q50).")
    ap.add_argument("--feature-csv",
                    default="results/dim_feature_table/ravens/by_feature/pitch_q50_hz.csv")
    ap.add_argument("--coef", default="results/probe/ravens/coefficients.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--band", type=float, nargs=2, default=BAND,
                    metavar=("LOW","HIGH"),
                    help="band-pass in Hz before measuring pitch. The default "
                         "suits the ravens; use something like 1000 11000 for "
                         "Sparrow/Junco.")
    ap.add_argument("--out-dir", default="results/pitch_intervention")
    ap.add_argument("--save-audio", action="store_true",
                    help="write every shifted clip as a .wav, grouped per clip, "
                         "so the stimuli can actually be listened to.")
    args = ap.parse_args()

    LEVELS = args.semitones if args.mode == "pitch" else args.rates
    TARGET = args.target or ("q50" if args.mode == "pitch" else "trill_rate_hz")
    UNIT = "semitones" if args.mode == "pitch" else "rate factor"

    T = pd.read_csv(args.feature_csv)
    watch = args.dims or [int(v) for v in T.dim.head(args.top_dims)]
    pred = {int(r.dim): float(r.pooled_r) for _, r in T.iterrows()}
    probe_top = [int(v) for v in
                 pd.read_csv(args.coef).sort_values("abs_weight",
                                                    ascending=False).dim.head(5)]
    print(f"MODE: {args.mode}   levels: {LEVELS}   scored against: {TARGET}\n")
    print("PREDICTION, stated before the run:")
    for dd in watch:
        s = "UP" if pred.get(dd, 0) > 0 else "DOWN"
        print(f"  dim{dd:<5d} correlates {pred.get(dd, 0):+.2f} with q50 in real audio, "
              f"so raising {TARGET} should push it {s}")
    print(f"  probe's top dims for comparison: {probe_top}\n")

    # ---------------- sample windows, evenly across species ----------------
    rng = np.random.default_rng(args.seed)
    picks = []
    per = max(1, args.n // len(args.species))
    for sp in args.species:
        folder = Path(args.emb_dir) / sp
        W = pd.read_csv(folder / "windows.csv")
        # W["clip"], not W.clip: .clip is a DataFrame METHOD and shadows the column
        W = W[W["clip"].astype(str).str.len() > 0]
        k = (max(1, int(round(args.frac * len(W)))) if args.frac
             else min(per, len(W)))
        take = W.sample(min(k, len(W)), random_state=int(rng.integers(1e6)))
        for _, r in take.iterrows():
            picks.append((sp, folder / r["clip"], r.recording, int(r.window)))
    print(f"sampled {len(picks)} windows "
          + ", ".join(f"{sp.split('_')[-1]} {sum(1 for p in picks if p[0]==sp)}"
                      for sp in args.species))

    # ---------------- shift, measure, embed ----------------
    audio_dir = Path(args.out_dir) / "audio"
    if args.save_audio:
        audio_dir.mkdir(parents=True, exist_ok=True)

    model = birdnet.load("acoustic", "2.4", "tf")
    rows, embs = [], []
    with model.encode_session(n_workers=1) as session:
        for i, (sp, path, rec, win) in enumerate(picks, 1):
            y0, _ = librosa.load(path, sr=SR, mono=True)
            for st in LEVELS:
                if args.mode == "pitch":
                    # n_steps=0 still goes through pitch_shift, so the null level
                    # exercises the same code path as the others
                    ys = librosa.effects.pitch_shift(y=y0, sr=SR, n_steps=float(st))
                else:
                    # time_stretch changes how fast the notes come without moving
                    # their frequency. It also changes DURATION, so the result is
                    # trimmed or padded back to the original length: BirdNET reads a
                    # fixed 3-second window, and a shorter clip would otherwise be
                    # compared against a longer one.
                    ys = librosa.effects.time_stretch(y=y0, rate=float(st))
                    if ys.size > y0.size:
                        ys = ys[:y0.size]
                    elif ys.size < y0.size:
                        ys = np.pad(ys, (0, y0.size - ys.size))
                m = measure(ys, SR, tuple(args.band))
                try:
                    m["trill_rate_hz"] = trill_rate(
                        librosa.resample(ys, orig_sr=SR, target_sr=22050), 22050)
                except Exception:
                    m["trill_rate_hz"] = np.nan
                e = np.asarray(session.run_arrays((ys, SR)).embeddings)
                if e.ndim == 3:
                    e = e[0]
                embs.append(e[0])
                wav = ""
                if args.save_audio:
                    # one subfolder per clip so the five levels sit together and
                    # can be listened to in order. Some clips turn out to be near
                    # silent, and hearing them is the fastest way to spot it.
                    sub = audio_dir / f"clip{i:03d}_{sp.split('_')[-1].replace(' ', '')}"
                    sub.mkdir(exist_ok=True)
                    name = f"{st:+03.0f}st_q50-{m['pitch_q50_hz']:.0f}Hz.wav"
                    peak = np.abs(ys).max()
                    sf.write(sub / name,
                             (ys / peak * 0.95 if peak > 0 else ys).astype(np.float32),
                             SR, subtype="PCM_16")
                    wav = f"audio/{sub.name}/{name}"
                rows.append({"clip_id": i, "species": sp, "recording": rec,
                             "window": win, "semitones": float(st),
                             "level": float(st), "mode": args.mode,
                             "q50": m["pitch_q50_hz"], "iqr": m["pitch_iqr_hz"],
                             "trill_rate_hz": m.get("trill_rate_hz", np.nan),
                             "wav": wav})
            if i % 5 == 0 or i == len(picks):
                print(f"  {i}/{len(picks)} clips embedded")

    D = pd.DataFrame(rows)
    E = np.vstack(embs)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # did the manipulation work?
    print(f"\nmanipulation check (measured q50 by requested shift):")
    for st in args.semitones:
        k = D.semitones == st
        print(f"  {st:+5.0f} st  median q50 {D.loc[k, 'q50'].median():6.0f} Hz   "
              f"median IQR {D.loc[k, 'iqr'].median():5.0f} Hz")

    # ---------------- within-clip correlation, per dimension ----------------
    # Computed three ways: pooled over every clip, and separately within each
    # species. A dimension that only responds in one species is not a general
    # pitch dimension, which is exactly how dim380 failed on Pair A.
    n_dim = E.shape[1]
    short = {sp: sp.split("_")[-1] for sp in args.species}
    groups = {"pooled": D.clip_id.unique()}
    for sp in args.species:
        groups[short[sp]] = D.loc[D.species == sp, "clip_id"].unique()

    def score(dd, clip_ids):
        rs = []
        for cid in clip_ids:
            idx = D.index[D.clip_id == cid].to_numpy()
            v, q = E[idx, dd], D.loc[idx, TARGET].to_numpy()
            if v.std() > 1e-9 and q.std() > 1e-9:
                rs.append(np.corrcoef(q, v)[0, 1])
        return float(np.nanmean(rs)) if rs else np.nan

    cols = {g: np.array([score(dd, ids) for dd in range(n_dim)])
            for g, ids in groups.items()}
    S = pd.DataFrame({"dim": np.arange(n_dim)})
    for g, v in cols.items():
        S[f"r_{g}"] = v
    S["within_clip_r"] = S.r_pooled          # kept for backward compatibility
    S["abs_r"] = S.r_pooled.abs()
    S["rank"] = S.abs_r.rank(ascending=False).astype(int)
    S.sort_values("abs_r", ascending=False).to_csv(out / "dim_response.csv", index=False)
    for g, ids in groups.items():
        print(f"  {g:<20} {len(ids):3d} clips")

    print(f"\nbaseline over all {n_dim} dims: mean |r| = {S.abs_r.mean():.2f}, "
          f"90th pct = {S.abs_r.quantile(0.9):.2f}, max = {S.abs_r.max():.2f}")
    gnames = list(groups)
    print(f"\n{'dim':>6} " + " ".join(f"{g[:14]:>14}" for g in gnames) +
          f" {'rank':>6} {'predicted':>10}  verdict")
    for dd in watch:
        r = float(S.loc[dd, "r_pooled"])
        rk = int(S.loc[dd, "rank"])
        p = pred.get(dd, np.nan)
        per = [float(S.loc[dd, f"r_{g}"]) for g in gnames]
        both = all(np.sign(x) == np.sign(p) for x in per[1:] if np.isfinite(x))
        ok = ("CONFIRMS" if (np.sign(r) == np.sign(p) and abs(r) >= 0.5 and both)
              else "one species only" if (np.sign(r) == np.sign(p) and not both)
              else "weak" if np.sign(r) == np.sign(p) else "CONTRADICTS")
        print(f"  {dd:5d} " + " ".join(f"{x:+14.2f}" for x in per) +
              f" {rk:6d} {p:+10.2f}  {ok}")
    print(f"\nprobe's top dims, for comparison:")
    for dd in probe_top:
        print(f"  {dd:5d} {float(S.loc[dd,'within_clip_r']):+14.2f} "
              f"{int(S.loc[dd,'rank']):10d}")

    # ---------------- plot ----------------
    fig, ax = plt.subplots(1, 4, figsize=(23, 5.4))
    cols10 = plt.cm.tab10(np.linspace(0, 1, max(len(watch), 10)))

    # 1. dose-response, pooled over every clip
    for dd, c in zip(watch, cols10):
        mu = [E[(D.level == st).to_numpy(), dd].mean() for st in LEVELS]
        se = [E[(D.level == st).to_numpy(), dd].std() /
              np.sqrt(max(1, (D.level == st).sum())) for st in LEVELS]
        ax[0].errorbar(LEVELS, mu, yerr=se, fmt="o-", color=c, lw=1.8, ms=5,
                       capsize=2, label=f"dim{dd} ({S.loc[dd,'r_pooled']:+.2f})")
    ax[0].set_xlabel(f"{args.mode} change ({UNIT})"); ax[0].set_ylabel("mean activation")
    ax[0].set_title(f"Top {len(watch)} q50 dims: dose-response, POOLED\n"
                    "(each clip is its own control)", fontsize=10.5)
    ax[0].legend(fontsize=7, ncol=2); ax[0].grid(alpha=.25)

    # 2. the same dims, split by species
    w = 0.8 / len(gnames)
    xs = np.arange(len(watch))
    bar_cols = {"pooled": "0.45"}
    for i, sp in enumerate(args.species):
        bar_cols[short[sp]] = ["#c0392b", "#2471a3"][i % 2]
    for i, g in enumerate(gnames):
        ax[1].bar(xs + (i - (len(gnames) - 1) / 2) * w,
                  [S.loc[dd, f"r_{g}"] for dd in watch], w,
                  color=bar_cols.get(g, "0.6"), label=f"{g} ({len(groups[g])} clips)")
    ax[1].axhline(0, color="k", lw=1)
    ax[1].axhspan(-0.5, 0.5, color="0.85", alpha=.5, zorder=0)
    ax[1].set_xticks(xs); ax[1].set_xticklabels([f"dim{d}" for d in watch],
                                                rotation=45, fontsize=8)
    ax[1].set_ylabel(f"within-clip r with measured {TARGET}")
    ax[1].set_title("Same dims, split by species\n"
                    "(grey band = |r| < 0.5, i.e. unconvincing)", fontsize=10.5)
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.25, axis="y")

    # 3. the probe's top dims, for contrast
    for dd, c in zip(probe_top, plt.cm.tab20(np.linspace(0, 1, len(probe_top)))):
        mu = [E[(D.level == st).to_numpy(), dd].mean() for st in LEVELS]
        ax[2].plot(LEVELS, mu, "s--", color=c, lw=1.6, ms=4,
                   label=f"dim{dd} ({S.loc[dd,'r_pooled']:+.2f})")
    ax[2].set_xlabel(f"{args.mode} change ({UNIT})"); ax[2].set_ylabel("mean activation")
    ax[2].set_title("The probe's top dims, for contrast\n"
                    "(these separate the species)", fontsize=10.5)
    ax[2].legend(fontsize=7.5); ax[2].grid(alpha=.25)

    # 4. is the watched set special at all?
    ax[3].hist(S.r_pooled.dropna(), bins=50, color="0.75", edgecolor="0.5")
    for dd, c in zip(watch, cols10):
        ax[3].axvline(S.loc[dd, "r_pooled"], color=c, lw=1.6)
    ax[3].set_xlabel("within-clip r with measured q50 (pooled)")
    ax[3].set_ylabel("dimensions")
    ax[3].set_title(f"All {n_dim} dimensions\n"
                    f"(coloured lines = the {len(watch)} watched)", fontsize=10.5)
    ax[3].grid(alpha=.25)

    fig.suptitle(f"Pitch intervention: {len(picks)} real windows shifted to "
                 f"{args.semitones} semitones, re-embedded", fontsize=12.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out / "pitch_intervention.png", dpi=150, bbox_inches="tight")

    D.to_csv(out / "clips.csv", index=False)
    np.save(out / "embeddings.npy", E.astype(np.float32))
    print(f"\nsaved -> {out}\\  (dim_response.csv, clips.csv, embeddings.npy, "
          f"pitch_intervention.png)")


if __name__ == "__main__":
    main()
