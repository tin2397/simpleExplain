"""
build_species_windows.py
========================
For one species folder: embed every 3-second window, keep the windows BirdNET
actually recognises as that species, measure the acoustic features, and write a
single per-window table.

This is the single-species version of build_window_dataset.py. That script builds
a train/test split for a two-class probe; this one just produces the measurements,
so a new species can be checked against findings made on Pair A without retraining
anything.

The confidence filter matters. A recording is 3 minutes of forest with the bird
singing in some of it, so most windows contain wind, distant traffic, or another
species entirely. Keeping only windows where BirdNET's own per-window prediction
names the target species above --thresh is the same rule used to build the Pair A
dataset (threshold 0.2), so the numbers stay comparable.

Usage
-----
    python src/build_species_windows.py \
        --input "data/audio/Worm-eating Warbler_(Helmitheros_vermivorum)" \
        --common "Worm-eating Warbler" \
        --out results/species_windows/worm_eating_warbler.csv
"""

import _quiet_tf  # noqa: F401  -- sets TF env vars; must precede `import birdnet`

import argparse
from pathlib import Path

import birdnet
import librosa
import numpy as np
import pandas as pd

from measure_features import FEATURES, window_features

SEG_SEC = 3.0
LOAD_SR = 22050          # for feature measurement; BirdNET resamples internally


def main():
    ap = argparse.ArgumentParser(description="Per-window embeddings + features for one species.")
    ap.add_argument("--input", required=True, help="folder of audio for ONE species.")
    ap.add_argument("--common", required=True,
                    help='common name as BirdNET reports it, e.g. "Worm-eating Warbler".')
    ap.add_argument("--thresh", type=float, default=0.2,
                    help="keep windows where BirdNET's confidence for --common is at least this "
                         "(default 0.2, matching the Pair A dataset).")
    ap.add_argument("--out", required=True, help="output CSV path.")
    ap.add_argument("--emb-out", default=None,
                    help="optional .npy path for the kept windows' 1024-d embeddings.")
    args = ap.parse_args()

    root = Path(args.input)
    files = sorted(p for p in root.rglob("*.wav"))
    if not files:
        raise SystemExit(f"no .wav under {root} (run convert_to_wav.py first)")
    print(f"{len(files)} recording(s) under {root}\n")

    model = birdnet.load("acoustic", "2.4", "tf")
    rows, embs = [], []

    with model.encode_session(n_workers=1) as session:
        for n, f in enumerate(files, 1):
            # ---- per-window confidence for the target species ----
            try:
                # AcousticFilePredictionResult is not a DataFrame; ask for one
                preds = model.predict(str(f)).to_dataframe()
            except Exception as e:
                print(f"  [{n}/{len(files)}] {f.name[:44]:44s} PREDICT FAILED: {e}")
                continue
            conf = {}
            for _, r in preds.iterrows():
                if args.common.lower() in str(r["species_name"]).lower():
                    w = int(round(float(r["start_time"]) / SEG_SEC))
                    conf[w] = max(conf.get(w, 0.0), float(r["confidence"]))

            # ---- embeddings for the whole file ----
            try:
                emb = np.asarray(session.run(str(f)).embeddings)
            except Exception as e:
                print(f"  [{n}/{len(files)}] {f.name[:44]:44s} ENCODE FAILED: {e}")
                continue
            if emb.ndim == 3:
                emb = emb[0]

            y, sr = librosa.load(str(f), sr=LOAD_SR, mono=True)
            kept = 0
            for w in range(emb.shape[0]):
                c = conf.get(w, 0.0)
                if c < args.thresh:
                    continue
                a, b = int(w * SEG_SEC * sr), int((w + 1) * SEG_SEC * sr)
                clip = y[a:b]
                if clip.size < int(0.5 * SEG_SEC * sr):
                    continue
                feats = dict(zip(FEATURES, window_features(clip, sr)))
                rows.append({"recording": f.stem, "window": w,
                             "start_sec": w * SEG_SEC, "confidence": c, **feats})
                embs.append(emb[w])
                kept += 1
            print(f"  [{n}/{len(files)}] {f.name[:44]:44s} {emb.shape[0]:3d} windows, "
                  f"{kept:3d} kept")

    if not rows:
        raise SystemExit(f"no window passed the {args.thresh} confidence filter for "
                         f'"{args.common}" -- is BirdNET recognising this species?')

    df = pd.DataFrame(rows)
    E = np.vstack(embs)
    for i in range(E.shape[1]):
        df[f"dim{i}"] = E[:, i]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    if args.emb_out:
        np.save(args.emb_out, E)

    n_trill = int(np.isfinite(df["trill_rate_hz"]).sum())
    print(f"\nkept {len(df)} windows from {df.recording.nunique()} recording(s)")
    print(f"  confidence: median {df.confidence.median():.2f}, "
          f"range {df.confidence.min():.2f} to {df.confidence.max():.2f}")
    print(f"  trill rate measurable in {n_trill}/{len(df)} windows")
    if n_trill:
        t = df.loc[np.isfinite(df["trill_rate_hz"]), "trill_rate_hz"]
        print(f"  trill rate: median {t.median():.1f} Hz, "
              f"5th-95th pct {t.quantile(.05):.1f} to {t.quantile(.95):.1f} Hz")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
