"""
extract_target_windows.py
=========================
Keep only the 3-second windows that BirdNET actually attributes to the target
species, and save each one as BOTH an audio clip and an embedding.

Why filter at all: a xeno-canto recording is rarely three minutes of one bird. It
is mostly background, wind, traffic and other species, with the target calling in
some of it. Training or correlating on every window would mean labelling silence
as "Australian Raven". BirdNET's own per-window prediction is the cheapest honest
filter: keep a window only where BirdNET names the target species above --thresh.

Order matters and is the point of this script: read the PREDICTIONS first, decide
which windows survive, and only then pull the embeddings and audio for those
windows. Embedding everything and filtering afterwards wastes time and makes it
easy to lose track of which row came from where.

The two ravens are a hard pair for BirdNET and it confuses them in both
directions, so the filter is doing real work here. On the recordings in this
project it labels 82 windows of Little Raven audio as Australian Raven, and 36
windows of Australian Raven audio as Little Raven. Those windows are dropped by
this script, because it keeps only the label matching the folder's own species.

Outputs (into --out-dir/<species label>/):
    <recording>_emb.npy      (n_kept, 1024) embeddings for the kept windows only
    index.csv                one row per recording: file, n_segments, n_kept, paths
    windows.csv              one row per kept WINDOW: recording, window index,
                             start/end seconds, BirdNET confidence, clip path
    clips/<recording>_w<NN>_<conf>.wav    the audio of each kept window

Usage
-----
    python src/extract_target_windows.py \
        --audio "data/audio/Australian_Raven" \
        --predictions "outputs/Australian_Raven/Australian_Raven_predictions.csv" \
        --species "Corvus coronoides_Australian Raven"

    # skip writing audio clips (embeddings only)
    python src/extract_target_windows.py ... --no-clips
"""

import _quiet_tf  # noqa: F401  -- sets TF env vars; must precede `import birdnet`

import argparse
import re
from pathlib import Path

import birdnet
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

SEG_SEC = 3.0
CLIP_SR = 32000          # BirdNET's own rate; clips stay faithful to what it heard


def to_seconds(v):
    """BirdNET writes start_time as 'HH:MM:SS.ss'; older runs wrote plain floats."""
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if re.fullmatch(r"[0-9.]+", s):
        return float(s)
    parts = [float(p) for p in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def main():
    ap = argparse.ArgumentParser(
        description="Extract the windows BirdNET assigns to one species.")
    ap.add_argument("--audio", required=True, help="folder of that species' recordings.")
    ap.add_argument("--predictions", required=True, help="BirdNET predictions CSV.")
    ap.add_argument("--species", required=True,
                    help='exact label to keep, e.g. "Corvus mellori_Little Raven".')
    ap.add_argument("--thresh", type=float, default=0.2,
                    help="minimum BirdNET confidence (default 0.2, matching the "
                         "Pair A window dataset).")
    ap.add_argument("--out-dir", default="embeddings")
    ap.add_argument("--no-clips", action="store_true", help="skip writing audio.")
    args = ap.parse_args()

    # ---------------- 1. predictions first ----------------
    P = pd.read_csv(args.predictions)
    need = {"input", "start_time", "end_time", "species_name", "confidence"}
    if not need.issubset(P.columns):
        raise SystemExit(f"predictions CSV missing columns: {need - set(P.columns)}")

    hit = P[P.species_name == args.species].copy()
    if hit.empty:
        opts = P.species_name.value_counts().head(5)
        raise SystemExit(f'no rows for "{args.species}". Most common labels:\n{opts}')
    hit["start_s"] = hit.start_time.map(to_seconds)
    hit["end_s"] = hit.end_time.map(to_seconds)
    hit["stem"] = hit.input.map(lambda p: Path(str(p)).stem)
    hit["window"] = (hit.start_s / SEG_SEC).round().astype(int)
    kept = hit[hit.confidence >= args.thresh]

    print(f"predictions : {len(P)} rows, {P.input.nunique()} recordings")
    print(f'target      : "{args.species}"')
    print(f"  rows naming the target      : {len(hit)}")
    print(f"  passing confidence >= {args.thresh:<5}: {len(kept)}  "
          f"({kept.stem.nunique()} recordings)")
    other = P[(P.species_name != args.species) & (P.confidence >= args.thresh)]
    if len(other):
        top = other.species_name.value_counts().head(3)
        print(f"  dropped, other species above threshold: {len(other)} rows")
        for sp, n in top.items():
            print(f"      {n:4d}  {sp}")
    if kept.empty:
        raise SystemExit("nothing passed the threshold; lower --thresh")

    # keep the best confidence per (recording, window) in case of duplicates
    kept = (kept.sort_values("confidence", ascending=False)
                .drop_duplicates(["stem", "window"])
                .sort_values(["stem", "window"]))

    audio = Path(args.audio)
    by_stem = {p.stem: p for p in audio.rglob("*.wav")}
    missing = sorted(set(kept.stem) - set(by_stem))
    if missing:
        print(f"\n  WARNING: {len(missing)} recording(s) named in the predictions "
              f"have no .wav under {audio}: {missing[:3]}")

    out = Path(args.out_dir) / args.species
    out.mkdir(parents=True, exist_ok=True)
    clip_dir = out / "clips"
    if not args.no_clips:
        clip_dir.mkdir(exist_ok=True)

    # ---------------- 2. embeddings for the surviving windows only ----------------
    model = birdnet.load("acoustic", "2.4", "tf")
    idx_rows, win_rows = [], []
    print(f"\nembedding {kept.stem.nunique()} recording(s)\n")

    with model.encode_session(n_workers=1) as session:
        for n, (stem, grp) in enumerate(kept.groupby("stem"), 1):
            f = by_stem.get(stem)
            if f is None:
                continue
            try:
                emb = np.asarray(session.run(str(f)).embeddings)
            except Exception as e:
                print(f"  [{n}] {stem[:44]:44s} ENCODE FAILED: {e}")
                continue
            if emb.ndim == 3:
                emb = emb[0]

            wanted = grp[grp.window < emb.shape[0]]
            dropped = len(grp) - len(wanted)
            if wanted.empty:
                print(f"  [{n}] {stem[:44]:44s} no valid window index; skipped")
                continue

            sel = wanted.window.to_numpy()
            sub = emb[sel]
            emb_path = out / f"{stem}_emb.npy"
            np.save(emb_path, sub.astype(np.float32))

            # Write clips, remembering which ones actually got written. A final
            # window can start close to the end of the file and leave under half a
            # window of audio; BirdNET pads internally so its embedding is still
            # valid, but there is not enough audio to be worth saving. The CSV must
            # not then claim a clip that does not exist.
            written = {}
            if not args.no_clips:
                y, sr = librosa.load(str(f), sr=CLIP_SR, mono=True)
                for _, r in wanted.iterrows():
                    a = int(r.window * SEG_SEC * sr)
                    b = min(a + int(SEG_SEC * sr), y.size)
                    clip = y[a:b]
                    if clip.size < int(0.5 * SEG_SEC * sr):
                        continue
                    if clip.size < int(SEG_SEC * sr):        # pad the final short window
                        clip = np.pad(clip, (0, int(SEG_SEC * sr) - clip.size))
                    name = f"{stem}_w{int(r.window):03d}_c{r.confidence:.2f}.wav"
                    sf.write(clip_dir / name, clip.astype(np.float32), sr,
                             subtype="PCM_16")
                    written[int(r.window)] = f"clips/{name}"

            for j, (_, r) in enumerate(wanted.iterrows()):
                w = int(r.window)
                win_rows.append({
                    "recording": stem, "window": w,
                    "start_sec": r.window * SEG_SEC,
                    "end_sec": r.window * SEG_SEC + SEG_SEC,
                    "confidence": float(r.confidence),
                    "emb_row": j, "emb_path": emb_path.name,
                    "clip": written.get(w, ""),
                    "clip_note": ("" if args.no_clips or w in written
                                  else "under half a window of audio left; "
                                       "embedding kept, clip not written"),
                    "source_path": str(f)})
            idx_rows.append({"file": f.name, "n_segments": int(emb.shape[0]),
                             "n_kept": int(len(wanted)), "emb_dim": int(emb.shape[1]),
                             "emb_path": emb_path.name, "source_path": str(f)})
            note = f"  ({dropped} window index past end of audio)" if dropped else ""
            print(f"  [{n}] {stem[:44]:44s} {emb.shape[0]:3d} windows, "
                  f"{len(wanted):3d} kept{note}")

    W = pd.DataFrame(win_rows)
    pd.DataFrame(idx_rows).to_csv(out / "index.csv", index=False)
    W.to_csv(out / "windows.csv", index=False)

    print(f"\nkept {len(W)} windows from {W.recording.nunique()} recording(s)")
    print(f"  confidence: median {W.confidence.median():.2f}, "
          f"range {W.confidence.min():.2f} to {W.confidence.max():.2f}")
    print(f"  total audio kept: {len(W)*SEG_SEC/60:.1f} minutes")
    print(f"\nsaved -> {out}\\")
    print(f"    {len(idx_rows)} *_emb.npy   (only the kept windows, in windows.csv order)")
    print(f"    index.csv, windows.csv" + ("" if args.no_clips else f", clips/ ({len(W)} wav)"))


if __name__ == "__main__":
    main()
