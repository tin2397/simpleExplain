"""
extract_dim_clips.py
====================
For a chosen embedding dimension, pull the REAL 3-second audio clips of the
windows that most and least activate it, so an expert can listen to what that
dimension responds to.

You cannot invert a BirdNET embedding back to audio, so instead of synthesising
a sound this finds the windows with the highest and lowest values of the
dimension and cuts those exact 3-second slices from the original recordings.
Ranking uses the raw embedding value X[:, dim].

Needs win_index.npy in the dataset (window index within its recording), which
build_window_dataset.py writes. A window's clip is at
    [win_index * 3, win_index * 3 + 3] seconds  of its recording.
    e.g win_index=0 -> [0, 3] seconds, win_index=1 -> [3, 6] seconds, etc.

Usage
-----
    python src/extract_dim_clips.py --dim 731
    python src/extract_dim_clips.py --dim 731 --n 8 --split test --audio-dir data/audio
"""

import argparse
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

SEG_SEC = 3.0
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def audio_index(audio_root: Path) -> dict:
    """Map recording stem -> audio file path (first match wins)."""
    idx = {}
    for p in audio_root.rglob("*"):
        if p.suffix.lower() in AUDIO_EXTS:
            idx.setdefault(p.stem, p)
    return idx


def save_clip(audio_path: Path, win_index: int, out_path: Path) -> bool:
    """Cut the [win_index*3, +3] second slice and write it as a WAV clip."""
    y, sr = librosa.load(str(audio_path), sr=None, mono=True)
    start = int(round(win_index * SEG_SEC * sr))
    end = start + int(round(SEG_SEC * sr))
    clip = y[start:end]
    if len(clip) == 0:
        return False
    sf.write(str(out_path), clip, sr, subtype="PCM_16")
    return True


def main():
    ap = argparse.ArgumentParser(description="Extract audio clips for one dimension.")
    ap.add_argument("--dim", type=int, required=True, help="embedding dimension 0..1023.")
    ap.add_argument("--data", default="datasets/window_dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--audio-dir", default="data/audio")
    ap.add_argument("--n", type=int, default=3, help="clips per side (high and low).")
    ap.add_argument("--out-dir", default=None,
                    help="default results/clips/dim<D>/ (high/ and low/).")
    args = ap.parse_args()

    d = Path(args.data) / args.split
    if not (d / "win_index.npy").exists():
        raise SystemExit("win_index.npy missing; rebuild with build_window_dataset.py")
    X = np.load(d / "X.npy")                      # raw embeddings (n, 1024)
    g = np.load(d / "groups.npy").astype(str)
    y = np.load(d / "y.npy").astype(str)
    wi = np.load(d / "win_index.npy")

    if not (0 <= args.dim < X.shape[1]):
        raise SystemExit(f"--dim must be 0..{X.shape[1] - 1} (got {args.dim})")

    vals = X[:, args.dim]
    order = np.argsort(vals)                      # ascending
    picks = {"high": order[::-1][:args.n], "low": order[:args.n]}

    out = Path(args.out_dir) if args.out_dir else Path("results/clips") / f"dim{args.dim}"
    idx = audio_index(Path(args.audio_dir))
    print(f"dim {args.dim} over {len(vals)} {args.split} windows "
          f"(range {vals.min():+.2f} .. {vals.max():+.2f})")

    for label, rows in picks.items():
        folder = out / label
        folder.mkdir(parents=True, exist_ok=True)
        print(f"\n{label} dim{args.dim}:")
        for rank, row in enumerate(rows, 1):
            rec, wv, val = g[row], int(wi[row]), float(vals[row])
            sp = y[row].split("_(")[0]
            audio = idx.get(rec)
            if audio is None:
                print(f"  [{rank}] no audio found for {rec}")
                continue
            name = f"{label}_{rank:02d}_val{val:+.2f}_t{wv * int(SEG_SEC)}s_{rec[:40]}.wav"
            ok = save_clip(audio, wv, folder / name)
            print(f"  [{rank}] dim={val:+.3f}  {sp:16s}  t={wv * int(SEG_SEC):>3d}s  {rec}"
                  + ("" if ok else "   (empty clip, skipped)"))

    print(f"\nsaved clips -> {out}\\   (high/, low/)")


if __name__ == "__main__":
    main()
