"""
extract_embeddings.py
=====================
Phase 0 of Path 2: extract BirdNET v2.4 *acoustic* embeddings from recordings.

Why this exists
---------------
In Path 2 we stop training our own spectrogram CNN and instead treat BirdNET's
learned embedding space as the object of study. BirdNET slices audio into
fixed 3-second windows and produces one 1024-dimensional embedding per window.

So for a single file the embedding tensor has shape:

    (n_inputs, n_segments, 1024)

  - n_inputs   : number of files passed in one call (1 when we do one file)
  - n_segments : number of 3-second windows in the file
  - 1024       : the embedding dimensionality (BirdNET v2.4 acoustic)

That per-window axis is the whole point: acoustic (fast-timescale) contrasts
should be decodable from a *single* window, while arrangement (slow-timescale)
contrasts only emerge when you look across the *sequence* of windows.

Usage
-----
    # one file
    python src/extract_embeddings.py --input "data/audio/XC727826.mp3"

    # a whole folder (all audio files inside, recursively)
    python src/extract_embeddings.py --input data/audio --out embeddings

Each input file <name>.<ext> produces:
    embeddings/<name>_emb.npy      -> float array of shape (n_segments, 1024)
and a single index file:
    embeddings/index.csv           -> one row per file (n_segments, emb_dim, path)
"""

import _quiet_tf  # noqa: F401  -- sets TF env vars; must precede `import birdnet`

import argparse
import csv
from pathlib import Path

import numpy as np
import librosa
import birdnet

# Audio containers librosa can read (via soundfile/audioread). MP3 works out of
# the box with the libsndfile that ships in soundfile >= 0.13.
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def load_model():
    """Load the BirdNET v2.4 acoustic model (TFLite backend, CPU-friendly)."""
    # ("acoustic", "2.4", "tf") -> the standard embedding model practitioners use.
    return birdnet.load("acoustic", "2.4", "tf")


def collect_audio_files(input_path: Path):
    """Return a sorted list of audio files from a file or a directory."""
    if input_path.is_file():
        return [input_path]
    files = [p for p in input_path.rglob("*") if p.suffix.lower() in AUDIO_EXTS]
    return sorted(files)


def embed_file(session, audio_path: Path) -> np.ndarray:
    """Load with librosa (as in audioSpectroExplain) and encode -> (n_segments, 1024).

    We load exactly the way the old project does -- librosa.load(path, sr=None) --
    and hand BirdNET the raw (samples, sample_rate) via run_arrays(). BirdNET
    resamples internally, so this is byte-identical to giving it the file path
    directly (verified on XC727826: max abs diff 0.0). Loading ourselves keeps the
    door open to reuse librosa preprocessing (normalisation, trimming, synthetic
    re-arrangement) before embedding.
    """
    y, sr = librosa.load(str(audio_path), sr=None, mono=True)
    res = session.run_arrays((y, sr))
    emb = np.asarray(res.embeddings)
    # Drop the leading n_inputs axis when we only passed one file.
    if emb.ndim == 3:
        emb = emb[0]
    return emb


def main():
    parser = argparse.ArgumentParser(description="Extract BirdNET v2.4 embeddings.")
    parser.add_argument("--input", required=True,
                        help="Audio file OR a folder of audio files.")
    parser.add_argument("--out", default="embeddings",
                        help="Output folder for .npy embeddings and index.csv.")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = collect_audio_files(input_path)
    if not files:
        raise SystemExit(f"No audio files found under: {input_path}")
    print(f"Found {len(files)} audio file(s). Loading BirdNET v2.4 acoustic model...")

    model = load_model()
    index_rows = []

    # A single encode_session is reused for every file (loads the model once).
    with model.encode_session(n_workers=1) as session:
        for i, audio_path in enumerate(files, start=1):
            try:
                emb = embed_file(session, audio_path)  # (n_segments, 1024)
                out_npy = out_dir / f"{audio_path.stem}_emb.npy"
                np.save(out_npy, emb)
                n_segments, emb_dim = emb.shape
                index_rows.append({
                    "file": audio_path.name,
                    "n_segments": n_segments,
                    "emb_dim": emb_dim,
                    "emb_path": out_npy.name,
                    "source_path": str(audio_path),
                })
                print(f"[{i}/{len(files)}] {audio_path.name}: "
                      f"{n_segments} windows x {emb_dim} dims -> {out_npy.name}")
            except Exception as e:  # keep going if one file is unreadable
                print(f"[{i}/{len(files)}] SKIP {audio_path.name}: {e}")

    if index_rows:
        index_path = out_dir / "index.csv"
        with open(index_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(index_rows[0].keys()))
            writer.writeheader()
            writer.writerows(index_rows)
        print(f"\nWrote index for {len(index_rows)} file(s) -> {index_path}")


if __name__ == "__main__":
    main()
