"""
Convert compressed audio (MP3, m4a, ...) under a folder to WAV, so BirdNET's
path-based reader (model.predict / session.run) can seek reliably.

Why this exists
---------------
BirdNET reads a file by SEEKING to sample offsets and decoding one 3-second
window at a time. On a damaged MP3 a seek near the corrupt frame can return 0
samples, which makes scipy's resample raise and cancels the whole analysis
("RuntimeError: Analysis was cancelled").

WAV is uncompressed PCM: a sample maps to an exact byte offset, so seeking is
deterministic and this failure cannot happen. We load each file with librosa
(a full, tolerant decode that smooths over the bad frame) and write a mono WAV
alongside it with soundfile. BirdNET uses mono internally anyway.

Originals are left untouched; the .wav sits next to the source file.

Usage
-----
    python src/convert_to_wav.py --input data/audio
    python src/convert_to_wav.py --input data/audio --exts .mp3 .m4a
    python src/convert_to_wav.py --input data/audio --overwrite
"""

import argparse
from pathlib import Path

import librosa
import soundfile as sf

# Frame-based (unreliable-seek) formats. WAV is deliberately excluded -- it is
# already seekable, so there is nothing to fix.
DEFAULT_EXTS = {".mp3", ".m4a", ".ogg", ".aac"}


def main():
    parser = argparse.ArgumentParser(description="Convert compressed audio to WAV.")
    parser.add_argument("--input", required=True, help="Audio file OR a folder.")
    parser.add_argument("--exts", nargs="*", default=None,
                        help="Extensions to convert (default: .mp3 .m4a .ogg .aac).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-convert even if the .wav already exists.")
    args = parser.parse_args()

    exts = {(e if e.startswith(".") else "." + e).lower()
            for e in (args.exts or DEFAULT_EXTS)}

    input_path = Path(args.input)
    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(p for p in input_path.rglob("*") if p.suffix.lower() in exts)

    if not files:
        raise SystemExit(f"No matching audio ({', '.join(sorted(exts))}) under {input_path}")

    print(f"Found {len(files)} file(s) to convert.")
    n_ok = n_skip = n_fail = 0
    for i, src in enumerate(files, start=1):
        dst = src.with_suffix(".wav")
        if dst.exists() and not args.overwrite:
            print(f"[{i}/{len(files)}] exists, skip -> {dst.name}")
            n_skip += 1
            continue
        try:
            # librosa full-decode is tolerant of the corrupt frame that breaks
            # BirdNET's seek; sr=None keeps the native rate (no resampling).
            y, sr = librosa.load(str(src), sr=None, mono=True)
            sf.write(str(dst), y, sr, subtype="PCM_16")
            print(f"[{i}/{len(files)}] {src.name} -> {dst.name}  ({len(y)/sr:.1f}s @ {sr} Hz)")
            n_ok += 1
        except Exception as e:  # keep going if one file is unreadable
            print(f"[{i}/{len(files)}] FAIL {src.name}: {e}")
            n_fail += 1

    print(f"\nDone. converted={n_ok}  skipped(existing)={n_skip}  failed={n_fail}")
    print("Original files were left in place.")


if __name__ == "__main__":
    main()
