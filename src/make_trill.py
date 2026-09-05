"""
make_trill.py
=============
Synthesise bird-like trills with full control over every acoustic property.

Why synthesise rather than modify real audio: stretching a real recording to
change its trill rate destroys the trill (a phase vocoder smears the notes
together when speeding up), and it changes several properties at once. Building
the sound from scratch means you set exactly one property, hold the rest fixed,
and know the ground truth by construction.

A trill here is a repeated note:

    |<-- 1/rate -->|
    [note][ gap    ][note][ gap    ][note] ...

Each note is a tone at `pitch`, optionally sweeping by `sweep` Hz across its
length (real bird notes usually glide rather than hold a flat pitch), shaped by
a smooth attack and decay so there are no clicks at the edges.

Usage
-----
    # one trill at 12 notes per second
    python src/make_trill.py --rate 12

    # a whole series, everything identical except the trill rate
    python src/make_trill.py --sweep-rates 6 9 12 15 18 24

    # change other properties too
    python src/make_trill.py --rate 12 --pitch 3000 --sweep 800 --note-dur 0.03
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 22050


def extract_note(path, at=None, max_dur=0.12, sr=SR):
    """Cut ONE real note out of a recording, to use as the building block.

    This keeps the natural timbre of the bird instead of a synthetic tone, and
    because we then re-place copies of it rather than time-stretching, the note
    itself is never distorted.

    at:  seconds into the file to look near; default picks the loudest note.
    """
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="samples", backtrack=True)
    if onsets.size == 0:
        raise SystemExit(f"no note onsets found in {path}")

    if at is not None:                       # the onset nearest a given time
        k = int(np.argmin(np.abs(onsets - at * sr)))
    else:                                    # the loudest onset
        energies = [np.abs(y[o:o + int(0.03 * sr)]).sum() for o in onsets]
        k = int(np.argmax(energies))
    start = int(onsets[k])
    stop = int(onsets[k + 1]) if k + 1 < onsets.size else start + int(max_dur * sr)
    stop = min(stop, start + int(max_dur * sr), y.size)
    note = y[start:stop].astype(float)

    # trim the trailing silence, then fade the edges so tiling makes no clicks
    env = np.abs(note)
    keep = np.where(env > 0.1 * env.max())[0]
    if keep.size:
        note = note[: min(note.size, keep[-1] + int(0.004 * sr))]
    if note.size < 8:
        raise SystemExit("extracted note too short; try a different --note-at")
    fade = max(2, int(0.15 * note.size))
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade)))
    note[:fade] *= ramp
    note[-fade:] *= ramp[::-1]
    return note


def make_note(dur, pitch, sweep, sr=SR):
    """One note: a tone gliding from `pitch` to `pitch + sweep`, smoothly faded."""
    n = max(2, int(round(dur * sr)))
    t = np.arange(n) / sr
    freq = pitch + sweep * (t / t[-1] if t[-1] > 0 else 0)      # linear glide
    phase = 2 * np.pi * np.cumsum(freq) / sr                    # integrate to phase
    tone = np.sin(phase)
    # raised-cosine fade in/out so the note starts and ends without a click
    fade = max(1, int(0.2 * n))
    env = np.ones(n)
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade)))
    env[:fade], env[-fade:] = ramp, ramp[::-1]
    return tone * env


def fit_note(note, max_len, sr=SR):
    """Shorten a real note so it fits inside the gap, keeping a clean fade-out."""
    if note.size <= max_len:
        return note
    note = note[:max_len].copy()
    fade = max(2, int(0.15 * note.size))
    note[-fade:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, fade)))
    return note


def make_trill(rate, duration=3.0, pitch=4500.0, sweep=0.0, note_dur=None,
               noise=0.0, sr=SR, seed=0, note=None):
    """A `duration`-second trill of `rate` notes per second.

    note: a real note (from extract_note) to tile. If None, a synthetic tone is
    generated instead. Tiling a real note keeps the bird's own timbre, and
    because the note is only re-placed and never stretched, it is undistorted at
    every rate.

    note_dur defaults to 40% of the gap between notes, which keeps a clear
    silence between notes at any rate.
    """
    period = 1.0 / rate
    if note is None:
        if note_dur is None:
            note_dur = 0.4 * period
        note_dur = min(note_dur, 0.9 * period)      # always leave a gap
        note = make_note(note_dur, pitch, sweep, sr)
    else:
        limit = int(round((note_dur or 0.9 * period) * sr))
        note = fit_note(np.asarray(note, dtype=float),
                        min(limit, int(round(0.9 * period * sr))), sr)

    y = np.zeros(int(round(duration * sr)))
    for k in range(int(np.ceil(duration * rate))):
        i = int(round(k * period * sr))
        end = min(i + note.size, y.size)
        if i < y.size:
            y[i:end] += note[:end - i]
    if noise > 0:
        y += noise * np.random.default_rng(seed).standard_normal(y.size)
    peak = np.abs(y).max()
    return (y / peak * 0.9).astype(np.float32) if peak > 0 else y.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="Synthesise controllable bird trills.")
    ap.add_argument("--rate", type=float, default=12.0,
                    help="trill rate: notes per second.")
    ap.add_argument("--sweep-rates", type=float, nargs="*", default=None,
                    help="generate one file per rate, everything else identical.")
    ap.add_argument("--duration", type=float, default=3.0, help="seconds.")
    ap.add_argument("--pitch", type=float, default=4500.0,
                    help="note frequency in Hz.")
    ap.add_argument("--sweep", type=float, default=0.0,
                    help="Hz each note glides across its length (0 = flat tone).")
    ap.add_argument("--note-dur", type=float, default=None,
                    help="seconds per note (default: 40%% of the gap).")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="background noise level, e.g. 0.01.")
    ap.add_argument("--note-from", default=None,
                    help="audio file to cut ONE real note from and tile "
                         "(keeps the bird's own timbre instead of a synth tone).")
    ap.add_argument("--note-at", type=float, default=None,
                    help="seconds into --note-from to take the note from "
                         "(default: the loudest note).")
    ap.add_argument("--note-max-dur", type=float, default=0.12,
                    help="longest the cut note may be, in seconds. Keep it BELOW "
                         "the shortest period you will generate (1/max rate), or "
                         "the note gets chopped mid-way and clicks. For a 26 Hz "
                         "trill the period is 38 ms, so use about 0.03.")
    ap.add_argument("--out-dir", default="data/synthetic")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rates = args.sweep_rates if args.sweep_rates else [args.rate]

    # verify each file really has the rate we asked for
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from measure_features import trill_rate
    except Exception:
        trill_rate = None

    src_note, tag = None, "synth"
    if args.note_from:
        src_note = extract_note(args.note_from, args.note_at,
                                max_dur=args.note_max_dur)
        if rates and src_note.size / SR > 0.9 / max(rates):
            print(f"  warning: the note is {src_note.size / SR * 1000:.0f} ms but the "
                  f"period at {max(rates):.0f} Hz is only {1000 / max(rates):.0f} ms, "
                  f"so it will be truncated. Lower --note-max-dur.")
        tag = Path(args.note_from).stem[:24]
        sf.write(out / "_source_note.wav", src_note.astype(np.float32), SR,
                 subtype="PCM_16")
        print(f"note cut from {Path(args.note_from).name}: "
              f"{src_note.size / SR * 1000:.0f} ms  (saved as _source_note.wav)")
        print("this ONE real note is re-placed at each rate; it is never stretched\n")
    else:
        print(f"pitch {args.pitch:.0f} Hz, sweep {args.sweep:.0f} Hz, "
              f"{args.duration:.1f}s, noise {args.noise}")

    for r in rates:
        y = make_trill(r, args.duration, args.pitch, args.sweep,
                       args.note_dur, args.noise, note=src_note)
        name = f"trill_{tag}_{r:05.1f}Hz.wav" if src_note is not None \
            else f"trill_{r:05.1f}Hz.wav"
        sf.write(out / name, y, SR, subtype="PCM_16")
        check = f"  measured {trill_rate(y, SR):6.2f} Hz" if trill_rate else ""
        print(f"  {name}   requested {r:6.2f} Hz{check}")

    print(f"\nsaved {len(rates)} file(s) -> {out}")


if __name__ == "__main__":
    main()
