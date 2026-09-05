"""
make_pitch_set.py
=================
Build the three-level pitch stimulus set, so a dimension's response to pitch can
be tested at three degrees of realism.

Why three levels, not one. The trill-rate work showed the two ends fail in
opposite ways. A pure synthesised tone is perfectly controlled but so unlike real
bird audio that dimensions can sit at exactly 0.000 across the whole sweep, which
makes a null result uninterpretable: the dimension might be ignoring the feature,
or the stimulus might simply be out of distribution. A modified real recording
keeps the audio realistic so dimensions stay alive, but the manipulation is never
perfectly pure. Agreement between levels is what makes a result trustworthy;
disagreement is itself informative.

    level 1  pure tone            created at the target pitch. Exact by
                                  construction, least bird-like.
    level 2  real note, shifted   one real note pitch-shifted then tiled at a
                                  FIXED rate, so only pitch varies.
    level 3  real window, shifted a whole 3-second window pitch-shifted. Most
                                  realistic, least pure.

Three measured gotchas this script works around
-----------------------------------------------
1. NYQUIST. A Chipping Sparrow note sits near 8500 Hz. Shifting +6 semitones
   wants 12000 Hz, which cannot exist at a 22050 Hz sample rate (ceiling 11025).
   Measured error was -13.6% at 22050 and +2.5% at 44100. Hence SR = 44100.
2. ANALYSIS WINDOW. The note is ~32 ms but librosa's default n_fft of 2048 is
   93 ms, so the window is longer than the thing inside it. Uses n_fft=256.
3. SHIFT THE NOTE, NOT THE FILE. Shifting a whole recording and then extracting
   gave -4% to -15% errors and returned 120 ms notes instead of 32 ms, because
   the shift moved the onsets and onset detection picked different boundaries.

Usage
-----
    python src/make_pitch_set.py
    python src/make_pitch_set.py --semitones -6 -3 0 3 6 --tile-rate 16
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 44100          # NOT 22050: upward shifts of a high note run into Nyquist


def measure(y, sr, nperseg=1024):
    """Median frequency (q50) and the interquartile spread, via scikit-maad.

    nperseg is shrunk when the signal is short: a 34 ms note holds only one
    1024-sample frame, and maad's spectrogram needs at least two to compute a
    time step. Same class of problem as the trill smearing: the analysis window
    has to fit inside the thing being analysed.
    """
    from maad import features
    while nperseg > 64 and y.size < 3 * nperseg:
        nperseg //= 2
    q = np.atleast_1d(features.spectral_quantile(y, sr, q=[0.25, 0.5, 0.75],
                                                 nperseg=nperseg))
    pk = float(np.atleast_1d(features.peak_frequency(y, sr, nperseg=nperseg))[0])
    return pk, float(q[1]), float(q[2] - q[0])


def pure_tone(freq, dur, sr=SR, fade=0.2):
    """A sine at an exact frequency, faded so tiling makes no clicks."""
    n = max(2, int(round(dur * sr)))
    y = np.sin(2 * np.pi * freq * np.arange(n) / sr)
    f = max(1, int(fade * n))
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, f)))
    y[:f] *= ramp
    y[-f:] *= ramp[::-1]
    return y


def tile(note, rate, duration, sr=SR):
    """Place copies of `note` at `rate` per second into a `duration`-second buffer."""
    y = np.zeros(int(round(duration * sr)))
    period = 1.0 / rate
    for k in range(int(np.ceil(duration * rate))):
        i = int(round(k * period * sr))
        end = min(i + note.size, y.size)
        if i < y.size:
            y[i:end] += note[:end - i]
    peak = np.abs(y).max()
    return (y / peak * 0.9) if peak > 0 else y


def main():
    ap = argparse.ArgumentParser(description="Three-level pitch stimulus set.")
    ap.add_argument("--source", default=None,
                    help="recording to take the real note and window from "
                         "(default: the first Chipping Sparrow file).")
    ap.add_argument("--semitones", type=float, nargs="*",
                    default=[-6, -3, 0, 3, 6])
    ap.add_argument("--tile-rate", type=float, default=16.0,
                    help="level 2 tiling rate in Hz, held FIXED across all "
                         "pitches so only pitch varies (default 16).")
    ap.add_argument("--duration", type=float, default=3.0,
                    help="seconds per stimulus; 3.0 matches a BirdNET window.")
    ap.add_argument("--note-at", type=float, default=None)
    ap.add_argument("--window-start", type=float, default=0.0,
                    help="where in the source to take the level-3 window.")
    ap.add_argument("--out-dir", default="results/pitch_demo")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from make_trill import extract_note

    src = args.source
    if src is None:
        import glob
        cand = sorted(glob.glob("data/audio/Chipping Sparrow_(Spizella_passerina)/*.wav"))
        if not cand:
            raise SystemExit("no Chipping Sparrow wav found; pass --source")
        src = cand[1] if len(cand) > 1 else cand[0]
    out = Path(args.out_dir)
    for sub in ["1_pure_tone", "2_real_note_tiled", "3_real_window"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    print(f"source: {Path(src).name}")
    print(f"sample rate {SR} Hz (Nyquist {SR//2} Hz)\n")

    note = extract_note(src, args.note_at, max_dur=0.12, sr=SR)
    _, base_q50, _ = measure(note, SR)
    print(f"extracted note: {1000*note.size/SR:.0f} ms, q50 = {base_q50:.0f} Hz")
    print(f"tiling rate for level 2: {args.tile_rate:.0f} Hz (fixed)\n")

    y_win, _ = librosa.load(src, sr=SR, mono=True,
                            offset=args.window_start, duration=args.duration)

    rows = []
    print(f"{'level':<22} {'semitones':>9} {'target Hz':>10} {'measured q50':>13} "
          f"{'err':>7} {'file'}")
    for st in args.semitones:
        target = base_q50 * 2 ** (st / 12)
        over = target > SR / 2

        # ---- level 1: created at the target pitch, nothing shifted ----
        n_dur = min(note.size / SR, 0.9 / args.tile_rate)
        y1 = tile(pure_tone(target, n_dur), args.tile_rate, args.duration)
        p1 = out / "1_pure_tone" / f"pitch_{target:05.0f}Hz_{st:+03.0f}st.wav"
        sf.write(p1, y1.astype(np.float32), SR, subtype="PCM_16")

        # ---- level 2: the real note shifted, then tiled at a FIXED rate ----
        ns = note if st == 0 else librosa.effects.pitch_shift(
            y=note, sr=SR, n_steps=st, n_fft=256, hop_length=64)
        y2 = tile(ns, args.tile_rate, args.duration)
        p2 = out / "2_real_note_tiled" / f"pitch_{target:05.0f}Hz_{st:+03.0f}st.wav"
        sf.write(p2, y2.astype(np.float32), SR, subtype="PCM_16")

        # ---- level 3: the whole window shifted ----
        y3 = y_win if st == 0 else librosa.effects.pitch_shift(
            y=y_win, sr=SR, n_steps=st)
        p3 = out / "3_real_window" / f"pitch_{st:+03.0f}st.wav"
        sf.write(p3, y3.astype(np.float32), SR, subtype="PCM_16")

        for lvl, y, p in [("1 pure tone", y1, p1), ("2 real note tiled", y2, p2),
                          ("3 real window", y3, p3)]:
            pk, q50, bw = measure(y, SR)
            ref = target if lvl != "3 real window" else None
            err = (100 * (q50 - target) / target) if ref else np.nan
            rows.append(dict(level=lvl, semitones=st, target_hz=target,
                             peak_hz=pk, q50_hz=q50, bandwidth_hz=bw,
                             file=str(p.relative_to(out))))
            e = f"{err:+6.1f}%" if np.isfinite(err) else "     -"
            print(f"{lvl:<22} {st:+9.0f} {target:10.0f} {q50:13.0f} {e}  "
                  f"{p.name}" + ("   NYQUIST!" if over else ""))

    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "pitch_set.csv", index=False)
    print(f"\nsaved -> {out}\\  ({len(rows)} files)")
    print("level 3 has no target error: shifting a whole window moves every "
          "component, so q50 is the measurement, not a check.")


if __name__ == "__main__":
    main()
