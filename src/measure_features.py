"""
measure_features.py
===================
Phase 1: measure named acoustic features for every window in the dataset,
directly from the audio with librosa. This is the "known answer" table in the
biologist's vocabulary (trill rate, pitch, bandwidth, ...), row-aligned with
the embeddings so each window's features sit next to its 1024 dims.

Features per 3-second window:
  pitch_hz            median fundamental frequency (librosa.yin)
  trill_rate_hz       repetition rate of elements, from the periodicity of the
                      onset-strength envelope (autocorrelation peak in 2-40 Hz)
  onset_rate_per_s    detected note onsets per second
  spectral_centroid   mean "brightness" (Hz)
  spectral_bandwidth  mean spread around the centroid (Hz)
  spectral_rolloff    mean 85% energy frequency (Hz)
  spectral_flatness   mean tonality (0 tonal .. 1 noisy)

Loudness (rms) is deliberately EXCLUDED: it reflects microphone distance, gain
and the recordist's equipment rather than the bird, so it is a confound rather
than a species feature.

Output: <data>/<split>/features.csv, one row per window, aligned with X.npy.

Usage
-----
    python src/measure_features.py
    python src/measure_features.py --data datasets/window_dataset --audio-dir data/audio
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import librosa

SEG_SEC = 3.0
LOAD_SR = 22050          # resampled load: faster, keeps everything < 11 kHz
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

FEATURES = ["pitch_hz", "trill_rate_hz", "onset_rate_per_s", "spectral_centroid",
            "spectral_bandwidth", "spectral_rolloff", "spectral_flatness"]


def audio_index(audio_root: Path) -> dict:
    idx = {}
    for p in audio_root.rglob("*"):
        if p.suffix.lower() in AUDIO_EXTS:
            idx.setdefault(p.stem, p)
    return idx


def trill_rate(clip, sr, fmin=3.0, fmax=50.0) -> float:
    """Repetition rate (Hz) of repeated elements, from the onset envelope.

    Four details matter, and the first three fix bugs in the naive version:

    1. Fine hop (64 samples, ~345 envelope frames/s). With a coarse hop the
       frame rate was ~43/s, so an integer lag could only express 43/1, 43/2,
       43/3 ... = 43.07, 21.53, 14.36, 10.77 Hz. Bird trills sit right in that
       range, so nearly every window snapped onto one of a few rungs.
    2. Unbiased autocorrelation. np.correlate sums fewer overlapping terms at
       longer lags, so raw values shrink with lag and short lags (fast rates)
       win by default. Dividing by the overlap count removes that bias.
    3. Parabolic interpolation of the peak gives a FRACTIONAL lag, so the
       returned rate is continuous rather than quantized.
    4. Returns NaN when there is no clear periodicity or the peak sits on a
       search boundary, instead of silently falling back to the fastest
       representable rate.
    """
    hop, n_fft = 64, 512
    env = librosa.onset.onset_strength(y=clip, sr=sr, hop_length=hop, n_fft=n_fft)
    n = env.size
    if n < 16 or not np.isfinite(env).all():
        return np.nan
    env = env - env.mean()
    counts = np.arange(n, 0, -1)                      # overlapping terms per lag
    ac = np.correlate(env, env, mode="full")[n - 1:] / counts
    if not np.isfinite(ac[0]) or ac[0] <= 0:
        return np.nan
    ac = ac / ac[0]                                   # ac[0] == 1

    fps = sr / hop
    lo = max(2, int(np.ceil(fps / fmax)))
    hi = min(n - 2, int(np.floor(fps / fmin)))
    if hi <= lo + 1:
        return np.nan

    # Autocorrelation peaks at the true period AND at every multiple of it, so a
    # plain argmax can land on 2x or 3x the period and report a rate that is
    # half or a third of the truth (an "octave error"). Guard: among the peaks
    # that are nearly as strong as the best one, take the SHORTEST lag.
    seg = ac[lo:hi + 1]
    peaks = [i for i in range(1, seg.size - 1)
             if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1]]
    if not peaks:
        return np.nan
    best = max(seg[p] for p in peaks)
    if best < 0.1:                    # no clear repeating structure
        return np.nan
    k = lo + min(p for p in peaks if seg[p] >= 0.8 * best)
    if k <= lo or k >= hi:            # peak jammed against a boundary
        return np.nan

    a, b, c = ac[k - 1], ac[k], ac[k + 1]             # parabolic interpolation
    denom = a - 2.0 * b + c
    delta = 0.5 * (a - c) / denom if denom != 0 else 0.0
    lag = k + float(np.clip(delta, -0.5, 0.5))
    return float(fps / lag) if lag > 0 else np.nan


def window_features(clip, sr) -> list:
    if len(clip) < sr // 2 or np.allclose(clip, 0):
        return [np.nan] * len(FEATURES)
    f0 = librosa.yin(clip, fmin=500, fmax=min(11000, sr / 2 - 100), sr=sr)
    pitch = float(np.nanmedian(f0))
    tr = trill_rate(clip, sr)
    onsets = librosa.onset.onset_detect(y=clip, sr=sr, units="time")
    on_rate = len(onsets) / (len(clip) / sr)
    S = np.abs(librosa.stft(clip)) ** 2
    cent = float(librosa.feature.spectral_centroid(S=S, sr=sr).mean())
    bw = float(librosa.feature.spectral_bandwidth(S=S, sr=sr).mean())
    roll = float(librosa.feature.spectral_rolloff(S=S, sr=sr).mean())
    flat = float(librosa.feature.spectral_flatness(S=S).mean())
    return [pitch, tr, on_rate, cent, bw, roll, flat]


def main():
    ap = argparse.ArgumentParser(description="Measure acoustic features per window.")
    ap.add_argument("--data", default="datasets/window_dataset")
    ap.add_argument("--audio-dir", default="data/audio")
    args = ap.parse_args()

    idx = audio_index(Path(args.audio_dir))
    for split in ["train", "test"]:
        d = Path(args.data) / split
        g = np.load(d / "groups.npy").astype(str)
        wi = np.load(d / "win_index.npy")
        rows = np.full((len(g), len(FEATURES)), np.nan)

        # process per recording: load once, slice all its windows
        recs = pd.unique(g)
        print(f"[{split}] {len(g)} windows from {len(recs)} recordings...")
        for n, rec in enumerate(recs, 1):
            p = idx.get(rec)
            if p is None:
                print(f"  no audio for {rec}, features stay NaN")
                continue
            y, sr = librosa.load(str(p), sr=LOAD_SR, mono=True)
            for i in np.where(g == rec)[0]:
                s = int(round(wi[i] * SEG_SEC * sr))
                rows[i] = window_features(y[s:s + int(SEG_SEC * sr)], sr)
            if n % 40 == 0:
                print(f"  {n}/{len(recs)} recordings done")

        df = pd.DataFrame(rows, columns=FEATURES)
        df.to_csv(d / "features.csv", index=False)
        ok = int(np.isfinite(rows).all(axis=1).sum())
        print(f"[{split}] saved features.csv  ({ok}/{len(g)} windows fully measured)")


if __name__ == "__main__":
    main()
