"""
audacity_tempo.py
=================
Change the tempo of ONLY the bird-song part of a recording, using Audacity's
Change Tempo effect driven over its scripting pipe.

Why Audacity rather than librosa
--------------------------------
librosa.effects.time_stretch is a phase vocoder with a 93 ms analysis window,
which is longer than the 30-50 ms gap between notes in a bird trill. It cannot
resolve notes that close together, so it smears them instead of rescaling the
rhythm; every stretched clip came back unmeasurable. Audacity's Change Tempo
uses SoundTouch (WSOLA) or SBSMS, which handle transients far better, so the
trill structure should survive.

What this does
--------------
1. Finds the region of the file that actually contains bird song, by looking for
   where the energy rises clearly above the background. Silence and quiet
   background are left out, so the tempo change is applied only to the song.
2. Drives Audacity over its named pipes: import, select that region, apply
   Change Tempo, export.
3. Re-measures the trill rate of the result, so you can confirm the edit did
   what you asked rather than assuming it.

Setup (once)
------------
Audacity must be running with the scripting module enabled:
    Edit > Preferences > Modules > mod-script-pipe = Enabled, then restart.
The pipes \\\\.\\pipe\\ToSrvPipe and FromSrvPipe only exist while it runs.

Usage
-----
    python src/audacity_tempo.py --input clip.wav --percent 50
    python src/audacity_tempo.py --input clip.wav --rates 0.7 0.85 1.15 1.4
    python src/audacity_tempo.py --input clip.wav --start 1.2 --end 2.8 --percent -30
    python src/audacity_tempo.py --input "testONLY/before/low_02_val+0.00_t15s_XC1133672-231-Junco---Dark-eyed-(Junco-h.wav" --rates 0.7 0.85 1.15 1.4
"""

import argparse
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from measure_features import trill_rate

LOAD_SR = 22050
TO_PIPE = "\\\\.\\pipe\\ToSrvPipe"
FROM_PIPE = "\\\\.\\pipe\\FromSrvPipe"

# Audacity's Change Tempo uses SoundTouch, which stretches by repeating short
# segments of roughly this length. It can only move notes further apart if they
# are already further apart than one segment; below that it duplicates whole
# notes and the trill rate does not change. Measured on real recordings:
#   Dark-eyed Junco   10.5 Hz -> 95 ms gap -> works
#   Chipping Sparrow  16.3 Hz -> 61 ms gap -> fails (notes duplicated)
#   fast Sparrow clip 28.7 Hz -> 35 ms gap -> fails badly
SOUNDTOUCH_SEGMENT_MS = 82.0

# librosa's phase vocoder has the same kind of limit, but its window is set by
# n_fft: 256 samples at 22050 Hz is 11.6 ms, short enough for any bird trill.
# Verified: 0.85x -> 17.87 Hz (17.93 wanted), 1.5x -> 31.49 Hz (31.65 wanted).
FALLBACK_NFFT = 256

# Ceiling of our own trill-rate estimator. Its onset envelope uses a 23 ms
# analysis window, so it cannot resolve notes closer together than that: above
# ~50 Hz it locks onto the peak at twice the period and reports HALF the true
# rate. Verified on synthetic click trains: 45 and 50 Hz measure correctly with
# fmax=80, while 60 Hz reads 30 and 70 Hz reads 5.
#
# Above this a result cannot be checked. That is NOT the same as the edit having
# failed, and must not be reported as one. For context, real bird trills rarely
# exceed 30-40 Hz, so anything past this is outside the natural range anyway.
MEASURABLE_MAX_HZ = 50.0
MEASURE_FMAX = 80.0        # search limit passed to trill_rate


def stretch_region_librosa(y, sr, s0, s1, rate, n_fft=FALLBACK_NFFT):
    """Tempo-change only [s0, s1] of y, leaving the rest untouched.

    Used when the trill is too fast for Audacity. Pitch is preserved, and the
    analysis window (11.6 ms) is shorter than the gap between notes, so the
    notes are re-spaced rather than duplicated.
    """
    a, b = int(round(s0 * sr)), int(round(s1 * sr))
    head, region, tail = y[:a], y[a:b], y[b:]
    stretched = librosa.effects.time_stretch(region, rate=rate, n_fft=n_fft)
    return np.concatenate([head, stretched, tail])


# ----------------------------------------------------------------- Audacity IO
class Audacity:
    """Minimal client for Audacity's mod-script-pipe."""

    def __init__(self):
        try:
            self.tofile = open(TO_PIPE, "w")
            self.fromfile = open(FROM_PIPE, "rt")
        except OSError as e:
            raise SystemExit(
                "Could not open Audacity's scripting pipes.\n"
                "  1. Is Audacity running?\n"
                "  2. Edit > Preferences > Modules > mod-script-pipe = Enabled,\n"
                "     then RESTART Audacity (the setting only applies on restart).\n"
                f"  ({e})")

    def do(self, command):
        """Send one command and wait for Audacity to report the outcome."""
        self.tofile.write(command + "\n")
        self.tofile.flush()
        reply = ""
        while True:
            line = self.fromfile.readline()
            if line == "\n" and reply:
                break
            if line == "":
                time.sleep(0.05)
                continue
            reply += line
        if "BatchCommand finished: OK" not in reply:
            print(f"    ! Audacity did not report OK for: {command}")
            print(f"      reply: {reply.strip()[:200]}")
        return reply

    def close(self):
        for f in (self.tofile, self.fromfile):
            try:
                f.close()
            except Exception:
                pass


# ------------------------------------------------------------ song detection
def find_song_segments(y, sr, pad=0.03, min_len=0.15):
    """Each separate burst of song, as (start, end) seconds.

    Returns SEPARATE bursts rather than one span from first to last note. A
    single span would swallow the silence between bursts, and Change Tempo
    would stretch that silence along with the song: the manipulation would then
    alter the gap structure as well as the note rate, which is not what we are
    testing. Detecting bursts individually lets us edit only the song.
    """
    hop = 256
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    if not np.isfinite(rms).any() or rms.max() <= 0:
        return [(0.0, len(y) / sr)]
    floor = np.percentile(rms, 20)                 # quiet background
    loud = rms > floor + 0.15 * (rms.max() - floor)

    segs, start = [], None
    for i, v in enumerate(loud):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if (i - start) * hop / sr >= min_len:
                segs.append((start * hop / sr, i * hop / sr))
            start = None
    if start is not None:
        segs.append((start * hop / sr, len(loud) * hop / sr))
    if not segs:
        return [(0.0, len(y) / sr)]

    dur = len(y) / sr
    return [(max(0.0, a - pad), min(dur, b + pad)) for a, b in segs]


def report(failures, percents, out, args):
    """Say clearly whether the edit worked. A stretcher that silently fails looks
    exactly like one that worked (the file IS longer, it just holds repeated
    notes at the original spacing), so a failure must not be a quiet line."""
    if failures:
        print("\n" + "!" * 70)
        print(f"!! THE TEMPO CHANGE DID NOT WORK for {len(failures)} of "
              f"{len(percents)} rate(s):")
        for pct, why in failures:
            print(f"!!   {pct:+6.1f}%  {why}")
        print("!!")
        print("!! The files ARE different lengths, so this is easy to miss, but the")
        print("!! notes inside kept their original spacing: the stretcher duplicated")
        print("!! whole notes rather than moving them apart. Measured on a 28.7 Hz")
        print("!! trill, slowing to 0.25x gave a region 4x longer holding 20 notes")
        print("!! instead of 9, still at ~28 Hz.")
        print("!!")
        print("!! Alternative that is exact by construction:")
        print("!!   make_trill.py  (synthesise from a real note; notes are re-placed,")
        print("!!                   never stretched, so the rate is exactly what you")
        print("!!                   asked for)")
        print("!" * 70)

    print(f"\nsaved -> {out}")
    if not failures:
        print("Compare them with:  python src/compare_clips.py --input "
              f"{Path(args.out_dir)}")


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Change tempo of the song part via Audacity.")
    ap.add_argument("--input", required=True, help="source audio file.")
    ap.add_argument("--percent", type=float, nargs="*", default=None,
                    help="tempo change in percent (+50 = 1.5x faster, -30 = 0.7x).")
    ap.add_argument("--rates", type=float, nargs="*", default=None,
                    help="speed factors instead of percent (1.5 = 50%% faster).")
    ap.add_argument("--start", type=float, default=None, help="override region start (s).")
    ap.add_argument("--end", type=float, default=None, help="override region end (s).")
    ap.add_argument("--whole", action="store_true",
                    help="apply to the whole file instead of just the song.")
    ap.add_argument("--burst", type=int, default=None,
                    help="which song burst to edit (1-based). Default: the longest.")
    ap.add_argument("--list-bursts", action="store_true",
                    help="just list the detected bursts and exit (no Audacity needed).")
    ap.add_argument("--sbsms", action="store_true",
                    help="use the SBSMS algorithm (slower, often better on transients).")
    ap.add_argument("--force-audacity", action="store_true",
                    help="use Audacity even when the trill is too fast for it "
                         "(see SOUNDTOUCH_SEGMENT_MS).")
    ap.add_argument("--out-dir", default="results/audacity_tempo")
    args = ap.parse_args()

    if args.rates:
        percents = [(r - 1.0) * 100.0 for r in args.rates]
    elif args.percent:
        percents = list(args.percent)
    else:
        percents = [-30.0, -15.0, 15.0, 30.0, 50.0]

    src = Path(args.input).resolve()
    if not src.exists():
        raise SystemExit(f"not found: {src}")
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # ---- locate the song ----
    y, sr = librosa.load(str(src), sr=LOAD_SR, mono=True)
    print(f"source : {src.name}  ({len(y)/sr:.2f}s)")

    segs = find_song_segments(y, sr)
    print(f"detected {len(segs)} song burst(s):")
    for i, (a, b) in enumerate(segs, 1):
        tr = trill_rate(y[int(a*sr):int(b*sr)], sr)
        print(f"  burst {i}: {a:5.2f}s to {b:5.2f}s  ({b-a:4.2f}s)  trill {tr:6.2f} Hz")
    if len(segs) > 1:
        gaps = sum(segs[i+1][0] - segs[i][1] for i in range(len(segs)-1))
        print(f"  ({gaps:.2f}s of silence between bursts is left untouched)")

    if args.whole:
        s0, s1 = 0.0, len(y) / sr
        note = "  [whole file]"
    else:
        # default to the longest burst: most notes, so the most reliable edit
        k = (args.burst - 1) if args.burst else int(np.argmax([b - a for a, b in segs]))
        if not (0 <= k < len(segs)):
            raise SystemExit(f"--burst must be 1..{len(segs)}")
        s0, s1 = segs[k]
        note = f"  [burst {k+1}]"
    if args.start is not None:
        s0 = args.start
    if args.end is not None:
        s1 = args.end
    print(f"\nediting: {s0:.2f}s to {s1:.2f}s  ({s1-s0:.2f}s){note}")

    base = trill_rate(y[int(s0*sr):int(s1*sr)], sr)
    print(f"baseline trill rate there: {base:.2f} Hz\n")

    # save the isolated region for reference
    sf.write(str(out / "song_region.wav"), y[int(s0*sr):int(s1*sr)], sr, subtype="PCM_16")

    if args.list_bursts:
        print("(--list-bursts: stopping here, Audacity not contacted)")
        return

    # ---- can Audacity actually do this? decide BEFORE editing anything ----
    gap_ms = 1000.0 / base if np.isfinite(base) and base > 0 else float("inf")
    too_fast = gap_ms < SOUNDTOUCH_SEGMENT_MS
    use_audacity = args.force_audacity or not too_fast
    print(f"notes are {gap_ms:.0f} ms apart; Audacity's Change Tempo works down to "
          f"about {SOUNDTOUCH_SEGMENT_MS:.0f} ms")
    if too_fast and not args.force_audacity:
        print(f"  -> too fast for Audacity, which would duplicate notes instead of "
              f"re-spacing them.")
        print(f"  -> using librosa with n_fft={FALLBACK_NFFT} "
              f"({FALLBACK_NFFT / LOAD_SR * 1000:.1f} ms window) instead. "
              f"Pass --force-audacity to override.\n")
    elif too_fast:
        print("  -> too fast for Audacity, but --force-audacity was given; "
              "expect the trill rate not to change.\n")
    else:
        print("  -> within range, using Audacity.\n")

    failures = []

    # ---------------- fallback path: no Audacity needed ----------------
    if not use_audacity:
        for pct in percents:
            rate = 1.0 + pct / 100.0
            dest = out / f"{'fast' if pct > 0 else 'slow'}_{abs(pct):.0f}pct{src.name}"
            yy = stretch_region_librosa(y, sr, s0, s1, rate)
            sf.write(str(dest), yy.astype(np.float32), sr, subtype="PCM_16")
            seg = yy[int(s0 * sr):int((s0 + (s1 - s0) / rate) * sr)]
            exp = base * rate

            # Above the estimator's ceiling we cannot check the result. Say so,
            # rather than reporting a measurement limit as an edit failure.
            if exp > MEASURABLE_MAX_HZ:
                print(f"  {pct:+6.1f}%  (x{rate:.2f}) -> expected {exp:6.2f} Hz, "
                      f"NOT VERIFIED (above the ~{MEASURABLE_MAX_HZ:.0f} Hz limit "
                      f"of the trill estimator; the file is still written)")
                continue

            m = trill_rate(seg, sr, fmax=MEASURE_FMAX)
            err = abs(m - exp) / exp * 100 if np.isfinite(m) and exp else np.nan
            print(f"  {pct:+6.1f}%  (x{rate:.2f}) -> expected {exp:6.2f} Hz, "
                  f"measured {m:6.2f} Hz"
                  + (f"  ({err:.0f}% off)" if np.isfinite(err) else "  (unmeasurable)"))
            if not np.isfinite(m):
                failures.append((pct, "trill unmeasurable in the output"))
            elif err > 20:
                failures.append((pct, f"trill barely moved: {m:.1f} Hz, "
                                      f"wanted {exp:.1f} Hz ({err:.0f}% off)"))
        report(failures, percents, out, args)
        return

    aud = Audacity()
    try:
        for pct in percents:
            rate = 1.0 + pct / 100.0
            tag = f"{'fast' if pct > 0 else 'slow'}_{abs(pct):.0f}pct"
            dest = out / f"{tag}{src.name}"

            aud.do("SelectAll:")
            aud.do("RemoveTracks:")                       # clean project
            aud.do(f'Import2: Filename="{src}"')
            aud.do(f"SelectTime: Start={s0} End={s1} RelativeTo=ProjectStart")
            aud.do("SelectTracks: Track=0 Mode=Set")
            aud.do(f"SelectTime: Start={s0} End={s1} RelativeTo=ProjectStart")
            cmd = f"ChangeTempo: Percentage={pct}"
            if args.sbsms:
                cmd += " SBSMS=1"
            aud.do(cmd)
            aud.do("SelectAll:")
            aud.do(f'Export2: Filename="{dest}" NumChannels=1')

            if dest.exists():
                yy, ss = librosa.load(str(dest), sr=LOAD_SR, mono=True)
                # the edited region now has a different length
                new_end = s0 + (s1 - s0) / rate
                seg = yy[int(s0*ss):int(min(new_end, len(yy)/ss)*ss)]
                m = trill_rate(seg, ss) if seg.size > ss // 2 else np.nan
                exp = base * rate
                err = abs(m - exp) / exp * 100 if np.isfinite(m) and exp else np.nan
                print(f"  {pct:+6.1f}%  (x{rate:.2f}) -> expected {exp:6.2f} Hz, "
                      f"measured {m:6.2f} Hz"
                      + (f"  ({err:.0f}% off)" if np.isfinite(err) else "  (unmeasurable)"))
                # A quiet line of text is easy to scroll past, and a stretcher that
                # silently fails looks exactly like one that worked: the file IS
                # longer, it just contains repeated notes at the original spacing.
                # So say so loudly.
                if not np.isfinite(m):
                    failures.append((pct, "trill unmeasurable in the output"))
                elif err > 20:
                    failures.append((pct, f"trill barely moved: {m:.1f} Hz, "
                                          f"wanted {exp:.1f} Hz ({err:.0f}% off)"))
            else:
                failures.append((pct, "export failed"))
                print(f"  {pct:+6.1f}%  export failed -> {dest}")
    finally:
        aud.close()

    report(failures, percents, out, args)


if __name__ == "__main__":
    main()
