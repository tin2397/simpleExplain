"""
build_pair_dataset.py
=====================
Build a two-species probe dataset for a NAMED pair, and optionally write out the
audio of every kept window so it can be listened to.

This is build_window_dataset.py generalised in three ways:

 1. It takes the pair explicitly (--species A B) instead of using every folder it
    finds under embeddings/. Once more than one pair lives in embeddings/, the
    old behaviour silently mixes them.
 2. It tolerates folder names that use underscores. A folder named
    "Australian_Raven" has to match BirdNET's "Corvus coronoides_Australian
    Raven", which the old substring test fails on because of the underscore.
 3. --export-audio writes each kept window as a .wav under data/<Species>_windows/,
    so the thing the probe is actually looking at can be heard, not just trusted.

The confidence filter is the same idea as before and is the important part. A
recording is several minutes of bush with the target bird in some of it; most
windows are wind, traffic, or another species. Keeping only windows where
BirdNET's own per-window prediction names the target species above --thresh is
what makes the label mean something. Note this makes the labels BirdNET's
opinion, not ground truth, which is a limitation worth stating in the write-up.

Usage
-----
    python src/build_pair_dataset.py \
        --species Australian_Raven Little_Raven \
        --out-dir datasets/Australian_Raven_vs_Little_Raven \
        --export-audio

    # see what the filter would keep, without writing anything
    python src/build_pair_dataset.py --species Australian_Raven Little_Raven --dry-run
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SEG_SEC = 3.0          # BirdNET v2.4 window length
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg")


def to_seconds(t) -> float:
    """'00:00:03.00' -> 3.0 ; also accepts a plain number."""
    s = str(t)
    if ":" not in s:
        return float(s)
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def rec_id(p) -> str:
    """Filename stem from a Windows-or-POSIX path string."""
    return Path(str(p).replace("\\", "/")).stem


def norm(s: str) -> str:
    """Lowercase, strip punctuation, collapse separators.

    'Australian_Raven' and 'Corvus coronoides_Australian Raven' both reduce to
    something where one contains the other. Without this the underscore in a
    folder name stops it matching BirdNET's space-separated species string.
    """
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def confidence_lookup(pred_dir: Path) -> dict:
    """{(recording, window_index): {species_name: confidence}}."""
    need = {"input", "start_time", "end_time", "species_name", "confidence"}
    lookup = defaultdict(dict)
    csvs = sorted(pred_dir.rglob("*_predictions.csv"))
    for csv in csvs:
        df = pd.read_csv(csv)
        if not need.issubset(df.columns):
            print(f"  skip (unexpected columns): {csv}")
            continue
        for _, r in df.iterrows():
            start, end = to_seconds(r["start_time"]), to_seconds(r["end_time"])
            if start >= end:
                continue
            key = (rec_id(r["input"]), int(round(start / SEG_SEC)))
            sp, c = str(r["species_name"]), float(r["confidence"])
            lookup[key][sp] = max(lookup[key].get(sp, 0.0), c)
    print(f"read {len(csvs)} prediction file(s); {len(lookup)} (recording, window) entries")
    return lookup


def find_audio(audio_root: Path, species: str, rec: str, _cache={}):
    """Locate the source audio for a recording stem, whatever its extension.

    The embeddings folder and the audio folder do not have to share a name: the
    embeddings may sit under BirdNET's full label ("Corvus coronoides_Australian
    Raven") while the audio sits under a short one ("Australian_Raven"). So try
    the matching subfolder first, then fall back to an index of everything under
    audio_root keyed by filename stem.
    """
    folder = audio_root / species
    if folder.is_dir():
        for ext in AUDIO_EXTS:
            p = folder / f"{rec}{ext}"
            if p.exists():
                return p
        hits = [p for p in folder.glob(f"{rec}.*") if p.suffix.lower() in AUDIO_EXTS]
        if hits:
            return hits[0]

    key = str(audio_root)
    if key not in _cache:
        _cache[key] = {p.stem: p for p in audio_root.rglob("*")
                       if p.suffix.lower() in AUDIO_EXTS}
    return _cache[key].get(rec)


def main():
    ap = argparse.ArgumentParser(description="Two-species probe dataset for a named pair.")
    ap.add_argument("--species", nargs=2, required=True, metavar=("A", "B"),
                    help="the two species folder names, as they appear under "
                         "embeddings/ and data/audio/.")
    ap.add_argument("--emb-dir", default="embeddings")
    ap.add_argument("--pred-dir", default="outputs")
    ap.add_argument("--audio-dir", default="data/audio")
    ap.add_argument("--thresh", type=float, default=0.2,
                    help="min per-window confidence for the window's OWN species "
                         "(default 0.2, matching the Pair A dataset).")
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--export-audio", action="store_true",
                    help="also write each kept window as a .wav under "
                         "data/<Species>_windows/.")
    ap.add_argument("--audio-out", default="data",
                    help="parent folder for the exported window audio.")
    ap.add_argument("--labels", nargs=2, default=None, metavar=("A", "B"),
                    help="friendlier names for the exported audio folders, in the "
                         "same order as --species. Use when the embeddings folder "
                         'carries BirdNET\'s full label ("Corvus coronoides_'
                         'Australian Raven") but you want "Australian Raven '
                         'windows" on disk. Default: the --species names.')
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    emb_dir, pred_dir = Path(args.emb_dir), Path(args.pred_dir)
    lookup = confidence_lookup(pred_dir)

    # ---------- assemble, restricted to the two named species ----------
    rows, X = [], []
    for species in args.species:
        folder = emb_dir / species
        if not folder.is_dir():
            raise SystemExit(f"no embeddings folder: {folder}\n"
                             f"run: python src/extract_embeddings.py "
                             f'--input "data/audio/{species}" --out {args.emb_dir}')
        target = norm(species)
        n_files = 0

        # Two possible layouts, and getting this wrong silently mislabels windows.
        #   extract_embeddings.py     saves EVERY window, so npy row i IS window i.
        #   extract_target_windows.py saves only the windows that passed the
        #                             confidence filter, so a 6-row array can hold
        #                             windows 0, 3, 5, 8, 11, 14 and row 3 is NOT
        #                             window 3. Its windows.csv carries the real
        #                             mapping (emb_row -> window) and the
        #                             confidence already looked up, so prefer it.
        wcsv = folder / "windows.csv"
        if wcsv.exists():
            W = pd.read_csv(wcsv)
            print(f"  {species:<22} reading windows.csv "
                  f"(pre-filtered layout, {len(W)} windows)")
            for emb_name, grp in W.groupby("emb_path"):
                arr = np.load(folder / emb_name)
                n_files += 1
                for _, r in grp.iterrows():
                    j = int(r.emb_row)
                    if j >= len(arr):
                        continue
                    X.append(arr[j])
                    rows.append({"species": species, "recording": r.recording,
                                 "window": int(r.window),
                                 "start_sec": float(r.start_sec),
                                 "confidence": float(r.confidence)})
        else:
            for npy in sorted(folder.rglob("*_emb.npy")):
                arr = np.load(npy)
                rec = npy.stem.removesuffix("_emb")
                n_files += 1
                for i in range(len(arr)):
                    wc = lookup.get((rec, i), {})
                    # match the folder name against BirdNET's species string, both
                    # normalised, so underscores and word order do not break it
                    c = max((cf for sp, cf in wc.items() if target in norm(sp)),
                            default=0.0)
                    X.append(arr[i])
                    rows.append({"species": species, "recording": rec, "window": i,
                                 "start_sec": i * SEG_SEC, "confidence": c})
        print(f"  {species:<22} {n_files:3d} recordings, "
              f"{sum(r['species'] == species for r in rows):5d} windows")

    if not X:
        raise SystemExit("no embeddings found for either species")
    X = np.asarray(X, dtype=np.float32)
    M = pd.DataFrame(rows)

    # ---------- confidence filter ----------
    keep = (M.confidence >= args.thresh).values
    print(f"\nconfidence filter at {args.thresh}: keeping {keep.sum()} of {len(M)} "
          f"windows ({100*keep.mean():.0f}%)")
    for s in args.species:
        m = (M.species == s).values
        print(f"  {s:<22} {int((m & keep).sum()):5d} of {int(m.sum()):5d} kept "
              f"({100*(m & keep).sum()/max(m.sum(),1):4.0f}%)   "
              f"median conf {M.loc[m & keep, 'confidence'].median():.2f}")
    X, M = X[keep], M[keep].reset_index(drop=True)
    if M.species.nunique() < 2:
        raise SystemExit("one species has no surviving windows; lower --thresh")

    # ---------- split by RECORDING so nothing leaks ----------
    gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size,
                            random_state=args.seed)
    tr, te = next(gss.split(X, M.species.values, M.recording.values))
    assert set(M.recording.values[tr]).isdisjoint(set(M.recording.values[te])), \
        "recording leaked across the split!"
    print(f"\nsplit: {len(tr)} train / {len(te)} test windows "
          f"({M.recording.iloc[tr].nunique()} / {M.recording.iloc[te].nunique()} recordings)")
    for name, idx in [("train", tr), ("test", te)]:
        vc = M.species.iloc[idx].value_counts()
        print(f"  {name:5s} " + "  ".join(f"{k}: {v}" for k, v in vc.items()))

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    # ---------- write the arrays ----------
    out = Path(args.out_dir)
    for name, idx in [("train", tr), ("test", te)]:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "X.npy", X[idx])
        np.save(d / "y.npy", M.species.values[idx])
        np.save(d / "groups.npy", M.recording.values[idx])
        np.save(d / "win_index.npy", M.window.values[idx])
        M.iloc[idx].to_csv(d / "manifest.csv", index=False)
    json.dump({"species": args.species, "thresh": args.thresh,
               "test_size": args.test_size, "seed": args.seed,
               "n_features": int(X.shape[1]),
               "train": {"windows": int(len(tr)),
                         "recordings": int(M.recording.iloc[tr].nunique())},
               "test": {"windows": int(len(te)),
                        "recordings": int(M.recording.iloc[te].nunique())}},
              open(out / "meta.json", "w"), indent=2)
    print(f"\nsaved -> {out}\\  (train/, test/, meta.json)")

    # ---------- optionally write the window audio ----------
    if args.export_audio:
        import librosa
        import soundfile as sf
        audio_root, audio_out = Path(args.audio_dir), Path(args.audio_out)
        labels = args.labels or args.species
        label_of = dict(zip(args.species, labels))
        split_of = {}
        for name, idx in [("train", tr), ("test", te)]:
            for j in idx:
                split_of[j] = name
        written, missing, cache = 0, set(), {}
        print("\nexporting window audio...")
        for j, r in M.iterrows():
            src = find_audio(audio_root, r.species, r.recording)
            if src is None:
                missing.add(r.recording)
                continue
            if src not in cache:
                cache.clear()                      # one file in memory at a time
                cache[src] = librosa.load(str(src), sr=None, mono=True)
            y, sr = cache[src]
            a, b = int(r.start_sec * sr), int((r.start_sec + SEG_SEC) * sr)
            clip = y[a:b]
            if clip.size < int(0.5 * SEG_SEC * sr):
                continue
            dst = audio_out / f"{label_of[r.species]} windows" / split_of[j]
            dst.mkdir(parents=True, exist_ok=True)
            sf.write(dst / f"{r.recording}_w{int(r.window):03d}_"
                           f"c{r.confidence:.2f}.wav",
                     clip.astype(np.float32), sr, subtype="PCM_16")
            written += 1
        print(f"  wrote {written} window clips under {audio_out}\\<Species>_windows\\")
        if missing:
            print(f"  {len(missing)} recording(s) had no source audio and were skipped")


if __name__ == "__main__":
    main()
