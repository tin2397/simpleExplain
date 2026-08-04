# simpleExplain: Probing BirdNET embeddings

Instead of training our own spectrogram CNN and explaining it with pixel-space
SHAP, we treat **BirdNET's learned embeddings** as the object of study and hunt
down *how* it encodes call features that are already well described in the
bioacoustics literature.

## The core question

> For species whose calls are well characterised, **where and how has BirdNET
> encoded those known features in its embedding space**, and does it capture the
> slow-timescale *arrangement* of a song at all, or only the fast-timescale
> *acoustic* features within a 3-second window?

## Why this design

BirdNET embeds audio in fixed **3-second windows**, one **1024-dim** vector per
window. That gives a clean, falsifiable test of the two-timescale hypothesis:

| Contrast | Separable from | Timescale | Expectation |
|----------|----------------|-----------|-------------|
| **X vs Y** (acoustic) | a **single** window embedding | fast (within-window) | high accuracy |
| **arrangement pair** | a single window embedding | slow (across windows) | near chance |
| **arrangement pair** | a **sequence** of window embeddings | slow | accuracy recovers |

The experimental unit is always a **binary classifier on embeddings**, kept
deliberately simple (logistic regression) so it is interpretable by construction.

## Species

- **Pair A (acoustic), locked:** Chipping Sparrow (*Spizella passerina*) vs
  Dark-eyed Junco (*Junco hyemalis*). Both sing a single trill and differ mainly
  in trill speed and tone, so they should be separable from one window.
- **Pair B (arrangement), still to come:** two "species" that are near identical
  note by note but differ in the ordering of elements. Hard to find in nature,
  so it will most likely be built from **synthetic data** (the same acoustic
  atoms rearranged).

## Pipeline

Each step is a script in `src/` (uses the official `birdnet` package,
`birdnet.load("acoustic", "2.4", "tf")`):

1. `convert_to_wav.py` : decode audio with librosa and rewrite as WAV, so
   BirdNET's window reader can seek reliably.
2. `extract_embeddings.py` : audio to per-window 1024-d embeddings (`.npy`).
3. `predict_species.py` : BirdNET recognisability check and per-window
   confidence (used to clean the data).
4. `build_window_dataset.py` : assemble a single-window dataset, keep only
   windows where BirdNET detects the target species (confidence filter), split
   by recording so no recording leaks across train and test, and write manifests.
5. `train_probe.py` : logistic-regression probe on single-window embeddings;
   window- and recording-level accuracy; save coefficients, metrics, and model.
6. `explain_shap.py` : exact SHAP over the 1024 dimensions (global bar and
   beeswarm, or a single-window waterfall).

## Repo layout

```
simpleExplain/
  src/
    convert_to_wav.py        # MP3 -> WAV (reliable BirdNET seeking)
    extract_embeddings.py    # audio -> per-window 1024-d embeddings (.npy)
    predict_species.py       # BirdNET recognisability + per-window confidence
    build_window_dataset.py  # single-window dataset: confidence filter + group split + manifests
    train_probe.py           # logistic-regression probe; accuracy, coefficients, model
    explain_shap.py          # SHAP over the 1024 dims (global or single-window)
    _quiet_tf.py             # silence TensorFlow startup logs
  data/audio/                # raw recordings, one folder per species (git-ignored)
  data/metadata/             # provenance (XC id, species, licence)
  embeddings/                # per-window .npy embeddings (git-ignored)
  outputs/                   # BirdNET prediction CSVs (git-ignored)
  datasets/window_dataset/   # train/ and test/ split, manifests, meta.json
  results/probe/             # metrics, coefficients, model, SHAP plots
  report.docx                # Pair A results write-up
  requirements.txt
```

## Setup

```sh
python -m venv .venv
.venv\Scripts\activate           # Windows
pip install -r requirements.txt  # birdnet, librosa, scikit-learn, shap, matplotlib
```

## Run

```sh
# 1. convert any MP3s to WAV
python src/convert_to_wav.py --input data/audio

# 2. per-window embeddings (point --out at the matching species folder)
python src/extract_embeddings.py --input "data/audio/Chipping Sparrow_(Spizella_passerina)" --out "embeddings/Chipping Sparrow_(Spizella_passerina)"

# 3. BirdNET recognisability + per-window confidence
python src/predict_species.py --input "data/audio/Chipping Sparrow_(Spizella_passerina)"

# 4. build the single-window dataset (confidence filter 0.2, group split)
python src/build_window_dataset.py --thresh 0.2

# 5. train the interpretable probe
python src/train_probe.py

# 6. explain with SHAP
python src/explain_shap.py --global        # bar + beeswarm over all test windows
python src/explain_shap.py --window 425    # single-window waterfall
```

## Results so far (Pair A)

A logistic-regression probe on single-window embeddings separates the two
species cleanly:

- **Window-level accuracy: 0.979** (chance 0.5)
- **Recording-level accuracy: 1.000** (majority vote per recording)

SHAP over the 1024 dimensions shows the distinction is **spread across the whole
embedding** (no single dimension acts as a feature detector), which matches the
distributed-representation view.

Caveat: windows were cleaned using BirdNET's own confidence, which can inflate
the score. An unfiltered comparison (`--thresh 0.0`) is planned to bound it.