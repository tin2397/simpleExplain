# simpleExplain — Path 2: Probing BirdNET embeddings

Honours project (thesis due ~November 2026). This repo is the **Path 2** pivot:
instead of training our own spectrogram CNN and explaining it with pixel-space
SHAP, we treat **BirdNET's learned embeddings** as the object of study and hunt
down *how* it encodes call features that are already well-described in the
bioacoustics literature.

## The core question

> For species whose calls are well-characterised, **where and how has BirdNET
> encoded those known features in its embedding space** — and does it capture
> the slow-timescale *arrangement* of a song at all, or only the fast-timescale
> *acoustic* features within a 3-second window?

## Why this design

BirdNET embeds audio in fixed **3-second windows**, one **1024-dim** vector per
window. That gives a clean, falsifiable test of the two-timescale hypothesis:

| Contrast | Separable from... | Timescale | Expectation |
|----------|-------------------|-----------|-------------|
| **X vs Y** (acoustic) | a **single** window embedding | fast (within-window) | high accuracy |
| **arrangement pair** | a single window embedding | slow (across windows) | near chance |
| **arrangement pair** | a **sequence** of window embeddings | slow | accuracy recovers |

The experimental unit is always a **binary classifier on embeddings** (kept
deliberately simple — logistic regression / shallow probe — so it is
interpretable by construction).

## Species roles (to be locked with supervisor)

- **X, Y** — acoustically distinct, well-recognised by BirdNET → acoustic contrast.
- **Z / arrangement pair** — acoustically similar note-by-note but differ in the
  *ordering* of elements. Hard to find in nature; may be built from **synthetic
  data** (same acoustic atoms, re-arranged). *Blue Mockingbird (Melanotis
  caerulescens, XC727826)* is a mimic-thrush candidate for the arrangement side.

## Pipeline (BirdNET official `birdnet` package)

```python
import birdnet
model = birdnet.load("acoustic", "2.4", "tf")
with model.encode_session(n_workers=1) as session:
    res = session.run("recording.wav")
    emb = res.embeddings          # shape (n_inputs, n_segments, 1024)
```

## Repo layout

```
simpleExplain/
  src/
    extract_embeddings.py   # audio -> per-window 1024-d embeddings (.npy) + index.csv
    predict_species.py      # BirdNET recognisability sanity check
  data/
    audio/                  # raw recordings (git-ignored; from Xeno-canto / Macaulay)
    metadata/               # provenance: which XC id, species, licence
  embeddings/               # generated .npy embeddings + index.csv (git-ignored)
  outputs/                  # prediction CSVs, figures (git-ignored)
  requirements.txt
```

## Setup

```sh
# from the simpleExplain folder
python -m venv .venv
.venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

## Run (Phase 0)

```sh
# does BirdNET recognise the candidate?
python src/predict_species.py --input "data/audio/XC727826.mp3"

# extract per-window embeddings for one file or a whole folder
python src/extract_embeddings.py --input data/audio --out embeddings
```

## Roadmap

- **Phase 0** — BirdNET embedding + prediction working; lock species with supervisor.
- **Phase 1** — measure literature acoustic features (librosa) as ground truth.
- **Phase 2** — Experiment A (X vs Y): train probe, attribute, decode features back.
- **Phase 3** — Experiment B (arrangement): single-window vs sequence; synthetic fallback.
- **Phase 4** — write the human-in-the-loop **cookbook**; log where the LLM helped / didn't.
- **Phase 5** — stretch (extra species, or apply to individual-level recognition).
