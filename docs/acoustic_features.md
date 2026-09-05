# Acoustic features and the dimension-to-feature table

How we put human-readable meaning onto BirdNET's 1024 unnamed embedding
dimensions: which acoustic features we measure, how each number is computed,
what it means, what the results say, and how to use them.

Scripts: `src/measure_features.py` (measure) and `src/dim_feature_table.py`
(correlate). Outputs: `datasets/window_dataset/{train,test}/features.csv` and
`results/dim_feature_table/`.

---

## 1. Why we do this at all

BirdNET describes a 3-second window as **1024 numbers with no names**. The
bioacoustics literature describes the same window with **named properties**
(pitch, trill rate, brightness). Nobody has told us how one maps onto the other,
and discovering that mapping is the point of the project.

The method is deliberately simple:

1. Measure the named features for every window, straight from the audio. This is
   the "known answer" in the biologist's vocabulary.
2. Correlate every one of the 1024 dimensions against every feature.
3. A dimension that consistently rises and falls with a feature is carrying
   information about that feature, which gives it a tentative meaning.

---

## 2. Where the numbers come from

### 2.1 Audio is a list of samples

Sound is air pressure wobbling. A microphone turns that wobble into a voltage,
and the computer measures its height at regular instants. Each measurement is
one **sample**. We load audio at **22050 samples per second**, so one 3-second
window is **66150 numbers**.

Each sample is signed: positive means pressure above rest, negative means below,
zero means silence. Librosa scales them to roughly -1.0 to +1.0. Real samples
from a Chipping Sparrow clip, at a loud moment:

```
+0.556, +0.006, -0.541, -0.288, +0.378, +0.494, -0.104, -0.535, ...
```

The alternation between positive and negative **is** the sound wave: how fast it
alternates is pitch, how big the swings are is loudness.

### 2.2 Every feature is computed from one window's own samples

For a window we cut its 3 seconds out of the recording and compute all seven
features from those 66150 samples alone. A window's start time is
`win_index * 3` seconds (window 0 is 0-3 s, window 1 is 3-6 s, and so on), which
is why `build_window_dataset.py` stores `win_index.npy`.

The result is one row per window in `features.csv`, in the **same order** as
`X.npy`, so row *i* of `features.csv` and row *i* of `X.npy` describe the same
window. That alignment is what makes the correlation possible.

---

## 3. The seven features

### Why these seven

They are chosen to cover the acoustic descriptors the literature uses for this
species pair, on the fast (within-window) timescale, and to be measurable with
librosa without hand-labelling:

- **Pitch and trill rate** are the two properties the literature actually names
  when separating Chipping Sparrow from Dark-eyed Junco (both sing a trill;
  the sparrow's is faster and drier).
- **Spectral shape** (centroid, bandwidth, rolloff, flatness) captures *timbre*,
  the "dry and mechanical versus musical and ringing" difference, which is hard
  to express as a single pitch number.

### Why loudness (RMS) was deliberately excluded

Loudness was measured in an earlier version and then **removed**. It reflects
microphone distance, recording gain and the recordist's equipment, not how the
bird sings, so it is a property of the **recording** rather than the species.

That makes it a confound risk: if one species happened to be recorded closer or
with more gain, a probe could separate the species by loudness while appearing to
have learned something about song. The data showed exactly that hazard, with a
median rms of about 0.02 for Chipping Sparrow against 0.01 for Dark-eyed Junco, a
two-fold difference that almost certainly reflects who recorded what.

Dropping it strengthens the conclusions: every correlation that remains is with a
bird-related property rather than a recording artefact.

### The table

| Feature | Units | What it measures | How it is computed |
|---|---|---|---|
| `pitch_hz` | Hz | fundamental frequency, how high or low the note is | `librosa.yin`, median over the window |
| `trill_rate_hz` | Hz (reps/s) | how fast elements repeat | autocorrelation peak of the onset-strength envelope |
| `onset_rate_per_s` | notes/s | how many note onsets per second | `librosa.onset.onset_detect`, count divided by duration |
| `spectral_centroid` | Hz | "brightness", the centre of mass of the spectrum | `librosa.feature.spectral_centroid`, mean |
| `spectral_bandwidth` | Hz | how spread out the frequencies are (narrow whistle vs wide buzz) | `librosa.feature.spectral_bandwidth`, mean |
| `spectral_rolloff` | Hz | frequency below which 85% of the energy sits | `librosa.feature.spectral_rolloff`, mean |
| `spectral_flatness` | 0 to 1 | tonality: 0 is pure tone, 1 is noise | `librosa.feature.spectral_flatness`, mean |

### An example of "computing a feature": RMS

RMS is no longer one of our features, but it is the clearest illustration of how
a single number is derived from 66150 raw samples.

You cannot just average the raw samples: they swing equally positive and
negative, so they cancel. On a real clip the plain mean was **-0.000014**,
essentially zero, which would make silence and loud song look identical.

RMS fixes this in three steps (read the name backwards):

1. **Square** every sample, so `-0.541` becomes `+0.293` and nothing cancels.
2. **Mean** the squared values: 0.007661.
3. **Root**: square root back to the original scale: **0.0875**.

That 0.0875 is the typical swing size, which is what the ear perceives as
loudness. Every other feature is derived from the same raw samples by a
different recipe, mostly via the spectrum rather than the waveform.

### The shared foundation: frames and the spectrogram

Four of the seven features (centroid, bandwidth, rolloff, flatness) are not
computed on the raw waveform but on its **spectrum**, so they share one
preparation step, the Short-Time Fourier Transform (STFT):

1. **Chop into overlapping frames.** The 66150 samples are cut into frames of
   **2048 samples (93 ms)**, starting a new frame every **512 samples (23 ms)**.
   A 3-second window gives **130 frames**. Short frames are used because a bird
   call changes over time; one spectrum for the whole 3 seconds would smear
   everything together.
2. **Fourier transform each frame.** This converts 2048 amplitude-over-time
   numbers into **1025 frequency bins**, telling you how much energy sits at each
   frequency. The bins span 0 to 11025 Hz, spaced **10.8 Hz** apart.
3. **The result is a grid**, 1025 frequencies by 130 time frames. That grid is
   the **spectrogram**: energy at every frequency at every moment.

Each spectral feature is then computed **once per frame** (giving 130 numbers)
and **averaged** over the frames to give the single value stored in
`features.csv`.

### How each feature is computed, step by step

**`pitch_hz`, via YIN (`librosa.yin`)**

Pitch is how fast the waveform repeats. YIN finds that repetition directly in the
samples: for each candidate lag, it compares the signal against a copy of itself
shifted by that lag. If the sound repeats every *P* samples, the shifted copy
matches almost perfectly at lag *P*, so the difference between them drops sharply
there. YIN computes that difference across all lags, normalises it, and takes the
first lag where it dips below a threshold. Then `pitch = sample rate / lag`.

We search only 500 to 11025 Hz, since bird song lives in that range, and we take
the **median** over the 130 frames so a few bad frames cannot distort the answer.

**`trill_rate_hz`, via onset-envelope autocorrelation**

This is not about the waveform repeating but about **notes** repeating, a much
slower rhythm, so it works on an envelope rather than the samples:

1. **Onset-strength envelope.** For each of the 130 frames, measure how much the
   spectrum's energy **increased** compared with the previous frame. A new note
   causes a sudden rise, so peaks in this series mark note starts. The series has
   **43.07 frames per second**.
2. **Autocorrelation.** Slide the envelope against a shifted copy of itself and,
   at each lag, sum the products. If notes repeat every *k* frames, the peaks line
   up at lag *k* and the sum is largest there.
3. **Convert to a rate:** `rate = frames per second / lag`.

This is where the known bug lives: `lag` must be a whole number, so the only
achievable rates are 43.07/1, 43.07/2, 43.07/3 and so on, which is exactly
43.07, 21.53, 14.36, 10.77, 8.61 Hz. See section 4.1.

**`onset_rate_per_s`**

Uses the same onset-strength envelope, but instead of looking for periodicity it
simply **counts the peaks**. Librosa keeps peaks that rise clearly above a local
moving average, so steady background noise is not counted. The rate is
`number of onsets / 3 seconds`.

**`spectral_centroid`, the "centre of mass" of the spectrum**

Per frame, take a weighted average of the bin frequencies, weighting each by how
much energy it holds:

```
centroid = sum(frequency_i * magnitude_i) / sum(magnitude_i)
```

If most energy sits in high bins the centroid is high, which we hear as bright or
sharp; if it sits low, the sound is dull or dark.

**`spectral_bandwidth`, the spread around that centre**

Per frame, an energy-weighted standard deviation of frequency about the centroid:

```
bandwidth = sqrt( sum(magnitude_i * (frequency_i - centroid)^2) / sum(magnitude_i) )
```

A pure whistle concentrates its energy in a few bins, giving a small bandwidth. A
harsh buzz spreads energy widely, giving a large one.

**`spectral_rolloff`, where the top edge of the sound sits**

Per frame, walk up the frequency bins accumulating energy until you have passed
**85%** of that frame's total. The frequency at which you cross is the rolloff.
It answers "below what frequency does nearly all the sound live", which is a
robust way to describe the upper edge without being thrown off by a single stray
high-frequency bin.

**`spectral_flatness`, tonality**

Per frame, divide the **geometric mean** of the bin magnitudes by their
**arithmetic mean**:

- If every bin holds a similar amount of energy (noise, a hiss), the two means are
  close, so the ratio approaches **1**, meaning flat.
- If one or two bins dominate (a pure tone), the geometric mean is dragged toward
  zero while the arithmetic mean is not, so the ratio approaches **0**, meaning
  tonal.

Your windows sit near 0, confirming these are clean whistled trills rather than
noisy sounds.

---

## 4. What the numbers look like

Measured over all 3199 windows (one window failed and is NaN in every column):

| Feature | min | median | max |
|---|---|---|---|
| pitch_hz | 490 | 4318 | 11025 |
| trill_rate_hz | 2.2 | 10.8 | 43.1 |
| onset_rate_per_s | 0.3 | 5.7 | 15.7 |
| spectral_centroid | 60 | 3895 | 7517 |
| spectral_bandwidth | 188 | 1210 | 3033 |
| spectral_rolloff | 66 | 4957 | 9213 |
| spectral_flatness | 0.00 | 0.00 | 0.40 |

A median pitch of about 4.3 kHz is plausible for these species, and tonality is
near zero, meaning the sounds are strongly tonal rather than noisy, which is
right for a whistled trill.

### Known measurement problems (read before trusting these)

Two are visible in the table above and must be fixed before the features are
citable:

1. **`trill_rate_hz` is quantized and clipped.** Both the 75th percentile and the
   maximum are exactly **43.07**, and both species have an identical median of
   10.77. The estimator picks an integer lag in a coarse frame-rate envelope, so
   values snap to a few fixed numbers and pile up at the boundary. Since trill
   rate is precisely the feature the literature says separates these species, an
   estimator that reports no difference is measuring badly, not revealing biology.
2. **Features are computed over the whole window, silence included.** A window
   that is half quiet has its pitch and centroid dragged toward the background.
   Frames should be energy-gated so only the vocalisation is measured.

A third check makes the point: these features barely separate the two species
(best AUC 0.62, most near 0.5) even though the embedding separates them at 97.9%.
A known answer that weak cannot validate anything downstream.

---

## 5. The dimension-to-feature table

`src/dim_feature_table.py` correlates all 1024 dimensions against all 7 features
across all windows.

### How a correlation is computed

For dimension *d* and feature *f*, we have one pair of numbers per window. Both
are standardised (subtract the mean, divide by the standard deviation), so the
sign says whether that window is above or below average. Multiply the two per
window and average:

- consistently both above or both below average, positive correlation
- consistently opposite, negative correlation
- no consistent pattern, near zero

Note this compares windows **against the average**, not against each other in
time order. There is no time sequence involved.

### How to read the strength

| \|corr\| | reading |
|---|---|
| 0.0 to 0.2 | essentially no relationship |
| 0.2 to 0.4 | weak |
| 0.4 to 0.6 | moderate |
| 0.6+ | strong |

### Outputs

- **`dim_feature_correlations.csv`**: one row per dimension, its correlation with
  each of the 7 features, plus `best_feature` (largest absolute correlation) and
  `best_abs_corr`. Sorted strongest first.
- **`feature_top_dims.csv`**: the reverse view, the top dimensions per feature.

**Important caveat on `best_feature`:** it is an unconditional `argmax`, so every
dimension receives a label even when all seven correlations are negligible. Read
it together with `best_abs_corr`, and treat anything below about 0.3 as
unassigned. "dim731 -> pitch_hz" at 0.18 does not mean dim731 tracks pitch; it
means pitch was the least-weak of seven weak options.

---

## 6. What the results say

### Nothing is a clean feature detector

The strongest correlation anywhere is **0.46** (dim247 with spectral centroid).
The distribution of each dimension's best match:

| best \|corr\| | dimensions |
|---|---|
| 0.0 to 0.1 | 148 |
| 0.1 to 0.2 | 590 |
| 0.2 to 0.3 | 244 |
| 0.3 to 0.4 | 37 |
| 0.4 to 0.5 | 5 |

**No dimension reaches 0.5 with any feature**, and **755 of 1024 fall below 0.2
with every feature**. So there is no dimension you can honestly call "the pitch
dimension". This is consistent with the distributed encoding found by SHAP.

### The strongest dimension per feature

| Feature | strongest dim | corr |
|---|---|---|
| spectral_centroid | 247 | +0.46 |
| spectral_rolloff | 919 | +0.41 |
| spectral_bandwidth | 794 | -0.41 |
| onset_rate_per_s | 611 | +0.37 |
| trill_rate_hz | 93 | +0.34 |
| spectral_flatness | 842 | +0.23 |
| pitch_hz | 101 | +0.22 |

Spectral shape is the best-represented family, which fits the timbre difference
between a dry sparrow trill and a musical junco trill.

### The loop is not closed yet

The probe's most discriminative dimensions (731, 527, 922, 299, 380) each
correlate only **0.11 to 0.21** with their best feature. So we cannot yet say
"the species are separated by trill rate": the dimensions that separate them do
not individually track any measured feature.

Two explanations remain open, and the current data cannot distinguish them:

1. BirdNET encodes something these seven classical descriptors do not capture, or
2. the measurements are too crude to detect the link (see section 4).

Given the trill-rate bug, cause 2 is certainly contributing. **These results are
provisional.**

---

## 7. How to use the numbers

### Look up one window

```python
import pandas as pd
F = pd.read_csv("datasets/window_dataset/test/features.csv")
F.iloc[425]      # every measured feature for test window 425
```

Row *i* aligns with `X.npy` row *i*, `groups.npy[i]` (the recording) and
`win_index.npy[i]` (its position, start = `win_index * 3` seconds).

### Look up one dimension

```python
tab = pd.read_csv("results/dim_feature_table/dim_feature_correlations.csv")
tab[tab.dim == 731]          # its correlation with every feature
```

### Find where a feature lives

```python
top = pd.read_csv("results/dim_feature_table/feature_top_dims.csv")
top[top.feature == "trill_rate_hz"]     # dimensions carrying trill rate most
```

### Confirm a dimension by listening

Correlation alone is weak evidence. Pull the real clips that most and least
activate a dimension and listen to what differs:

```sh
python src/extract_dim_clips.py --dim 731 --n 5
```

### Reproduce the table

```sh
python src/measure_features.py        # writes features.csv for both splits
python src/dim_feature_table.py       # writes the correlation tables
```

---

## 8. What to fix next

In priority order, because everything downstream depends on the known answer
being trustworthy:

1. **Fix `trill_rate_hz`**: interpolate the autocorrelation peak (or use
   spectrogram periodicity) instead of taking a coarse integer lag.
2. **Energy-gate the frames** so pitch and spectral features are measured on the
   song, not on the silence around it.
3. **Re-check separability**: the improved features should separate the two
   species clearly (AUC well above 0.5) before the correlations mean anything.
4. **Switch to multi-dimensional decoding**: predict each feature from all 1024
   dimensions together (ridge regression, report R squared). Given a distributed
   code, single-dimension correlation is the weakest possible test, and a feature
   can be strongly decodable from the combination even when no single dimension
   correlates.
5. **Causal validation**: manipulate the audio (slow the trill, shift the pitch),
   re-embed, and check the dimension moves. That upgrades correlation to evidence
   of a causal relationship.
