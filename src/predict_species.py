"""
predict_species.py
==================
Phase 0 sanity check: does BirdNET actually recognise a candidate species?

Path 2 only works on species BirdNET already identifies confidently, so before
committing to any X / Y / Z choice we run BirdNET's classifier on a candidate
recording and look at the top predicted species + confidence.

Usage
-----
    python src/predict_species.py --input "data/audio/XC727826_BlueMockingbird.mp3"

Writes outputs/<name>_predictions.csv and prints the highest-confidence rows.
"""

import _quiet_tf  # noqa: F401  -- sets TF env vars; must precede `import birdnet`

import argparse
from pathlib import Path

import birdnet


def main():
    parser = argparse.ArgumentParser(description="Run BirdNET species prediction.")
    parser.add_argument("--input", required=True, help="Audio file to classify.")
    parser.add_argument("--out", default="outputs", help="Output folder for the CSV.")
    args = parser.parse_args()

    audio_path = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading BirdNET v2.4 acoustic model...")
    model = birdnet.load("acoustic", "2.4", "tf")

    print(f"Predicting species in: {audio_path.name}")
    predictions = model.predict(str(audio_path))

    csv_path = out_dir / f"{audio_path.stem}_predictions.csv"
    predictions.to_csv(str(csv_path))
    print(f"Wrote predictions -> {csv_path}\n")

    # Print the strongest detections so we can eyeball recognisability.
    # Columns: input, start_time, end_time, species_name, confidence
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) == len(header):
                rows.append(dict(zip(header, parts)))

    conf_key = next((k for k in (header if rows else []) if "conf" in k.lower()), None)
    if conf_key:
        rows.sort(key=lambda r: float(r.get(conf_key, 0) or 0), reverse=True)

    print("Top detections:")
    for r in rows[:10]:
        print("  " + " | ".join(f"{k}={v}" for k, v in r.items()))
    if not rows:
        print("  (no detections parsed - open the CSV directly)")


if __name__ == "__main__":
    main()
