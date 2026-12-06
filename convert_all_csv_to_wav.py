"""Convert every ESP32 CSV recording in the csv folder to a WAV file in the wav folder.

Run this file in PyCharm from the project folder (next to save_csv.py).
Existing WAV files are never overwritten, so it can be run again after each recording session.
Spaces in file names are replaced by underscores (table taps_001 -> table_taps_001).
"""

import csv
from pathlib import Path

import numpy as np
from scipy.io import wavfile

PROJECT_FOLDER = Path(__file__).resolve().parent
CSV_FOLDER = PROJECT_FOLDER / "csv"
WAV_FOLDER = PROJECT_FOLDER / "wav"
SAMPLE_RATE = 16000
SAMPLES_PER_RECORDING = 80000


def read_recording(csv_path):
    """Return the 80,000 PCM16 samples of one recording, ordered by start_sample."""
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: int(row["start_sample"]))
    samples = np.concatenate([np.array(row["pcm_s16"].split(), dtype=np.int16) for row in rows])
    if len(samples) != SAMPLES_PER_RECORDING:
        raise ValueError(f"{len(samples)} samples instead of {SAMPLES_PER_RECORDING}")
    if int(rows[0]["sample_rate_hz"]) != SAMPLE_RATE:
        raise ValueError(f"sample rate {rows[0]['sample_rate_hz']} Hz instead of {SAMPLE_RATE} Hz")
    return samples


def main():
    WAV_FOLDER.mkdir(exist_ok=True)
    converted = skipped = failed = 0
    for csv_path in sorted(CSV_FOLDER.glob("*.csv")):
        wav_path = WAV_FOLDER / (csv_path.stem.replace(" ", "_") + ".wav")
        if wav_path.exists():
            skipped += 1
            continue
        try:
            wavfile.write(wav_path, SAMPLE_RATE, read_recording(csv_path))
            print(f"Converted - {wav_path.name}")
            converted += 1
        except (ValueError, KeyError, csv.Error, OSError) as error:
            print(f"Failed - {csv_path.name} - {error}")
            failed += 1
    print(f"\nConverted {converted}, already existed {skipped}, failed {failed}.")
    print(f"WAV folder - {WAV_FOLDER}")


if __name__ == "__main__":
    main()
