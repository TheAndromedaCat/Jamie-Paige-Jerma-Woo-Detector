# Jermawoo detector

Recursively scan music folders for the Jermawoo sound effect using waveform correlation, pitch/time-scale spectral matching, and partial waveform matching.

## Setup

Python 3.10+ and FFmpeg on PATH are required. Install dependencies:

```sh
python -m pip install -r requirements.txt
```

Supply your own reference sample as `JERMA SCREAMS.wav` beside `jermawoo.py`, or use `--reference` to specify its location. The reference audio and generated results are not included in Git.

## Run

```sh
python jermawoo.py
```

Enter one folder per line, then a blank line to begin. Alternatively:

```sh
python jermawoo.py "D:/Music/Artist One" "D:/Music/Artist Two" --clips
python jermawoo.py "D:/Music" --reference "D:/Samples/jerma.wav" --output results/my_scan
```

All subfolders are included. Overlapping roots are deduplicated. Supported formats include WAV, MP3, FLAC, OGG, M4A, AAC, Opus, AIFF and WMA (subject to FFmpeg decoding support).

`--clips` exports review WAVs. `--sensitive` enables the experimental higher-recall detector, which can increase false positives. `--help` lists options.

Results include `scan.json` (raw detector evidence, candidates and errors) and `tracklist.txt` (candidate timestamps). Candidates require listening verification. The portable selector uses the tuned general thresholds, not the historical Jamie Paige-specific exceptions, manually rejected timestamps or Jamiepedia additions. It does not reproduce the curated compilation exactly.

## Repository layout

- `jermawoo.py`: public entry point.
- `scripts/`: detector modules, portable selection, and historical library-specific scan, review and video scripts. Historical scripts may require the original local paths and should be run from the repository root.
- `results/`: ignored local outputs.

The public entry point exports audio review clips, not the historical artwork video.
