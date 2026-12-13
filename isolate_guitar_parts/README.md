# Isolate Guitar Parts

Standalone CLI tool to sample-align multi-track guitar recordings, isolate unique parts per track using shared-reference spectral masking, detect Audacity region labels, and generate an Audacity 2.4.2 `.aup` session for reviewing and practicing parts.

## Files

- `isolate_guitar_parts.py`: Standalone `uv` script (`requires-python >=3.11,<3.13`).
- `test_isolate_guitar_parts.py`: Unit and end-to-end CLI test suite.

## Usage

```bash
uv run isolate_guitar_parts.py \
  --input /path/to/raw_tracks \
  --song-labels /path/to/song-labels.txt
```

Common options:
- `--click-channel {mix,left,right}`: Channel used for click-track cross-correlation (default: `mix`).
- `--trim-click-sec <sec>`: Trim count-in from the start after alignment (default: `0.0`).
- `--mute-click-channel`: Silence `left` or `right` click channel after alignment.
- `--merge-gap-sec <sec>`: Merge adjacent unique regions separated by less than this gap (default: `5.0`).
- `--no-coherent-cancel`: Disable phase-coherent STFT subtraction (useful for non-phase-aligned room mics).
- `--project-name <name>`: Override the `.aup`/`.lof` base filename (defaults to the `--input` directory name).
- `--export-compressed`: Also export 320 kbps `.mp3` and `.m4a` files (requires `ffmpeg`).

## Outputs (`<input>/output_unique` by default)

- `<song_name>.aup` (and `<song_name>.lof` fallback, where `<song_name>` defaults to the input directory name):
  1. `Song Sections` label track (if `--song-labels` is provided)
  2. `<stem> Unique` (unmuted) paired with `<stem> Labels`
  3. `Shared Backing` (`shared_backing.wav`, muted by default at `gain=0.7` for practice)
  4. `<stem> Aligned` (muted by default for A/B comparison)
- `<stem>_unique_labels.txt`: Tab-separated Audacity label files.

## Running Tests

```bash
uv run test_isolate_guitar_parts.py
```
