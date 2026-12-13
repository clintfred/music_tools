# Generate Click (`generate_click.py`)

Generate a clean, time-aligned click-only audio track from a backing track.

## Features

- **Source-click extraction:** Automatically detects if the input track already contains a click (including split stereo click/guide channels), tracks the beat positions dynamically, samples the clean click sound(s) directly from the source (stripping spoken guide voice and music bleed), and renders a click-only track with the exact same sample rate and duration as the original.
- **Music beat-tracking fallback:** If no click is present in the source track, detects the tempo and beat positions using `librosa` dynamic beat tracking and generates a synthesized click-only track aligned to the music.
- **Accents:** Preserves downbeat accents only if present in the source material, or adds a downbeat accent when `--accent` is passed.
- **Output naming:** Writes `<song_name>_click.wav` in the same directory as the input by default, or to a custom path via `-o`/`--output`.

## Usage

```bash
uv run generate_click/generate_click.py "My Song.mp3"
```

### Options

- `-o, --output <path>`: Custom output path (supports `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg` via `ffmpeg`).
- `--bpm <float>`: Override auto-detected BPM.
- `--fixed-tempo`: Use a constant BPM grid instead of dynamic beat tracking when a source click is present.
- `--channel {auto,left,right,center,mono}`: Channel to inspect for a source click (default: `auto`).
- `--accent`, `--downbeat`: Add a downbeat accent even if the source track has no accented click.
- `--time-sig <N/D>`: Time signature for `--accent` downbeats (default: `4/4`).

## Tests

```bash
uv run generate_click/test_generate_click.py -v
```
