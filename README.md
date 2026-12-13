# Music Tools

Collection of standalone CLI audio/music tools (runnable with `uv`).

## Tools

- `extract_labels.py`: Extract an Audacity label track (`.txt`) from a song with a spoken guide voice using `faster-whisper` and optional click-track BPM grid snapping.
- `generate_click/`: Generate a clean, time-aligned click-only track (`<song_name>_click.wav`) from a backing track, extracting the source click if present or beat-tracking the music if not. See [`generate_click/README.md`](generate_click/README.md) for details.
- `isolate_guitar_parts/`: Sample-align multi-track guitar recordings, isolate unique parts per track using shared-reference spectral masking, detect Audacity region labels, and generate an Audacity `.aup` session. See [`isolate_guitar_parts/README.md`](isolate_guitar_parts/README.md) for details.
