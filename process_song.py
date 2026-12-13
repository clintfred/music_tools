#!/usr/bin/env python3
"""Run click generation, label extraction and guitar isolation for one song folder.

Usage:
    process_song.py <song_dir> [--force] [--dry-run] [--reference TRACK]

<song_dir> holds the guitar tracks (*.m4a/*.mp3/*.wav, e.g. 05_O_Holy_Night_EG1.m4a).
Outputs (existing ones are skipped unless --force):
    <song_dir>/<name>-labels.txt
    <song_dir>/output_unique/<name>_click.wav
    <song_dir>/output_unique/...  (isolate_guitar_parts output)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
AUDIO_EXT = {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".mp4"}


def find_tracks(song_dir: Path) -> list[Path]:
    return sorted(
        p for p in song_dir.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXT
        and not p.stem.endswith(("_click", "_unique", "_aligned"))
    )


def run(cmd: list[str], dry: bool) -> None:
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    if not dry:
        subprocess.run([str(c) for c in cmd], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("song_dir", type=Path)
    ap.add_argument("--reference", help="Track filename used for click + labels (default: first track)")
    ap.add_argument("--force", action="store_true", help="Redo steps even if outputs exist")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without running")
    args = ap.parse_args()

    song_dir = args.song_dir.resolve()
    if not song_dir.is_dir():
        sys.exit(f"Not a directory: {song_dir}")
    tracks = find_tracks(song_dir)
    if not tracks:
        sys.exit(f"No audio tracks in {song_dir}")
    ref = song_dir / args.reference if args.reference else tracks[0]
    if not ref.exists():
        sys.exit(f"Reference track not found: {ref}")

    name = song_dir.name
    out_dir = song_dir / "output_unique"
    labels = song_dir / f"{name}-labels.txt"
    click = out_dir / f"{name}_click.wav"
    print(f"== {name}: {len(tracks)} tracks, reference {ref.name}")

    # 1. Labels from the spoken guide voice
    if labels.exists() and not args.force:
        print("  [skip] labels exist")
    else:
        run([TOOLS / "extract_labels.py", ref, "-o", labels], args.dry_run)

    # 2. Click track
    if click.exists() and not args.force:
        print("  [skip] click exists")
    else:
        if not args.dry_run:
            out_dir.mkdir(exist_ok=True)
        run(["uv", "run", TOOLS / "generate_click" / "generate_click.py", ref, "-o", click], args.dry_run)

    # 3. Isolate guitar parts (needs >= 2 tracks)
    if len(tracks) < 2:
        print("  [skip] isolate: need at least 2 tracks")
    elif (out_dir / f"{name}.aup").exists() and not args.force:
        print("  [skip] isolated parts exist")
    else:
        cmd = ["uv", "run", TOOLS / "isolate_guitar_parts" / "isolate_guitar_parts.py",
               "--input", song_dir, "--project-name", name]
        if labels.exists() or args.dry_run:
            cmd += ["--song-labels", labels]
        run(cmd, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
