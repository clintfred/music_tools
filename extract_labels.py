#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "faster-whisper>=1.1.0",
#     "av<17.0.0",
#     "numpy>=1.26.0",
# ]
# ///
"""Extract an Audacity label track (.txt) from a song with a spoken guide voice.

Uses ffmpeg for audio decoding/channel selection, faster-whisper for word-level
speech timestamps, and optional click-track BPM detection to snap cues cleanly
to the bar grid.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


def ensure_dependencies() -> None:
    """Verify faster_whisper and numpy are importable; hint to use uv if not."""
    try:
        import faster_whisper  # noqa: F401
        import numpy  # noqa: F401
        return
    except ImportError:
        pass

    script = Path(__file__).name
    sys.stderr.write(
        "Missing Python dependencies (faster-whisper, numpy).\n"
        "Run this script with uv (handles dependencies automatically):\n\n"
        f"  uv run {script} <audio_file>\n\n"
        "Or make it executable (chmod +x) and run it directly:\n\n"
        f"  ./{script} <audio_file>\n"
    )
    sys.exit(1)


np = None  # populated after ensure_dependencies()
WhisperModel = None  # populated after ensure_dependencies()


GUIDE_PROMPT = (
    "One, two, Intro, two, three, four. Verse 1. Pre-Chorus. Chorus 1. "
    "Turnaround. Verse 2. Chorus 2. Interlude. Bridge. Breakdown. Build. "
    "Drums in. Hits. Tag. Outro. Ending."
)

NUMBER_WORDS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "1": "1",
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
}

# Ordered longest/most-specific phrases first
MAJOR_PATTERNS: List[Tuple[Tuple[str, ...], str, bool]] = [
    # (token_tuple, canonical_label, takes_optional_number)
    (("pre", "chorus"), "Pre-Chorus", True),
    (("prechorus",), "Pre-Chorus", True),
    (("post", "chorus"), "Post-Chorus", True),
    (("postchorus",), "Post-Chorus", True),
    (("turn", "around"), "Turnaround", False),
    (("turnaround",), "Turnaround", False),
    (("intro",), "Intro", False),
    (("verse",), "Verse", True),
    (("chorus",), "Chorus", True),
    (("interlude",), "Interlude", False),
    (("instrumental",), "Instrumental", False),
    (("solo",), "Solo", False),
    (("bridge",), "Bridge", True),
    (("refrain",), "Refrain", True),
    (("tag",), "Tag", True),
    (("vamp",), "Vamp", False),
    (("outro",), "Outro", False),
    (("ending",), "Ending", False),
]

DYNAMIC_PATTERNS: List[Tuple[Tuple[str, ...], str, bool]] = [
    (("break", "down"), "Breakdown", False),
    (("breakdown",), "Breakdown", False),
    (("drums", "in"), "Drums in", False),
    (("drums", "and"), "Drums in", False),  # common Whisper mishear of "drums in"
    (("all", "in"), "All in", False),
    (("full", "band"), "Full band", False),
    (("band", "out"), "Band out", False),
    (("half", "time"), "Half time", False),
    (("double", "time"), "Double time", False),
    (("key", "change"), "Key change", False),
    (("a", "cappella"), "A cappella", False),
    (("acapella",), "A cappella", False),
    (("build",), "Build", False),
    (("building",), "Build", False),
    (("hits",), "Hits", False),
    (("drums",), "Drums", False),
    (("softly",), "Softly", False),
    (("quietly",), "Quietly", False),
    (("swell",), "Swell", False),
]


@dataclass
class WordToken:
    text: str
    norm: str
    start: float
    end: float
    prob: float


@dataclass
class Cue:
    label: str
    start: float
    end: float
    first_word_end: float
    prob: float
    is_major: bool
    snapped_time: Optional[float] = None
    bar: Optional[int] = None
    beat: Optional[float] = None


def clean_token(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def run_ffmpeg_decode(input_path: Path, tmp_dir: Path, channel_mode: str) -> Tuple[Path, str, float]:
    """Decode audio to 16 kHz mono WAV, auto-detecting split click/guide channels."""
    if not shutil.which("ffmpeg"):
        sys.stderr.write("Error: ffmpeg is not installed or not on PATH.\n")
        sys.exit(1)

    chosen = channel_mode
    if channel_mode == "auto":
        # Check stereo panning during the first 4 seconds (where count-in/click usually plays)
        left_wav = tmp_dir / "intro_L.wav"
        right_wav = tmp_dir / "intro_R.wav"
        probe = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-t", "4", "-i", str(input_path),
                "-filter_complex", "[0:a]pan=mono|c0=c0[L];[0:a]pan=mono|c0=c1[R]",
                "-map", "[L]", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(left_wav),
                "-map", "[R]", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(right_wav),
            ],
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0 and left_wav.exists() and right_wav.exists():
            l_sig = read_wav_mono(left_wav)[0]
            r_sig = read_wav_mono(right_wav)[0]
            l_rms = float(np.sqrt(np.mean(l_sig ** 2)) + 1e-9)
            r_rms = float(np.sqrt(np.mean(r_sig ** 2)) + 1e-9)
            diff_db = 20.0 * np.log10(l_rms / r_rms)
            if diff_db > 10.0:
                chosen = "left"
            elif diff_db < -10.0:
                chosen = "right"
            else:
                chosen = "center"
        else:
            chosen = "mono"

    out_wav = tmp_dir / "guide_16k.wav"
    af_map = {
        "left": ["-af", "pan=mono|c0=c0"],
        "right": ["-af", "pan=mono|c0=c1"],
        "center": ["-ac", "1"],
        "mono": ["-ac", "1"],
    }
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(input_path),
        *af_map[chosen],
        "-ar", "16000", "-acodec", "pcm_s16le", str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    audio, sr = read_wav_mono(out_wav)
    duration = len(audio) / sr
    return out_wav, chosen, duration


def read_wav_mono(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sr


def detect_click_bpm(wav_path: Path) -> Optional[Tuple[float, float]]:
    """Estimate constant BPM and first-beat anchor t0 from click transients.

    Sweeps 60..180 BPM across a 2 ms max-pooled high-frequency transient envelope.
    Returns (bpm, t0) or None if no reliable click grid is found.
    """
    audio, sr = read_wav_mono(wav_path)
    if len(audio) < sr * 5:
        return None

    # Second-order difference emphasizes sharp click transients over tonal music
    hp = np.abs(np.diff(audio, n=2))
    hop = max(1, int(0.002 * sr))  # 2 ms bins (500 Hz)
    n_bins = len(hp) // hop
    if n_bins < 500:
        return None
    env = hp[: n_bins * hop].reshape(n_bins, hop).max(axis=1)
    env_sr = sr / hop

    # Find initial click transient in the first 2.5 seconds
    intro = env[: int(2.5 * env_sr)]
    thresh = max(0.05, float(np.percentile(intro, 99.0)) * 0.4)
    hits = np.where(intro > thresh)[0]
    if len(hits) == 0:
        return None
    p0 = int(hits[0])
    p0 = p0 + int(np.argmax(env[p0 : min(len(env), p0 + 10)]))
    t0 = p0 / env_sr

    # Dilate envelope by +-4 ms (+-2 bins) for timing jitter tolerance
    padded = np.pad(env, 2, mode="edge")
    env_dil = np.lib.stride_tricks.sliding_window_view(padded, 5).max(axis=1)
    dur = len(env) / env_sr

    def grid_score(bpm: float, anchor: float) -> float:
        step = 60.0 / bpm
        idx = (np.arange(anchor, dur - 0.1, step) * env_sr).astype(int)
        idx = idx[(idx >= 0) & (idx < len(env_dil))]
        if len(idx) < 8:
            return 0.0
        return float(env_dil[idx].mean())

    # Full coarse sweep 60..180 BPM in 0.5 BPM steps
    best_bpm = 120.0
    best_score = -1.0
    for bpm in np.arange(60.0, 180.5, 0.5):
        sc = grid_score(float(bpm), t0)
        if sc > best_score:
            best_score = sc
            best_bpm = float(bpm)

    # Fine-tune to 0.05 BPM around the peak
    fine_bpm = best_bpm
    fine_score = best_score
    for bpm in np.linspace(max(58.0, best_bpm - 0.5), min(182.0, best_bpm + 0.5), 21):
        sc = grid_score(float(bpm), t0)
        if sc > fine_score:
            fine_score = sc
            fine_bpm = float(bpm)

    # Prefer exact half-integer BPM if within 0.15 BPM and score is within 2%
    rounded = round(fine_bpm * 2.0) / 2.0
    if abs(fine_bpm - rounded) <= 0.15 and grid_score(rounded, t0) >= fine_score * 0.98:
        fine_bpm = rounded

    # Sanity check: ensure grid peaks stand meaningfully above background envelope
    baseline = float(np.mean(env_dil)) + 1e-9
    if fine_score / baseline < 1.35:
        return None

    return fine_bpm, t0


def transcribe_words(
    wav_path: Path,
    model_name: str,
    device: str,
) -> List[WordToken]:
    """Run faster-whisper and return a flat list of WordTokens."""
    use_device = device
    compute_type = "int8"
    if device == "auto":
        use_device = "cpu"
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                use_device = "cuda"
                compute_type = "float16"
        except Exception:
            use_device = "cpu"
    elif device == "cuda":
        compute_type = "float16"

    try:
        model = WhisperModel(model_name, device=use_device, compute_type=compute_type)
    except Exception:
        if use_device == "cuda":
            model = WhisperModel(model_name, device="cpu", compute_type="int8")
        else:
            raise

    segments, _ = model.transcribe(
        str(wav_path),
        language="en",
        word_timestamps=True,
        vad_filter=False,
        initial_prompt=GUIDE_PROMPT,
        condition_on_previous_text=False,
        no_speech_threshold=0.95,
        beam_size=5,
    )

    tokens: List[WordToken] = []
    for seg in segments:
        for w in seg.words or []:
            norm = clean_token(w.word)
            if norm:
                tokens.append(
                    WordToken(
                        text=w.word.strip(),
                        norm=norm,
                        start=float(w.start),
                        end=float(w.end),
                        prob=float(w.probability),
                    )
                )
    return tokens


def extract_cues(tokens: List[WordToken], detail: str) -> List[Cue]:
    """Parse spoken guide cues out of the transcribed word stream."""
    patterns = list(MAJOR_PATTERNS)
    if detail == "all":
        patterns.extend(DYNAMIC_PATTERNS)

    major_labels = {p[1] for p in MAJOR_PATTERNS}
    cues: List[Cue] = []
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        matched = False

        # Common Whisper confusion: "First 3" -> "Verse 3"
        if tok.norm == "first" and i + 1 < n and tokens[i + 1].norm in NUMBER_WORDS:
            if tokens[i + 1].start - tok.end < 0.8:
                num = NUMBER_WORDS[tokens[i + 1].norm]
                cues.append(
                    Cue(
                        label=f"Verse {num}",
                        start=tok.start,
                        end=tokens[i + 1].end,
                        first_word_end=tok.end,
                        prob=max(tok.prob, tokens[i + 1].prob),
                        is_major=True,
                    )
                )
                i += 2
                continue

        for seq, canonical, takes_num in patterns:
            seq_len = len(seq)
            if i + seq_len > n:
                continue
            window = tokens[i : i + seq_len]
            if tuple(t.norm for t in window) != seq:
                continue
            # Ensure multi-word cues are spoken consecutively
            if seq_len > 1 and any(
                window[k + 1].start - window[k].end > 0.8 for k in range(seq_len - 1)
            ):
                continue

            cue_start = window[0].start
            cue_end = window[-1].end
            cue_prob = max(t.prob for t in window)
            label = canonical
            consumed = seq_len

            if takes_num and i + seq_len < n:
                nxt = tokens[i + seq_len]
                if nxt.norm in NUMBER_WORDS and (nxt.start - cue_end) < 0.8:
                    # Don't consume count-in numbers like "Intro, two, three, four"
                    label = f"{canonical} {NUMBER_WORDS[nxt.norm]}"
                    cue_end = nxt.end
                    cue_prob = max(cue_prob, nxt.prob)
                    consumed += 1

            # Filter out repeated hallucination loops (0-duration or ultra-rapid duplicate words)
            if cues and cues[-1].label == label and (cue_start - cues[-1].start) < 2.0:
                i += consumed
                matched = True
                break

            cues.append(
                Cue(
                    label=label,
                    start=cue_start,
                    end=cue_end,
                    first_word_end=window[0].end,
                    prob=cue_prob,
                    is_major=(canonical in major_labels),
                )
            )
            i += consumed
            matched = True
            break

        if not matched:
            i += 1

    return cues


def snap_cues_to_grid(
    cues: List[Cue],
    bpm: Optional[float],
    t0: float,
    align: str,
) -> None:
    """Snap cues to the musical bar/beat grid and apply announce vs. section alignment."""
    if bpm is None:
        for c in cues:
            c.snapped_time = c.start
        return

    beat_dur = 60.0 / bpm
    bar_dur = 4.0 * beat_dur

    for c in cues:
        # Whisper sometimes pads `start` early after silence/music; the first word's
        # `end` sits tightly after the spoken word. Estimate onset from the first word.
        span = c.first_word_end - c.start
        est_onset = max(c.start, c.first_word_end - 0.55) if span > 0.7 else c.start
        if c.is_major:
            # Major section announcements almost always land on Beat 1 of a bar.
            bar_idx = round((est_onset - t0) / bar_dur)
            bar_time = max(0.0, t0 + bar_idx * bar_dur)
            # Only snap to Bar Beat 1 if it lies reasonably close to the spoken span
            if (c.start - 0.8) <= bar_time <= (c.first_word_end + 0.6):
                snapped = bar_time
                c.bar = bar_idx + 1
                c.beat = 1.0
            else:
                beat_idx = round((est_onset - t0) / beat_dur)
                snapped = max(0.0, t0 + beat_idx * beat_dur)
                c.bar = (beat_idx // 4) + 1
                c.beat = float((beat_idx % 4) + 1)
        else:
            beat_idx = round((est_onset - t0) / beat_dur)
            snapped = max(0.0, t0 + beat_idx * beat_dur)
            c.bar = (beat_idx // 4) + 1
            c.beat = float((beat_idx % 4) + 1)

        if align == "section":
            snapped += bar_dur
            if c.bar is not None:
                c.bar += 1

        c.snapped_time = snapped


def deduplicate_and_number(cues: List[Cue], bpm: Optional[float], number_repeats: bool) -> List[Cue]:
    """Remove duplicate cues landing too close together and optionally number repeats."""
    min_gap = max(3.5, 1.8 * (240.0 / bpm)) if bpm else 3.5
    deduped: List[Cue] = []
    for c in cues:
        t = c.snapped_time if c.snapped_time is not None else c.start
        if deduped:
            prev_t = deduped[-1].snapped_time if deduped[-1].snapped_time is not None else deduped[-1].start
            if c.label == deduped[-1].label and abs(t - prev_t) < min_gap:
                continue
        deduped.append(c)

    if number_repeats:
        counts: dict[str, int] = {}
        for c in deduped:
            counts[c.label] = counts.get(c.label, 0) + 1
        seen: dict[str, int] = {}
        for c in deduped:
            # Number unnumbered labels that repeat 2+ times (skip already-numbered labels)
            if counts[c.label] >= 2 and not re.search(r"\d+$", c.label):
                seen[c.label] = seen.get(c.label, 0) + 1
                c.label = f"{c.label} {seen[c.label]}"

    return deduped


def detect_warnings(cues: List[Cue], bpm: Optional[float], duration: float) -> List[str]:
    """Flag likely missed cues (e.g., loud chorus/bridge masking a repeat or ending)."""
    warnings: List[str] = []
    if not cues:
        warnings.append("No guide cues were detected. Try --model medium.en or --dump-transcript.")
        return warnings

    # Check for skipped repeats in consecutive numbered runs of the same base section
    if bpm is not None:
        bar_dur = 240.0 / bpm
        groups: dict[str, List[Cue]] = {}
        for c in cues:
            base = re.sub(r"\s+\d+$", "", c.label)
            groups.setdefault(base, []).append(c)
        for base, items in groups.items():
            if len(items) < 3 or any(x.bar is None for x in items):
                continue
            bar_diffs = [items[k + 1].bar - items[k].bar for k in range(len(items) - 1)]
            med_step = int(np.median(bar_diffs))
            if med_step <= 0:
                continue
            for k, d in enumerate(bar_diffs):
                if d == 2 * med_step:
                    miss_bar = items[k].bar + med_step
                    miss_t = (items[k].snapped_time or items[k].start) + med_step * bar_dur
                    warnings.append(
                        f"Possible missed '{base}' cue around Bar {miss_bar} ({format_mmss(miss_t)}) "
                        f"between '{items[k].label}' and '{items[k + 1].label}'."
                    )

    last_t = cues[-1].snapped_time if cues[-1].snapped_time is not None else cues[-1].start
    has_ending = any(
        c.label.lower().startswith(("ending", "outro")) for c in cues[-2:]
    )
    if not has_ending and (duration - last_t) > 6.0:
        warnings.append(
            f"No 'Ending' or 'Outro' detected; track continues {duration - last_t:.1f}s after "
            f"last cue ({format_mmss(last_t)}). Check the end in Audacity."
        )

    return warnings


def format_mmss(seconds: float) -> str:
    mins = int(seconds // 60)
    rem = seconds - mins * 60
    return f"{mins}:{rem:06.3f}"


def write_audacity_labels(cues: List[Cue], output_path: Path, mode: str, duration: float) -> None:
    lines: List[str] = []
    for idx, c in enumerate(cues):
        start = c.snapped_time if c.snapped_time is not None else c.start
        if mode == "regions":
            if idx + 1 < len(cues):
                end = cues[idx + 1].snapped_time if cues[idx + 1].snapped_time is not None else cues[idx + 1].start
            else:
                end = duration
            end = max(start, end)
        else:
            end = start
        lines.append(f"{start:.6f}\t{end:.6f}\t{c.label}")

    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def process_file(audio_path: Path, output_path: Path, args: argparse.Namespace) -> None:
    print(f"\n==> Processing: {audio_path}")
    with tempfile.TemporaryDirectory(prefix="extract_labels_") as tmp:
        tmp_dir = Path(tmp)
        wav_path, channel_used, duration = run_ffmpeg_decode(audio_path, tmp_dir, args.channel)
        print(f"    Duration: {format_mmss(duration)} | Channel: {channel_used}")

        bpm: Optional[float] = None
        t0 = 0.0
        if args.bpm == "none":
            print("    BPM snap: disabled")
        elif args.bpm == "auto":
            detected = detect_click_bpm(wav_path)
            if detected:
                bpm, t0 = detected
                print(f"    Detected click grid: {bpm:.2f} BPM (bar 1 anchor {t0:.3f}s)")
            else:
                print("    Detected click grid: none (using raw Whisper timestamps)")
        else:
            bpm = float(args.bpm)
            detected = detect_click_bpm(wav_path)
            t0 = detected[1] if detected else 0.0
            print(f"    Manual BPM: {bpm:.2f} (bar 1 anchor {t0:.3f}s)")

        print(f"    Transcribing with faster-whisper ({args.model})...")
        tokens = transcribe_words(wav_path, args.model, args.device)

        if args.dump_transcript:
            print("    --- Raw Whisper words ---")
            for tk in tokens:
                print(f"      {tk.start:7.3f} - {tk.end:7.3f} ({tk.prob:.2f}) {tk.text}")

        cues = extract_cues(tokens, args.detail)
        # Drop end-of-file silence hallucinations (<2s before track end)
        cues = [c for c in cues if c.start < max(0.0, duration - 2.0)]
        snap_cues_to_grid(cues, bpm, t0, args.align)
        cues = deduplicate_and_number(cues, bpm, args.number_repeats)
        write_audacity_labels(cues, output_path, args.mode, duration)

        print(f"\n    {'Time':<10} {'Bar':>5}  {'Label'}")
        print(f"    {'-'*10} {'-'*5}  {'-'*20}")
        for c in cues:
            t = c.snapped_time if c.snapped_time is not None else c.start
            bar_str = f"{c.bar}" if c.bar is not None else "-"
            print(f"    {format_mmss(t):<10} {bar_str:>5}  {c.label}")

        warnings = detect_warnings(cues, bpm, duration)
        if warnings:
            print("\n    Notes:")
            for w in warnings:
                print(f"      - {w}")

        print(f"\n    Wrote {len(cues)} labels to: {output_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract an Audacity label track (.txt) from a track with a spoken guide voice."
    )
    p.add_argument(
        "audio_files",
        nargs="+",
        type=Path,
        help="One or more input audio files (.m4a, .mp3, .wav, etc.).",
    )
    p.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output label file path (single input file only; default: <stem>-labels.txt).",
    )
    p.add_argument(
        "--detail",
        choices=["major", "all"],
        default="major",
        help="Include only major song sections (default) or dynamic cues too.",
    )
    p.add_argument(
        "--mode",
        choices=["points", "regions"],
        default="points",
        help="Audacity point labels (default) or spanned region labels.",
    )
    p.add_argument(
        "--align",
        choices=["announce", "section"],
        default="announce",
        help="Place labels where the guide announces them (default) or +1 bar at section start.",
    )
    p.add_argument(
        "--bpm",
        default="auto",
        help="Tempo for beat-grid snapping: 'auto' (default), a number (e.g. 117), or 'none'.",
    )
    p.add_argument(
        "--channel",
        choices=["auto", "center", "left", "right", "mono"],
        default="auto",
        help="Audio channel to transcribe (default: auto-detects split Left/Right vs centered).",
    )
    p.add_argument(
        "--model",
        default="small.en",
        help="Whisper model name or local path (default: small.en; e.g. tiny.en, base.en, medium.en).",
    )
    p.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device (default: auto).",
    )
    p.add_argument(
        "--number-repeats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Number repeated unnumbered sections like Bridge 1, Bridge 2 (default: enabled).",
    )
    p.add_argument(
        "--dump-transcript",
        action="store_true",
        help="Print raw word-level Whisper transcript for debugging.",
    )
    return p


def main() -> None:
    global np, WhisperModel
    parser = build_parser()
    args = parser.parse_args()

    if args.output and len(args.audio_files) > 1:
        parser.error("-o/--output can only be used with a single input audio file.")

    ensure_dependencies()
    import numpy as _np
    from faster_whisper import WhisperModel as _WhisperModel
    np = _np
    WhisperModel = _WhisperModel

    for audio in args.audio_files:
        if not audio.exists():
            sys.stderr.write(f"Error: file not found: {audio}\n")
            sys.exit(1)
        out = args.output if args.output else audio.with_name(f"{audio.stem}-labels.txt")
        process_file(audio, out, args)


if __name__ == "__main__":
    main()
