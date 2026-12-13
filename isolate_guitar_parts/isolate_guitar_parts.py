#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "numpy",
#     "scipy",
#     "librosa",
#     "soundfile",
#     "pydub",
# ]
# ///
"""Isolate unique guitar parts across multi-track recordings.

Takes a directory of raw, nearly-aligned multi-track audio files containing a
shared click track, sample-aligns them via cross-correlation, optionally removes
the click track, isolates unique parts per track using shared-reference Wiener
spectral masking, applies noise gating and peak normalization, detects active
unique regions for Audacity label tracks, and builds both an Audacity 2.4.2
`.aup` project and a `.lof` file list.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fnmatch
import os
import re
import shutil
import sys
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import ndimage, signal

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"pydub\..*")
    from pydub import AudioSegment

SAMPLE_RATE = 44100
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
SKIP_PATTERNS = ("*_unique.*", "*_aligned.*", "*_labels.txt", "shared_backing.*")
N_FFT = 2048
HOP_LENGTH = 512
EPSILON = 1e-10
AUDACITY_BLOCK_MAX_SAMPLES = 262144
AUDACITY_INT24_FORMAT = 262145


@dataclass
class Region:
    """Detected active audio region in seconds with peak level in dBFS."""

    start_sec: float
    end_sec: float
    peak_db: float
    label: str


@dataclass
class TrackSummary:
    """Processing summary metrics for a single track."""

    stem: str
    filename: str
    shift_samples: int
    shift_ms: float
    regions: list[Region]


def natural_sort_key(filename: str) -> list[int | str]:
    """Return a natural-sort key casting numeric substrings to integers."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", filename.lower())]


def sanitize_project_name(name: str) -> str:
    """Sanitize a song/project name for use in Audacity .aup and _data paths."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return cleaned or "guitar_session"


def format_mm_ss(seconds: float) -> str:
    """Format seconds as MM:SS."""
    total_sec = max(0, int(round(seconds)))
    minutes, secs = divmod(total_sec, 60)
    return f"{minutes:02d}:{secs:02d}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Sample-align multi-track recordings via click track, isolate unique "
            "musical parts per track via shared-reference spectral masking, and "
            "generate Audacity labels and a 2.4.2 .aup project."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the directory containing the raw audio tracks.",
    )
    parser.add_argument(
        "--output",
        default=None,
        type=Path,
        help="Path to save aligned tracks, unique tracks, labels, and .aup project (default: <input>/output_unique).",
    )
    parser.add_argument(
        "--align-window-sec",
        type=float,
        default=15.0,
        help="Duration in seconds from track start for click cross-correlation (0 = full track, default: 15.0).",
    )
    parser.add_argument(
        "--click-channel",
        choices=["mix", "left", "right"],
        default="mix",
        help="Channel to use for click-track alignment (default: mix).",
    )
    parser.add_argument(
        "--max-offset-sec",
        type=float,
        default=2.0,
        help="Maximum allowed alignment shift in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--trim-click-sec",
        type=float,
        default=0.0,
        help="Seconds to trim from start of all tracks after alignment (default: 0.0).",
    )
    parser.add_argument(
        "--mute-click-channel",
        action="store_true",
        default=False,
        help="Silence the click channel (left/right) after alignment; warns and ignores if --click-channel is mix.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.8,
        help="Spectral masking suppression strength (default: 1.8).",
    )
    parser.add_argument(
        "--power",
        type=float,
        default=2.0,
        help="Wiener mask exponent p (default: 2.0).",
    )
    parser.add_argument(
        "--gate-db",
        type=float,
        default=-55.0,
        help="Noise gate threshold in dBFS (default: -55.0).",
    )
    parser.add_argument(
        "--label-db",
        type=float,
        default=-40.0,
        help="Threshold in dBFS for detecting active unique regions for Audacity labels (default: -40.0).",
    )
    parser.add_argument(
        "--min-region-sec",
        type=float,
        default=0.25,
        help="Minimum duration in seconds for a detected region to be labeled (default: 0.25).",
    )
    parser.add_argument(
        "--merge-gap-sec",
        type=float,
        default=5.0,
        help="Merge adjacent labeled regions separated by less than this duration in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--no-coherent-cancel",
        action="store_true",
        default=False,
        help="Disable phase-coherent complex STFT cancellation and use magnitude-excess masking only.",
    )
    parser.add_argument(
        "--song-labels",
        type=Path,
        default=None,
        help="Optional Audacity tab-separated label file (e.g., hark-labels.txt) to add as a Song Sections track.",
    )
    parser.add_argument(
        "--project-name",
        type=str,
        default=None,
        help="Audacity project base name for <name>.aup/.lof (default: input directory name).",
    )
    parser.add_argument(
        "--export-compressed",
        action="store_true",
        default=False,
        help="Also export 320 kbps MP3 and M4A files via pydub (requires ffmpeg).",
    )
    args = parser.parse_args(argv)

    if args.align_window_sec < 0:
        parser.error("--align-window-sec must be >= 0.")
    if args.max_offset_sec < 0:
        parser.error("--max-offset-sec must be >= 0.")
    if args.trim_click_sec < 0:
        parser.error("--trim-click-sec must be >= 0.")
    if args.alpha < 0:
        parser.error("--alpha must be >= 0.")
    if args.power <= 0:
        parser.error("--power must be > 0.")
    if args.min_region_sec < 0:
        parser.error("--min-region-sec must be >= 0.")
    if args.merge_gap_sec < 0:
        parser.error("--merge-gap-sec must be >= 0.")

    return args


def discover_audio_files(input_dir: Path) -> list[Path]:
    """Scan input_dir for valid audio files and return them in natural sort order."""
    if not input_dir.exists() or not input_dir.is_dir():
        print(f"Error: Input directory does not exist or is not a directory: {input_dir}", file=sys.stderr)
        sys.exit(1)

    candidates: list[Path] = []
    for entry in input_dir.iterdir():
        if not entry.is_file():
            continue
        name_lower = entry.name.lower()
        if any(fnmatch.fnmatch(name_lower, pat) for pat in SKIP_PATTERNS):
            continue
        if entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            candidates.append(entry)

    candidates.sort(key=lambda p: natural_sort_key(p.name))
    if len(candidates) < 2:
        print(
            f"Error: Found {len(candidates)} valid audio file(s) in {input_dir}. "
            "At least 2 tracks are required for multi-track isolation.",
            file=sys.stderr,
        )
        sys.exit(1)

    return candidates


def load_stereo_track(path: Path) -> np.ndarray:
    """Load an audio file at 44100 Hz float32 and standardize to shape [2, samples]."""
    try:
        y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=False, dtype=np.float32)
    except sf.LibsndfileError:
        # librosa >= 0.11 only uses soundfile; fall back to pydub/ffmpeg for M4A/AAC/etc.
        seg = AudioSegment.from_file(str(path))
        if seg.sample_width not in (2, 4):
            seg = seg.set_sample_width(4)
        samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
        samples /= float(1 << (8 * seg.sample_width - 1))
        y = samples.reshape((-1, seg.channels)).T
        if seg.channels == 1:
            y = y[0]
        if seg.frame_rate != SAMPLE_RATE:
            y = librosa.resample(y, orig_sr=seg.frame_rate, target_sr=SAMPLE_RATE)
        y = y.astype(np.float32, copy=False)

    if y.ndim == 1:
        stereo = np.stack([y, y], axis=0)
    elif y.ndim == 2:
        if y.shape[0] == 1:
            stereo = np.repeat(y, 2, axis=0)
        else:
            stereo = y[:2, :]
    else:
        raise ValueError(f"Unexpected audio array shape {y.shape} for {path.name}")

    if stereo.shape[1] == 0:
        raise ValueError(f"Audio file is empty (0 samples): {path.name}")

    return np.ascontiguousarray(stereo, dtype=np.float32)


def _load_track_safe(path: Path) -> np.ndarray | Exception:
    """Load stereo track or return the raised exception for thread-pool error reporting."""
    try:
        return load_stereo_track(path)
    except Exception as exc:
        return exc


def extract_click_signal(
    stereo: np.ndarray,
    click_channel: str,
    align_window_sec: float,
    highpass_sos: np.ndarray,
) -> np.ndarray:
    """Extract, window, and high-pass filter the click signal for alignment."""
    if click_channel == "left":
        mono = stereo[0]
    elif click_channel == "right":
        mono = stereo[1]
    else:
        mono = 0.5 * (stereo[0] + stereo[1])

    if align_window_sec > 0:
        window_samples = int(round(align_window_sec * SAMPLE_RATE))
        mono = mono[:window_samples]

    if len(mono) <= 15:
        return mono.astype(np.float32, copy=False)

    # Zero-phase filtering keeps click transient positions exact across tracks.
    filtered = signal.sosfiltfilt(highpass_sos, mono).astype(np.float32, copy=False)
    return filtered


def compute_sample_lag(
    ref_sig: np.ndarray,
    target_sig: np.ndarray,
    max_offset_samples: int,
) -> int:
    """Compute integer sample lag to shift target_sig so it aligns with ref_sig."""
    corr = signal.correlate(ref_sig, target_sig, mode="full", method="fft")
    lags = signal.correlation_lags(len(ref_sig), len(target_sig), mode="full")

    valid_mask = np.abs(lags) <= max_offset_samples
    if not np.any(valid_mask):
        return 0

    valid_corr = corr[valid_mask]
    valid_lags = lags[valid_mask]
    if np.all(valid_corr == 0):
        return 0

    best_idx = int(np.argmax(valid_corr))
    return int(valid_lags[best_idx])


def shift_track(stereo: np.ndarray, lag_samples: int) -> np.ndarray:
    """Shift stereo track [2, samples] by lag_samples with zero-padding."""
    if lag_samples == 0:
        return stereo
    if lag_samples > 0:
        return np.pad(stereo, ((0, 0), (lag_samples, 0)), mode="constant").astype(np.float32, copy=False)

    trim = -lag_samples
    if trim >= stereo.shape[1]:
        return np.zeros((2, 1), dtype=np.float32)
    trimmed = stereo[:, trim:]
    return np.pad(trimmed, ((0, 0), (0, trim)), mode="constant").astype(np.float32, copy=False)


def align_and_prepare_tracks(
    paths: list[Path],
    raw_tracks: list[np.ndarray],
    args: argparse.Namespace,
) -> tuple[list[np.ndarray], list[int], int]:
    """Sample-align tracks to Track 0, equalize lengths, and apply optional click removal."""
    highpass_sos = signal.butter(4, 1000.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    max_offset_samples = int(round(args.max_offset_sec * SAMPLE_RATE))

    ref_click = extract_click_signal(raw_tracks[0], args.click_channel, args.align_window_sec, highpass_sos)
    aligned_tracks: list[np.ndarray] = [raw_tracks[0]]
    shifts: list[int] = [0]

    print(f"Alignment reference (Track 0): {paths[0].name} (0 samples, 0.00 ms)")
    for idx in range(1, len(raw_tracks)):
        target_click = extract_click_signal(raw_tracks[idx], args.click_channel, args.align_window_sec, highpass_sos)
        lag = compute_sample_lag(ref_click, target_click, max_offset_samples)
        shifts.append(lag)
        aligned_tracks.append(shift_track(raw_tracks[idx], lag))
        ms = (lag / SAMPLE_RATE) * 1000.0
        print(f"  {paths[idx].name}: shifted {lag:+d} samples ({ms:+.2f} ms)")

    max_samples = max(track.shape[1] for track in aligned_tracks)
    for idx, track in enumerate(aligned_tracks):
        pad_right = max_samples - track.shape[1]
        if pad_right > 0:
            aligned_tracks[idx] = np.pad(track, ((0, 0), (0, pad_right)), mode="constant")

    if args.trim_click_sec > 0:
        trim_samples = int(round(args.trim_click_sec * SAMPLE_RATE))
        if trim_samples >= max_samples:
            print(
                f"Error: --trim-click-sec ({args.trim_click_sec:.2f}s = {trim_samples} samples) "
                f"exceeds or equals aligned track length ({max_samples / SAMPLE_RATE:.2f}s).",
                file=sys.stderr,
            )
            sys.exit(1)
        aligned_tracks = [np.ascontiguousarray(t[:, trim_samples:]) for t in aligned_tracks]
        max_samples -= trim_samples
        print(f"Trimmed {trim_samples} samples ({args.trim_click_sec:.2f} s) from start of all tracks.")

    if args.mute_click_channel:
        if args.click_channel == "mix":
            print(
                "Warning: --mute-click-channel was set, but --click-channel is 'mix'. "
                "Ignoring channel mute because click is mixed across both channels.",
                file=sys.stderr,
            )
        else:
            mute_idx = 0 if args.click_channel == "left" else 1
            for track in aligned_tracks:
                track[mute_idx, :] = 0.0
            print(f"Muted {args.click_channel} channel (ch {mute_idx}) across all aligned tracks.")

    return aligned_tracks, shifts, max_samples


def rms_normalize_for_masking(tracks: list[np.ndarray], target_rms: float = 0.1) -> list[np.ndarray]:
    """Return copies of tracks scaled by median active-frame RMS for spectral masking."""
    normalized: list[np.ndarray] = []
    for track in tracks:
        copy = track.copy()
        rms_l = librosa.feature.rms(y=copy[0], frame_length=N_FFT, hop_length=HOP_LENGTH, center=True)[0]
        rms_r = librosa.feature.rms(y=copy[1], frame_length=N_FFT, hop_length=HOP_LENGTH, center=True)[0]
        frame_rms = np.maximum(rms_l, rms_r)
        active = frame_rms[frame_rms > 1e-4]
        ref_rms = float(np.median(active)) if len(active) > 0 else float(np.sqrt(np.mean(np.square(copy, dtype=np.float64))))
        if ref_rms > EPSILON:
            copy *= np.float32(target_rms / ref_rms)
        normalized.append(copy)
    return normalized


def leave_one_out_medians(stacked: np.ndarray) -> np.ndarray:
    """Compute element-wise median excluding each slice along axis 0 via a single sort."""
    n = stacked.shape[0]
    order = np.argsort(stacked, axis=0)
    sorted_vals = np.take_along_axis(stacked, order, axis=0)
    rank_medians = np.empty_like(sorted_vals)
    mid = n // 2

    if n % 2 == 0:
        rank_medians[:mid] = sorted_vals[mid]
        rank_medians[mid:] = sorted_vals[mid - 1]
    else:
        rank_medians[:mid] = np.float32(0.5) * (sorted_vals[mid] + sorted_vals[mid + 1])
        rank_medians[mid] = np.float32(0.5) * (sorted_vals[mid - 1] + sorted_vals[mid + 1])
        rank_medians[mid + 1 :] = np.float32(0.5) * (sorted_vals[mid - 1] + sorted_vals[mid])

    out = np.empty_like(stacked)
    np.put_along_axis(out, order, rank_medians, axis=0)
    return out


def isolate_unique_spectral_parts(
    mask_tracks: list[np.ndarray],
    max_samples: int,
    alpha: float,
    power: float,
    coherent_cancel: bool = True,
    max_workers: int = 4,
) -> list[np.ndarray]:
    """Isolate unique spectral content per track using smoothed excess-energy Wiener masking."""
    num_tracks = len(mask_tracks)
    isolated_tracks = [np.zeros((2, max_samples), dtype=np.float32) for _ in range(num_tracks)]

    def _compute_stft_and_smooth(sig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        stft = librosa.stft(sig, n_fft=N_FFT, hop_length=HOP_LENGTH).astype(np.complex64)
        smooth_mag = ndimage.gaussian_filter(np.abs(stft), sigma=(1.0, 1.5))
        return stft, smooth_mag

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for ch in (0, 1):
            stft_pairs = list(executor.map(_compute_stft_and_smooth, (t[ch] for t in mask_tracks)))
            stfts = np.stack([p[0] for p in stft_pairs], axis=0)
            smooth_mags = np.stack([p[1] for p in stft_pairs], axis=0)
            del stft_pairs

            shared_smoothed_all = leave_one_out_medians(smooth_mags)
            if coherent_cancel:
                shared_complex_all = (
                    leave_one_out_medians(np.ascontiguousarray(stfts.real))
                    + 1j * leave_one_out_medians(np.ascontiguousarray(stfts.imag))
                )
            else:
                shared_complex_all = None

            def _reconstruct(idx: int) -> np.ndarray:
                shared_smoothed = shared_smoothed_all[idx]
                excess = np.maximum(0.0, smooth_mags[idx] - 1.1 * shared_smoothed)
                track_pow = np.power(excess, power)
                shared_pow = np.power(shared_smoothed, power)
                mask = track_pow / (track_pow + alpha * shared_pow + EPSILON)

                if shared_complex_all is not None:
                    diff_stft = stfts[idx] - shared_complex_all[idx]
                    # Keep coherent subtraction only where it reduces energy (safe for non-coherent tracks).
                    cleaned_stft = np.where(np.abs(diff_stft) < np.abs(stfts[idx]), diff_stft, stfts[idx])
                    soft_mask = ndimage.gaussian_filter(np.sqrt(mask), sigma=(0.6, 0.8))
                    masked_stft = cleaned_stft * soft_mask
                else:
                    masked_stft = stfts[idx] * mask

                return librosa.istft(masked_stft, hop_length=HOP_LENGTH, length=max_samples).astype(
                    np.float32, copy=False
                )

            for idx, rec in enumerate(executor.map(_reconstruct, range(num_tracks))):
                isolated_tracks[idx][ch] = rec

            del stfts, smooth_mags, shared_smoothed_all, shared_complex_all

    return isolated_tracks


def extract_shared_backing(aligned_tracks: list[np.ndarray]) -> np.ndarray:
    """Extract the shared band/click/guide track via element-wise time-domain median."""
    stacked = np.stack(aligned_tracks, axis=0)
    return np.ascontiguousarray(np.median(stacked, axis=0), dtype=np.float32)


def load_song_labels(label_path: Path, trim_click_sec: float) -> list[Region]:
    """Load an Audacity tab-separated label file and adjust timestamps for click trimming."""
    if not label_path.exists() or not label_path.is_file():
        print(f"Error: --song-labels file not found: {label_path}", file=sys.stderr)
        sys.exit(1)

    regions: list[Region] = []
    for line_num, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            print(
                f"Warning: Skipping malformed label on line {line_num} of {label_path.name}: {raw_line!r}",
                file=sys.stderr,
            )
            continue
        try:
            start_sec = float(parts[0]) - trim_click_sec
            end_sec = float(parts[1]) - trim_click_sec
        except ValueError:
            print(
                f"Warning: Skipping non-numeric timestamps on line {line_num} of {label_path.name}: {raw_line!r}",
                file=sys.stderr,
            )
            continue
        if end_sec < 0.0:
            continue
        start_sec = max(0.0, start_sec)
        end_sec = max(start_sec, end_sec)
        title = "\t".join(parts[2:]).strip()
        regions.append(Region(start_sec=start_sec, end_sec=end_sec, peak_db=0.0, label=title))

    return regions


def apply_noise_gate_and_peak_norm(
    stereo: np.ndarray,
    max_samples: int,
    gate_db: float,
) -> np.ndarray:
    """Apply smooth stereo-linked noise gating and safe peak normalization to -1.0 dBFS."""
    rms_l = librosa.feature.rms(y=stereo[0], frame_length=N_FFT, hop_length=HOP_LENGTH, center=True)[0]
    rms_r = librosa.feature.rms(y=stereo[1], frame_length=N_FFT, hop_length=HOP_LENGTH, center=True)[0]
    rms_frame = np.maximum(rms_l, rms_r)

    rms_db = 20.0 * np.log10(rms_frame + EPSILON)
    binary_gate = np.where(rms_db >= gate_db, 1.0, 0.0).astype(np.float32)
    smooth_gate = ndimage.gaussian_filter1d(binary_gate, sigma=2.0)

    frame_centers = librosa.frames_to_samples(np.arange(len(smooth_gate)), hop_length=HOP_LENGTH)
    sample_indices = np.arange(max_samples)
    sample_gate = np.interp(sample_indices, frame_centers, smooth_gate).astype(np.float32)

    gated = stereo * sample_gate[np.newaxis, :]
    peak = float(np.max(np.abs(gated)))
    if peak >= 1e-6:
        target_peak = 10.0 ** (-1.0 / 20.0)
        gated = gated * np.float32(target_peak / peak)

    return np.ascontiguousarray(gated, dtype=np.float32)


def detect_unique_regions(
    stereo: np.ndarray,
    track_stem: str,
    label_db: float,
    min_region_sec: float,
    merge_gap_sec: float,
) -> list[Region]:
    """Detect active unique regions from mono-downmixed RMS energy and build labels."""
    mono = 0.5 * (stereo[0] + stereo[1])
    rms_frames = librosa.feature.rms(y=mono, frame_length=N_FFT, hop_length=HOP_LENGTH, center=True)[0]
    rms_db = 20.0 * np.log10(rms_frames + EPSILON)
    active = rms_db >= label_db

    total_sec = stereo.shape[1] / SAMPLE_RATE
    raw_intervals: list[tuple[float, float]] = []
    in_region = False
    start_frame = 0

    for frame_idx, is_active in enumerate(active):
        if is_active and not in_region:
            in_region = True
            start_frame = frame_idx
        elif not is_active and in_region:
            in_region = False
            start_sec = (start_frame * HOP_LENGTH) / SAMPLE_RATE
            end_sec = min(total_sec, (frame_idx * HOP_LENGTH) / SAMPLE_RATE)
            raw_intervals.append((start_sec, end_sec))

    if in_region:
        start_sec = (start_frame * HOP_LENGTH) / SAMPLE_RATE
        raw_intervals.append((start_sec, total_sec))

    merged_intervals: list[tuple[float, float]] = []
    for start_sec, end_sec in raw_intervals:
        if merged_intervals and (start_sec - merged_intervals[-1][1]) < merge_gap_sec:
            prev_start, prev_end = merged_intervals[-1]
            merged_intervals[-1] = (prev_start, max(prev_end, end_sec))
        else:
            merged_intervals.append((start_sec, end_sec))

    regions: list[Region] = []
    part_num = 1
    for start_sec, end_sec in merged_intervals:
        if (end_sec - start_sec) < min_region_sec:
            continue
        s_idx = max(0, int(round(start_sec * SAMPLE_RATE)))
        e_idx = min(stereo.shape[1], max(s_idx + 1, int(round(end_sec * SAMPLE_RATE))))
        peak_amp = float(np.max(np.abs(stereo[:, s_idx:e_idx])))
        peak_db = 20.0 * np.log10(peak_amp + EPSILON)
        label = f"{track_stem} Part {part_num} ({peak_db:.1f} dB)"
        regions.append(Region(start_sec=start_sec, end_sec=end_sec, peak_db=peak_db, label=label))
        part_num += 1

    return regions


def write_label_file(label_path: Path, regions: list[Region]) -> None:
    """Write Audacity tab-separated label track file without header."""
    lines = [f"{r.start_sec:.6f}\t{r.end_sec:.6f}\t{r.label}\n" for r in regions]
    label_path.write_text("".join(lines), encoding="utf-8")


def export_compressed_variants(unique_wav_path: Path, output_dir: Path, track_stem: str) -> None:
    """Export 320 kbps MP3 and M4A variants from a WAV file using pydub/ffmpeg."""
    segment = AudioSegment.from_wav(str(unique_wav_path))
    mp3_path = output_dir / f"{track_stem}_unique.mp3"
    m4a_path = output_dir / f"{track_stem}_unique.m4a"
    segment.export(str(mp3_path), format="mp3", bitrate="320k")
    segment.export(str(m4a_path), format="ipod", codec="aac", bitrate="320k")


def add_wavetrack_element(
    parent: ET.Element,
    track_name: str,
    wav_path: Path,
    audio_data: np.ndarray,
    mute: int,
    block_counter: list[int],
    gain: float = 1.0,
) -> None:
    """Append stereo <wavetrack> XML elements referencing wav_path via <pcmaliasblockfile>."""
    num_samples = audio_data.shape[1]
    abs_wav = str(wav_path.resolve())

    for ch in (0, 1):
        linked = "1" if ch == 0 else "0"
        wavetrack = ET.SubElement(
            parent,
            "wavetrack",
            {
                "name": track_name,
                "channel": str(ch),
                "linked": linked,
                "mute": str(mute),
                "solo": "0",
                "height": "150",
                "minimized": "0",
                "isSelected": "0",
                "rate": str(SAMPLE_RATE),
                "gain": f"{gain:.2f}",
                "pan": "0.0",
                "colorindex": "0",
            },
        )
        waveclip = ET.SubElement(
            wavetrack,
            "waveclip",
            {
                "offset": "0.00000000",
                "colorindex": "0",
            },
        )
        sequence = ET.SubElement(
            waveclip,
            "sequence",
            {
                "maxsamples": str(AUDACITY_BLOCK_MAX_SAMPLES),
                "sampleformat": str(AUDACITY_INT24_FORMAT),
                "numsamples": str(num_samples),
            },
        )

        ch_samples = audio_data[ch]
        for start in range(0, num_samples, AUDACITY_BLOCK_MAX_SAMPLES):
            block_len = min(AUDACITY_BLOCK_MAX_SAMPLES, num_samples - start)
            block_slice = ch_samples[start : start + block_len]
            block_min = float(np.min(block_slice))
            block_max = float(np.max(block_slice))
            block_rms = float(np.sqrt(np.mean(np.square(block_slice, dtype=np.float64))))

            block_counter[0] += 1
            summary_name = f"e{block_counter[0]:07x}.auf"

            waveblock = ET.SubElement(sequence, "waveblock", {"start": str(start)})
            ET.SubElement(
                waveblock,
                "pcmaliasblockfile",
                {
                    "summaryfile": summary_name,
                    "aliasfile": abs_wav,
                    "aliasstart": str(start),
                    "aliaslen": str(block_len),
                    "aliaschannel": str(ch),
                    "min": f"{block_min:.6f}",
                    "max": f"{block_max:.6f}",
                    "rms": f"{block_rms:.6f}",
                },
            )


def add_labeltrack_element(parent: ET.Element, track_name: str, regions: list[Region]) -> None:
    """Append an Audacity <labeltrack> element populated with detected regions."""
    labeltrack = ET.SubElement(
        parent,
        "labeltrack",
        {
            "name": track_name,
            "numlabels": str(len(regions)),
            "height": "73",
            "minimized": "0",
            "isSelected": "0",
        },
    )
    for region in regions:
        ET.SubElement(
            labeltrack,
            "label",
            {
                "t": f"{region.start_sec:.8f}",
                "t1": f"{region.end_sec:.8f}",
                "title": region.label,
            },
        )


def build_audacity_project(
    output_dir: Path,
    project_name: str,
    stems: list[str],
    unique_wav_paths: list[Path],
    unique_tracks: list[np.ndarray],
    all_regions: list[list[Region]],
    shared_backing_path: Path,
    shared_backing: np.ndarray,
    aligned_wav_paths: list[Path],
    aligned_tracks: list[np.ndarray],
    song_labels: list[Region] | None = None,
) -> tuple[Path, Path]:
    """Generate Audacity 2.4.2 <project_name>.aup, <project_name>_data dir, and .lof file."""
    data_dir_name = f"{project_name}_data"
    data_dir = output_dir / data_dir_name
    if data_dir.exists():
        # Clear stale .auf waveform caches so Audacity rebuilds accurate views for updated WAVs.
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Audacity zoom is pixels per second; fit the whole song in ~1000 px on open.
    song_len_sec = max((t.shape[-1] for t in unique_tracks), default=0) / SAMPLE_RATE
    zoom_px_per_sec = min(86.1328125, 1000.0 / song_len_sec) if song_len_sec > 0 else 86.1328125

    project = ET.Element(
        "project",
        {
            "xmlns": "http://audacity.sourceforge.net/xml/",
            "projname": data_dir_name,
            "version": "1.3.0",
            "audacityversion": "2.4.2",
            "sel0": "0.0000000000",
            "sel1": "0.0000000000",
            "vpos": "0",
            "h": "0.0000000000",
            "zoom": f"{zoom_px_per_sec:.10f}",
            "rate": f"{SAMPLE_RATE:.1f}",
            "snapto": "off",
            "selectionformat": "hh:mm:ss + milliseconds",
            "frequencyformat": "Hz",
            "bandwidthformat": "octaves",
        },
    )
    ET.SubElement(project, "tags")

    if song_labels:
        add_labeltrack_element(project, "Song Sections", song_labels)

    block_counter = [0]

    # Top Section: Isolated unique tracks (unmuted) paired with their label tracks.
    for stem, wav_path, audio_data, regions in zip(stems, unique_wav_paths, unique_tracks, all_regions):
        add_wavetrack_element(
            project,
            track_name=f"{stem} Unique",
            wav_path=wav_path,
            audio_data=audio_data,
            mute=0,
            block_counter=block_counter,
        )
        add_labeltrack_element(project, f"{stem} Labels", regions)

    # Practice Section: Shared band/click/guide backing track (muted by default, attenuated for practice).
    add_wavetrack_element(
        project,
        track_name="Shared Backing",
        wav_path=shared_backing_path,
        audio_data=shared_backing,
        mute=1,
        block_counter=block_counter,
        gain=0.7,
    )

    # Bottom Section: Aligned raw reference tracks (muted by default for A/B comparison).
    for stem, wav_path, audio_data in zip(stems, aligned_wav_paths, aligned_tracks):
        add_wavetrack_element(
            project,
            track_name=f"{stem} Aligned",
            wav_path=wav_path,
            audio_data=audio_data,
            mute=1,
            block_counter=block_counter,
        )

    ET.indent(project, space="  ")
    xml_body = ET.tostring(project, encoding="unicode")
    aup_content = (
        '<?xml version="1.0" standalone="no" ?>\n'
        '<!DOCTYPE project PUBLIC "-//audacityproject-1.3.0//DTD//EN" '
        '"http://audacity.sourceforge.net/xml/audacityproject-1.3.0.dtd" >\n'
        f"{xml_body}\n"
    )
    aup_path = output_dir / f"{project_name}.aup"
    aup_path.write_text(aup_content, encoding="utf-8")

    # Note: Audacity 2.4.2 may prompt on first open to regenerate missing .auf
    # summary files referenced by <pcmaliasblockfile>; users can accept that prompt.
    # Provide a .lof fallback so WAVs can also be batch-opened in any Audacity version.
    lof_lines = [f'file "{wav.resolve()}"\n' for wav in unique_wav_paths]
    lof_lines.append(f'file "{shared_backing_path.resolve()}"\n')
    lof_lines.extend(f'file "{wav.resolve()}"\n' for wav in aligned_wav_paths)
    lof_path = output_dir / f"{project_name}.lof"
    lof_path.write_text("".join(lof_lines), encoding="utf-8")

    return aup_path, lof_path


def print_summary(summaries: list[TrackSummary], aup_path: Path, lof_path: Path) -> None:
    """Print per-track alignment, region counts, top 3 loudest regions, and project paths."""
    print("\n=== Processing Summary ===")
    for item in summaries:
        print(
            f"{item.filename}: offset {item.shift_samples:+d} samples ({item.shift_ms:+.2f} ms) | "
            f"{len(item.regions)} unique region(s)"
        )
        if item.regions:
            top_regions = sorted(item.regions, key=lambda r: r.peak_db, reverse=True)[:3]
            for rank, reg in enumerate(top_regions, start=1):
                span = f"{format_mm_ss(reg.start_sec)} - {format_mm_ss(reg.end_sec)}"
                print(f"    #{rank} loudest: {span} | {reg.label}")

    print(f"\nAudacity 2.4.2 project: {aup_path}")
    print(
        "  Note: If Audacity 2.4.2 prompts to regenerate missing .auf summary files "
        "on first open, accept the prompt to build waveform caches."
    )
    print(f"Fallback List of Files: {lof_path}")


def main(argv: list[str] | None = None) -> int:
    """Run the multi-track guitar isolation pipeline."""
    args = parse_args(argv)
    input_dir = args.input.resolve()
    output_dir = args.output.resolve() if args.output is not None else input_dir / "output_unique"

    audio_paths = discover_audio_files(input_dir)
    print(f"Found {len(audio_paths)} tracks in natural order:")
    for idx, path in enumerate(audio_paths):
        print(f"  [{idx}] {path.name}")

    max_workers = min(len(audio_paths), os.cpu_count() or 4)
    raw_tracks: list[np.ndarray] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for path, result in zip(audio_paths, executor.map(lambda p: _load_track_safe(p), audio_paths)):
            if isinstance(result, Exception):
                print(f"Error loading '{path.name}': {result}", file=sys.stderr)
                return 1
            raw_tracks.append(result)

    song_labels: list[Region] | None = None
    if args.song_labels is not None:
        song_labels = load_song_labels(args.song_labels.resolve(), args.trim_click_sec)

    output_dir.mkdir(parents=True, exist_ok=True)
    aligned_tracks, shifts, max_samples = align_and_prepare_tracks(audio_paths, raw_tracks, args)
    del raw_tracks

    stems = [p.stem for p in audio_paths]
    aligned_wav_paths = [output_dir / f"{stem}_aligned.wav" for stem in stems]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(
            executor.map(
                lambda item: sf.write(str(item[0]), item[1].T, SAMPLE_RATE, subtype="PCM_24"),
                zip(aligned_wav_paths, aligned_tracks),
            )
        )

    shared_backing = extract_shared_backing(aligned_tracks)
    shared_backing_path = output_dir / "shared_backing.wav"
    sf.write(str(shared_backing_path), shared_backing.T, SAMPLE_RATE, subtype="PCM_24")

    print("Running shared-reference spectral masking...")
    mask_tracks = rms_normalize_for_masking(aligned_tracks, target_rms=0.1)
    isolated_tracks = isolate_unique_spectral_parts(
        mask_tracks,
        max_samples=max_samples,
        alpha=args.alpha,
        power=args.power,
        coherent_cancel=not args.no_coherent_cancel,
        max_workers=max_workers,
    )
    del mask_tracks

    ffmpeg_available = shutil.which("ffmpeg") is not None
    if args.export_compressed and not ffmpeg_available:
        print(
            "Warning: --export-compressed requested, but 'ffmpeg' was not found in PATH. "
            "Skipping MP3/M4A exports.",
            file=sys.stderr,
        )

    def _finalize_track(idx: int) -> tuple[Path, np.ndarray, list[Region], TrackSummary]:
        path = audio_paths[idx]
        stem = stems[idx]
        processed = apply_noise_gate_and_peak_norm(isolated_tracks[idx], max_samples=max_samples, gate_db=args.gate_db)

        unique_wav_path = output_dir / f"{stem}_unique.wav"
        sf.write(str(unique_wav_path), processed.T, SAMPLE_RATE, subtype="PCM_24")

        if args.export_compressed and ffmpeg_available:
            try:
                export_compressed_variants(unique_wav_path, output_dir, stem)
            except Exception as exc:
                print(
                    f"Warning: Failed to export compressed formats for {stem}: {exc}",
                    file=sys.stderr,
                )

        regions = detect_unique_regions(
            processed,
            track_stem=stem,
            label_db=args.label_db,
            min_region_sec=args.min_region_sec,
            merge_gap_sec=args.merge_gap_sec,
        )
        label_path = output_dir / f"{stem}_unique_labels.txt"
        write_label_file(label_path, regions)

        summary = TrackSummary(
            stem=stem,
            filename=path.name,
            shift_samples=shifts[idx],
            shift_ms=(shifts[idx] / SAMPLE_RATE) * 1000.0,
            regions=regions,
        )
        return unique_wav_path, processed, regions, summary

    unique_wav_paths: list[Path] = []
    all_regions: list[list[Region]] = []
    summaries: list[TrackSummary] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, (u_path, processed, regions, summary) in enumerate(executor.map(_finalize_track, range(len(audio_paths)))):
            isolated_tracks[idx] = processed
            unique_wav_paths.append(u_path)
            all_regions.append(regions)
            summaries.append(summary)

    project_name = sanitize_project_name(args.project_name if args.project_name is not None else input_dir.name)
    aup_path, lof_path = build_audacity_project(
        output_dir=output_dir,
        project_name=project_name,
        stems=stems,
        unique_wav_paths=unique_wav_paths,
        unique_tracks=isolated_tracks,
        all_regions=all_regions,
        shared_backing_path=shared_backing_path,
        shared_backing=shared_backing,
        aligned_wav_paths=aligned_wav_paths,
        aligned_tracks=aligned_tracks,
        song_labels=song_labels,
    )
    print_summary(summaries, aup_path, lof_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
