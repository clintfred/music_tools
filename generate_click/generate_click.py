#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "numpy",
#     "scipy",
#     "librosa",
#     "soundfile",
# ]
# ///
"""Generate a time-aligned click-only track from a backing track.

If the source track already contains a click (for example on a split stereo
click/guide channel or in the mix), this tool detects the click positions,
extracts the clean click sound(s) directly from the source (stripping spoken
guides and music bleed), and renders a clean click-only track aligned to the
original audio.

If no click is present in the source, it detects the musical beats using
dynamic beat tracking and generates a synthesized click-only track aligned to
the song.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

SUPPORTED_INPUT_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
MIN_BPM = 50.0
MAX_BPM = 210.0


@dataclass
class ClickAnalysis:
    """Result of analyzing an audio track for click or musical beat positions."""

    mode: Literal["source_click", "beat_track"]
    channel_used: str
    bpm: float
    beat_times: np.ndarray
    is_accent: np.ndarray
    normal_click: np.ndarray
    accent_click: Optional[np.ndarray]
    has_source_accent: bool


def decode_audio_ffmpeg(input_path: Path, tmp_dir: Path) -> tuple[np.ndarray, int]:
    """Decode any supported audio file to float32 samples at its native sample rate.

    Returns (audio, sr) where audio has shape (n_samples,) for mono or
    (n_samples, n_channels) for multi-channel.
    """
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required but was not found on PATH.")

    decoded_wav = tmp_dir / "decoded.wav"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-acodec",
        "pcm_f32le",
        str(decoded_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to decode {input_path}: {proc.stderr.strip()}")

    audio, sr = sf.read(str(decoded_wav), dtype="float32", always_2d=False)
    return audio, int(sr)


def load_audio(input_path: Path) -> tuple[np.ndarray, int]:
    """Load audio file at its native sample rate, using soundfile or ffmpeg."""
    if input_path.suffix.lower() == ".wav":
        audio, sr = sf.read(str(input_path), dtype="float32", always_2d=False)
        return audio, int(sr)

    with tempfile.TemporaryDirectory(prefix="gen_click_") as tmp:
        return decode_audio_ffmpeg(input_path, Path(tmp))


def get_channel_candidates(audio: np.ndarray, channel_mode: str) -> list[tuple[str, np.ndarray]]:
    """Return list of (channel_name, mono_signal) candidates to inspect."""
    if audio.ndim == 1:
        return [("mono", audio.astype(np.float32, copy=False))]

    n_ch = audio.shape[1]
    left = audio[:, 0].astype(np.float32, copy=False)
    right = audio[:, 1].astype(np.float32, copy=False) if n_ch > 1 else left
    mono = np.mean(audio, axis=1).astype(np.float32)

    if channel_mode == "left":
        return [("left", left)]
    if channel_mode == "right":
        return [("right", right)]
    if channel_mode == "center":
        return [("center", 0.5 * (left + right))]
    if channel_mode == "mono":
        return [("mono", mono)]

    # Auto mode: check left, right, and mono (or center)
    candidates = [("left", left), ("right", right)]
    if not np.allclose(left, right, atol=1e-5):
        candidates.append(("mono", mono))
    return candidates


def compute_transient_envelope(sig: np.ndarray, sr: int, bin_sec: float = 0.002) -> tuple[np.ndarray, float]:
    """Compute a high-pass transient envelope max-pooled into ~2 ms bins."""
    if len(sig) < max(32, int(0.1 * sr)):
        return np.zeros(0, dtype=np.float32), sr / max(1, int(bin_sec * sr))

    # High-pass above 1200 Hz (clamped below Nyquist) to isolate sharp clicks over bass/music
    cutoff = min(1200.0, 0.4 * sr)
    sos = signal.butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    hp = np.abs(signal.sosfilt(sos, sig)).astype(np.float32)

    hop = max(1, int(round(bin_sec * sr)))
    n_bins = len(hp) // hop
    if n_bins < 10:
        return np.zeros(0, dtype=np.float32), sr / hop

    env = hp[: n_bins * hop].reshape(n_bins, hop).max(axis=1)
    env_sr = sr / hop
    return env, env_sr


def _estimate_bpm_from_envelope(
    env: np.ndarray,
    env_sr: float,
    bpm_override: Optional[float] = None,
) -> tuple[float, float, float]:
    """Estimate (bpm, t0_sec, grid_snr) from a transient envelope.

    grid_snr is the ratio of peak grid energy to median background energy.
    """
    if len(env) < int(3.0 * env_sr):
        return (bpm_override or 120.0), 0.0, 0.0

    # Dilate envelope by +-4 ms (+-2 bins) for timing tolerance
    padded = np.pad(env, 2, mode="edge")
    env_dil = np.lib.stride_tricks.sliding_window_view(padded, 5).max(axis=1)
    dur = len(env) / env_sr

    # Find candidate anchor peaks in the first 3 seconds (or first 10s if intro is silent)
    search_end = min(len(env), int(10.0 * env_sr))
    active_thresh = max(1e-4, float(np.percentile(env[:search_end], 98.0)) * 0.25)
    peaks, _ = signal.find_peaks(env[:search_end], height=active_thresh, distance=max(1, int(0.2 * env_sr)))
    if len(peaks) == 0:
        return (bpm_override or 120.0), 0.0, 0.0

    # Try top few early peaks as possible t0 anchors
    anchors = [float(p / env_sr) for p in peaks[:6]]

    def grid_score(bpm: float, anchor: float) -> float:
        step = 60.0 / bpm
        idx = (np.arange(anchor, dur - 0.05, step) * env_sr).astype(int)
        idx = idx[(idx >= 0) & (idx < len(env_dil))]
        if len(idx) < 4:
            return 0.0
        # Use trimmed mean / 60th percentile robustness so occasional silent sections don't kill score
        vals = env_dil[idx]
        return float(np.mean(vals))

    if bpm_override is not None:
        best_bpm = float(bpm_override)
        best_anchor = anchors[0]
        best_score = -1.0
        for a in anchors:
            sc = grid_score(best_bpm, a)
            if sc > best_score:
                best_score = sc
                best_anchor = a
    else:
        best_bpm = 120.0
        best_anchor = anchors[0]
        best_score = -1.0
        for a in anchors[:3]:
            for bpm in np.arange(MIN_BPM, MAX_BPM + 0.5, 0.5):
                sc = grid_score(float(bpm), a)
                if sc > best_score:
                    best_score = sc
                    best_bpm = float(bpm)
                    best_anchor = a

        # Prefer the true fundamental tempo over subharmonics (e.g. 120 BPM over 60 BPM):
        # if 2 * best_bpm is in range and scores nearly as well on the transient grid,
        # every beat of 2 * best_bpm has a click, so 2 * best_bpm is the actual click rate.
        while best_bpm * 2.0 <= MAX_BPM:
            double_bpm = best_bpm * 2.0
            double_score = grid_score(double_bpm, best_anchor)
            if double_score >= best_score * 0.75:
                best_bpm = double_bpm
                best_score = double_score
            else:
                break

        # Fine-tune to 0.05 BPM
        fine_bpm = best_bpm
        fine_score = best_score
        for bpm in np.linspace(max(MIN_BPM, best_bpm - 0.5), min(MAX_BPM, best_bpm + 0.5), 21):
            sc = grid_score(float(bpm), best_anchor)
            if sc > fine_score:
                fine_score = sc
                fine_bpm = float(bpm)

        # Prefer exact half-integer BPM if within 0.15 BPM and score within 2%
        rounded = round(fine_bpm * 2.0) / 2.0
        if abs(fine_bpm - rounded) <= 0.15 and grid_score(rounded, best_anchor) >= fine_score * 0.98:
            fine_bpm = rounded
            fine_score = grid_score(rounded, best_anchor)

        best_bpm = fine_bpm
        best_score = fine_score

    baseline = float(np.median(env_dil)) + 1e-9
    snr = best_score / baseline
    return best_bpm, best_anchor, snr


def _track_dynamic_clicks(
    env: np.ndarray,
    env_sr: float,
    bpm: float,
    t0: float,
    duration_sec: float,
    fixed_tempo: bool = False,
) -> tuple[np.ndarray, float]:
    """Track click peaks dynamically from t0 across the track.

    Returns (beat_times, hit_fraction) where hit_fraction is the fraction of
    beats that had a clear transient peak near the predicted time.
    """
    step = 60.0 / bpm
    if fixed_tempo:
        times = np.arange(t0, duration_sec - 0.02, step, dtype=np.float64)
        return times, 1.0

    # Dynamic tracking: step beat by beat, snapping to local transient peak
    # and adapting local step slowly to follow tempo drift.
    # Threshold for a genuine transient peak
    noise_floor = float(np.median(env)) + 1e-9
    peak_thresh = max(noise_floor * 2.5, float(np.percentile(env, 95.0)) * 0.18)

    beats: list[float] = [t0]
    local_step = step
    hits = 1

    # Also check backwards from t0 in case a click exists before our first anchor
    t_back = t0 - local_step
    while t_back >= -0.02:
        win = min(0.06, 0.15 * local_step)
        lo = max(0, int((t_back - win) * env_sr))
        hi = min(len(env), int((t_back + win) * env_sr))
        if hi > lo:
            sub = env[lo:hi]
            pk = int(np.argmax(sub))
            if sub[pk] >= peak_thresh:
                t_actual = (lo + pk) / env_sr
                beats.insert(0, t_actual)
                hits += 1
                t_back = t_actual - local_step
                continue
        if t_back >= 0.0:
            beats.insert(0, t_back)
        t_back -= local_step

    t_curr = t0 + local_step
    while t_curr < duration_sec - 0.02:
        # Search window +-6% of step (clamped to +-45 ms)
        win = min(0.045, 0.08 * local_step)
        lo = max(0, int((t_curr - win) * env_sr))
        hi = min(len(env), int((t_curr + win) * env_sr))
        if hi > lo:
            sub = env[lo:hi]
            pk = int(np.argmax(sub))
            if sub[pk] >= peak_thresh:
                t_actual = (lo + pk) / env_sr
                observed_step = t_actual - beats[-1]
                if 0.85 * step <= observed_step <= 1.15 * step:
                    local_step = 0.85 * local_step + 0.15 * observed_step
                beats.append(t_actual)
                hits += 1
                t_curr = t_actual + local_step
                continue

        # No clear transient on this beat (e.g. masked or silent): keep grid
        beats.append(t_curr)
        t_curr += local_step

    beat_arr = np.asarray(beats, dtype=np.float64)
    hit_fraction = hits / max(1, len(beat_arr))
    return beat_arr, hit_fraction


def _is_true_source_click(
    sig: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    grid_snr: float,
    hit_fraction: float,
) -> bool:
    """Verify whether detected transients are genuinely sharp click hits.

    Distinguishes real clicks (narrow, impulsive, high crest factor) from
    general music/percussion beats.
    """
    if len(beat_times) < 4 or grid_snr < 2.2 or hit_fraction < 0.35:
        return False

    # Measure impulsiveness around detected beats: energy in [0, +15 ms] vs [+25 ms, +80 ms]
    cutoff = min(1200.0, 0.4 * sr)
    sos = signal.butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    hp = np.abs(signal.sosfilt(sos, sig)).astype(np.float32)

    impulse_ratios: list[float] = []
    pre_samples = int(0.004 * sr)
    click_samples = int(0.018 * sr)
    tail_start = int(0.030 * sr)
    tail_end = int(0.090 * sr)

    sample_beats = beat_times[: min(32, len(beat_times))]
    for bt in sample_beats:
        idx = int(round(bt * sr))
        if idx - pre_samples < 0 or idx + tail_end >= len(hp):
            continue
        click_peak = float(np.max(hp[idx - pre_samples : idx + click_samples]))
        tail_rms = float(np.sqrt(np.mean(hp[idx + tail_start : idx + tail_end] ** 2)) + 1e-9)
        impulse_ratios.append(click_peak / tail_rms)

    if len(impulse_ratios) < 3:
        return False

    # Ensure the high-frequency (>1.2 kHz) transient has substantial energy
    # compared to the local waveform (rejects low-frequency bass/kick pulses).
    sig_rms = float(np.sqrt(np.mean(sig ** 2)) + 1e-9)
    hp_peaks = []
    hf_ratios = []
    for bt in sample_beats:
        idx = int(round(bt * sr))
        lo = max(0, idx - pre_samples)
        hi = min(len(hp), idx + click_samples)
        if hi <= lo:
            continue
        hp_seg = hp[lo:hi]
        sig_seg = sig[lo:hi]
        hp_peaks.append(float(np.max(hp_seg)))
        hp_rms = float(np.sqrt(np.mean(hp_seg ** 2)))
        local_rms = float(np.sqrt(np.mean(sig_seg ** 2)) + 1e-9)
        hf_ratios.append(hp_rms / local_rms)

    if not hp_peaks or float(np.median(hp_peaks)) < 0.25 * sig_rms:
        return False
    if float(np.median(hf_ratios)) < 0.15:
        return False

    median_impulse = float(np.median(impulse_ratios))
    return median_impulse >= 4.0


def _refine_sample_onsets(
    sig: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    search_ms: float = 12.0,
) -> np.ndarray:
    """Refine beat timestamps to exact sample-level click onset peaks."""
    cutoff = min(1000.0, 0.4 * sr)
    sos = signal.butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    hp = np.abs(signal.sosfilt(sos, sig)).astype(np.float32)

    win = int(round(search_ms * 0.001 * sr))
    refined = beat_times.copy()
    for i, bt in enumerate(beat_times):
        center = int(round(bt * sr))
        lo = max(0, center - win)
        hi = min(len(hp), center + win)
        if hi <= lo:
            continue
        sub = hp[lo:hi]
        peak_val = float(np.max(sub))
        if peak_val <= 1e-5:
            continue
        # Find the onset: first sample reaching 35% of local peak before peak
        pk_idx = int(np.argmax(sub))
        onset_candidates = np.where(sub[: pk_idx + 1] >= 0.35 * peak_val)[0]
        onset_offset = int(onset_candidates[0]) if len(onset_candidates) > 0 else pk_idx
        refined[i] = (lo + onset_offset) / sr
    return refined


def extract_click_samples(
    sig: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
) -> tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Extract clean click waveform(s) from the source signal.

    Returns (normal_click, accent_click_or_None, is_accent_bool_array).
    """
    pre_n = int(round(0.002 * sr))   # 2 ms pre-roll
    post_n = int(round(0.045 * sr))  # 45 ms click body
    clip_len = pre_n + post_n

    snippets: list[np.ndarray] = []
    valid_indices: list[int] = []
    pre_check_n = int(round(0.020 * sr))
    tail_check_n = int(round(0.040 * sr))

    # Collect candidate snippets and score their cleanliness (low pre-click / post-tail bleed)
    clean_scores: list[float] = []
    for i, bt in enumerate(beat_times):
        idx = int(round(bt * sr))
        s = idx - pre_n
        e = idx + post_n
        if s < pre_check_n or e + tail_check_n >= len(sig):
            continue
        snip = sig[s:e].astype(np.float32, copy=True)
        peak = float(np.max(np.abs(snip)))
        if peak < 1e-4:
            continue
        pre_rms = float(np.sqrt(np.mean(sig[s - pre_check_n : s] ** 2)) + 1e-9)
        tail_rms = float(np.sqrt(np.mean(sig[e : e + tail_check_n] ** 2)) + 1e-9)
        clean_ratio = peak / max(pre_rms, tail_rms)
        snippets.append(snip)
        valid_indices.append(i)
        clean_scores.append(clean_ratio)

    if not snippets:
        normal = synthesize_click(sr, freq=1000.0)
        return normal, None, np.zeros(len(beat_times), dtype=bool)

    arr = np.stack(snippets, axis=0)
    scores = np.asarray(clean_scores, dtype=np.float32)

    # Keep the cleanest snippets (e.g. top 50% or clean_ratio >= 3.0) to exclude spoken guide bleed
    thresh = max(2.5, float(np.percentile(scores, 40.0)))
    clean_mask = scores >= thresh
    if np.sum(clean_mask) < 3:
        top_k = np.argsort(scores)[-min(8, len(scores)) :]
        clean_mask = np.zeros(len(scores), dtype=bool)
        clean_mask[top_k] = True

    clean_arr = arr[clean_mask]
    clean_indices = np.asarray(valid_indices, dtype=int)[clean_mask]

    # Align clean snippets via cross-correlation to a reference snippet
    ref_idx = int(np.argmax(scores[clean_mask]))
    ref = clean_arr[ref_idx]
    max_shift = int(round(0.003 * sr))
    aligned = np.zeros_like(clean_arr)
    for k, snip in enumerate(clean_arr):
        corr = signal.correlate(snip, ref, mode="full")
        center = len(snip) - 1
        lo = max(0, center - max_shift)
        hi = min(len(corr), center + max_shift + 1)
        shift = (lo + int(np.argmax(corr[lo:hi]))) - center
        if shift > 0:
            aligned[k, :-shift] = snip[shift:]
        elif shift < 0:
            aligned[k, -shift:] = snip[:shift]
        else:
            aligned[k] = snip

    # Measure peak amplitude and high-frequency brightness per snippet to detect accents
    peaks = np.max(np.abs(aligned), axis=1)
    spec = np.abs(np.fft.rfft(aligned, axis=1))
    freqs = np.fft.rfftfreq(clip_len, d=1.0 / sr)
    centroids = np.sum(spec * freqs[None, :], axis=1) / (np.sum(spec, axis=1) + 1e-9)

    is_accent_all = np.zeros(len(beat_times), dtype=bool)
    accent_click: Optional[np.ndarray] = None

    # Check if there is a clear periodic accent (e.g. beat 1 of 4/4 or 3/4)
    if len(aligned) >= 8:
        for bar_len in (4, 3):
            for phase in range(bar_len):
                in_phase = (clean_indices % bar_len) == phase
                out_phase = ~in_phase
                if np.sum(in_phase) >= 2 and np.sum(out_phase) >= 4:
                    p_in = float(np.median(peaks[in_phase]))
                    p_out = float(np.median(peaks[out_phase]))
                    c_in = float(np.median(centroids[in_phase]))
                    c_out = float(np.median(centroids[out_phase]))
                    if (p_in > p_out * 1.25) or (c_in > c_out * 1.20 and p_in >= p_out * 0.95):
                        accent_click = _finalize_click_waveform(np.median(aligned[in_phase], axis=0), sr)
                        normal_click = _finalize_click_waveform(np.median(aligned[out_phase], axis=0), sr)
                        is_accent_all = (np.arange(len(beat_times)) % bar_len) == phase
                        return normal_click, accent_click, is_accent_all

    normal_click = _finalize_click_waveform(np.median(aligned, axis=0), sr)
    return normal_click, None, is_accent_all


def _finalize_click_waveform(wav: np.ndarray, sr: int) -> np.ndarray:
    """Remove DC offset and apply short edge fades to an extracted click snippet."""
    out = wav.astype(np.float32, copy=True)
    out -= float(np.mean(out))
    fade_in = min(len(out) // 8, max(2, int(round(0.0005 * sr))))
    fade_out = min(len(out) // 3, max(4, int(round(0.005 * sr))))
    if fade_in > 0:
        out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 0:
        out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return out


def synthesize_click(sr: int, freq: float = 1000.0, duration_ms: float = 25.0, amp: float = 0.8) -> np.ndarray:
    """Synthesize a crisp, percussive damped-sine click sound."""
    n = max(16, int(round(duration_ms * 0.001 * sr)))
    t = np.arange(n, dtype=np.float32) / sr
    # Fast attack + exponential decay with a tiny 2nd harmonic for woodblock clarity
    env = np.exp(-t * 160.0)
    fade_in = min(n // 8, max(2, int(round(0.0005 * sr))))
    env[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    tone = np.sin(2.0 * np.pi * freq * t) + 0.25 * np.sin(2.0 * np.pi * (freq * 2.1) * t)
    wav = (tone * env).astype(np.float32)
    peak = float(np.max(np.abs(wav))) + 1e-9
    return (wav / peak) * amp


def make_accented_variant(normal_click: np.ndarray, sr: int) -> np.ndarray:
    """Create a brighter, slightly louder accented variant of a click sample."""
    # Boost amplitude by +3.5 dB and add a subtle high-frequency emphasis
    cutoff = min(1800.0, 0.4 * sr)
    sos = signal.butter(2, cutoff, btype="highpass", fs=sr, output="sos")
    bright = signal.sosfilt(sos, normal_click).astype(np.float32)
    accent = normal_click * 1.35 + bright * 0.55
    return accent.astype(np.float32)


def track_music_beats(
    sig: np.ndarray,
    sr: int,
    bpm_override: Optional[float] = None,
) -> tuple[float, np.ndarray]:
    """Detect tempo and dynamic beat timestamps from musical audio using librosa."""
    if len(sig) < max(1, int(0.5 * sr)):
        raise ValueError("Audio is too short to perform beat tracking.")
    rms = float(np.sqrt(np.mean(sig.astype(np.float32) ** 2)))
    if rms < 1e-6:
        raise ValueError("Audio is silent; cannot perform beat tracking.")

    # Resample to 22050 Hz for fast, accurate librosa beat tracking
    target_sr = 22050
    if sr != target_sr:
        sig_22k = librosa.resample(sig, orig_sr=sr, target_sr=target_sr)
    else:
        sig_22k = sig

    onset_env = librosa.onset.onset_strength(y=sig_22k, sr=target_sr)
    if bpm_override is not None:
        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=target_sr,
            bpm=float(bpm_override),
            trim=False,
        )
        detected_bpm = float(bpm_override)
    else:
        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=target_sr,
            trim=False,
        )
        detected_bpm = float(np.atleast_1d(tempo)[0])

    beat_times = librosa.frames_to_time(beat_frames, sr=target_sr).astype(np.float64)
    return detected_bpm, beat_times


def analyze_track(
    audio: np.ndarray,
    sr: int,
    channel_mode: str = "auto",
    bpm_override: Optional[float] = None,
    fixed_tempo: bool = False,
    force_accent: bool = False,
    beats_per_bar: int = 4,
) -> ClickAnalysis:
    """Analyze a backing track, detecting source clicks or falling back to beat tracking."""
    n_samples = audio.shape[0] if audio.ndim > 1 else len(audio)
    if n_samples == 0 or sr <= 0:
        raise ValueError("Input audio is empty.")
    duration_sec = n_samples / sr
    candidates = get_channel_candidates(audio, channel_mode)

    best_click_candidate = None
    best_snr = -1.0

    for ch_name, sig in candidates:
        env, env_sr = compute_transient_envelope(sig, sr)
        bpm, t0, snr = _estimate_bpm_from_envelope(env, env_sr, bpm_override=bpm_override)
        beat_times, hit_fraction = _track_dynamic_clicks(
            env, env_sr, bpm, t0, duration_sec, fixed_tempo=fixed_tempo
        )
        if _is_true_source_click(sig, sr, beat_times, snr, hit_fraction):
            if snr > best_snr:
                best_snr = snr
                best_click_candidate = (ch_name, sig, bpm, beat_times)

    if best_click_candidate is not None:
        ch_name, sig, bpm, beat_times = best_click_candidate
        refined_times = _refine_sample_onsets(sig, sr, beat_times)
        normal_click, accent_click, is_accent = extract_click_samples(sig, sr, refined_times)
        has_source_accent = accent_click is not None

        if force_accent and accent_click is None:
            accent_click = make_accented_variant(normal_click, sr)
            is_accent = (np.arange(len(refined_times)) % beats_per_bar) == 0

        return ClickAnalysis(
            mode="source_click",
            channel_used=ch_name,
            bpm=bpm,
            beat_times=refined_times,
            is_accent=is_accent,
            normal_click=normal_click,
            accent_click=accent_click,
            has_source_accent=has_source_accent,
        )

    # No source click detected -> fall back to musical beat tracking
    mono_sig = np.mean(audio, axis=1).astype(np.float32) if audio.ndim > 1 else audio.astype(np.float32)
    bpm, beat_times = track_music_beats(mono_sig, sr, bpm_override=bpm_override)
    normal_click = synthesize_click(sr, freq=1000.0, amp=0.75)

    if force_accent:
        accent_click = synthesize_click(sr, freq=1500.0, amp=0.95)
        is_accent = (np.arange(len(beat_times)) % beats_per_bar) == 0
    else:
        accent_click = None
        is_accent = np.zeros(len(beat_times), dtype=bool)

    return ClickAnalysis(
        mode="beat_track",
        channel_used="mono" if audio.ndim == 1 else "mix",
        bpm=bpm,
        beat_times=beat_times,
        is_accent=is_accent,
        normal_click=normal_click,
        accent_click=accent_click,
        has_source_accent=False,
    )


def render_click_track(
    n_samples: int,
    sr: int,
    analysis: ClickAnalysis,
    peak_db: float = -1.0,
) -> np.ndarray:
    """Render a click-only audio array of exact length n_samples aligned to beat_times."""
    out = np.zeros(n_samples, dtype=np.float32)
    normal = analysis.normal_click
    accent = analysis.accent_click if analysis.accent_click is not None else normal

    # Align placement to the click's main peak if extracted, or index 0
    normal_offset = int(round(0.002 * sr)) if analysis.mode == "source_click" else 0
    accent_offset = int(round(0.002 * sr)) if analysis.mode == "source_click" else 0

    for i, bt in enumerate(analysis.beat_times):
        sample_wav = accent if analysis.is_accent[i] else normal
        offset = accent_offset if analysis.is_accent[i] else normal_offset
        start = int(round(bt * sr)) - offset
        end = start + len(sample_wav)

        src_start = 0
        if start < 0:
            src_start = -start
            start = 0
        if end > n_samples:
            end = n_samples
        if start >= n_samples or end <= start:
            continue

        seg_len = end - start
        out[start:end] += sample_wav[src_start : src_start + seg_len]

    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        target_amp = 10.0 ** (peak_db / 20.0)
        out = out * (target_amp / peak)
    return out


def default_output_path(input_path: Path) -> Path:
    """Return default output path `<stem>_click.wav` in the same directory."""
    return input_path.with_name(f"{input_path.stem}_click.wav")


def save_audio(output_path: Path, audio: np.ndarray, sr: int) -> None:
    """Write audio to WAV directly or transcode via ffmpeg for other formats."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".wav":
        sf.write(str(output_path), audio, sr, subtype="PCM_24")
        return

    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to encode non-WAV output formats.")

    with tempfile.TemporaryDirectory(prefix="save_click_") as tmp:
        tmp_wav = Path(tmp) / "click.wav"
        sf.write(str(tmp_wav), audio, sr, subtype="PCM_24")
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_wav),
            str(output_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed to encode {output_path}: {proc.stderr.strip()}")


def parse_bpm(value: str) -> float:
    """Parse and validate a positive BPM value within a reasonable musical range."""
    try:
        bpm = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid BPM '{value}'.") from exc
    if not np.isfinite(bpm) or bpm < 20.0 or bpm > 400.0:
        raise argparse.ArgumentTypeError(f"BPM must be between 20 and 400, got {value}.")
    return bpm


def parse_time_sig_beats(time_sig: str) -> int:
    """Parse numerator from time signature string like '4/4' or '3/4'."""
    parts = time_sig.strip().split("/")
    try:
        beats = int(parts[0])
    except (ValueError, IndexError) as exc:
        raise argparse.ArgumentTypeError(f"Invalid time signature '{time_sig}' (expected e.g. 4/4, 3/4).") from exc
    if beats < 1 or beats > 16:
        raise argparse.ArgumentTypeError(f"Time signature beats must be between 1 and 16, got {beats}.")
    return beats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a time-aligned click-only track from a backing track."
    )
    parser.add_argument("input", type=Path, help="Path to the input backing track audio file.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output file path (default: <song_name>_click.wav in the same directory).",
    )
    parser.add_argument(
        "--bpm",
        type=parse_bpm,
        default=None,
        help="Optional BPM override (default: auto-detected from input track).",
    )
    parser.add_argument(
        "--fixed-tempo",
        action="store_true",
        help="Use a constant BPM grid instead of dynamic beat tracking (when source click is present).",
    )
    parser.add_argument(
        "--channel",
        choices=("auto", "left", "right", "center", "mono"),
        default="auto",
        help="Channel to inspect for a source click (default: auto).",
    )
    parser.add_argument(
        "--accent",
        "--downbeat",
        dest="accent",
        action="store_true",
        help="Add a downbeat accent even if the source track has no accented click.",
    )
    parser.add_argument(
        "--time-sig",
        type=parse_time_sig_beats,
        default=4,
        help="Time signature for optional --accent downbeats (default: 4/4).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path: Path = args.input
    if not input_path.is_file():
        sys.stderr.write(f"Error: Input file not found: {input_path}\n")
        return 1

    output_path: Path = args.output if args.output is not None else default_output_path(input_path)

    audio, sr = load_audio(input_path)
    n_samples = audio.shape[0] if audio.ndim > 1 else len(audio)

    try:
        analysis = analyze_track(
            audio=audio,
            sr=sr,
            channel_mode=args.channel,
            bpm_override=args.bpm,
            fixed_tempo=args.fixed_tempo,
            force_accent=args.accent,
            beats_per_bar=args.time_sig,
        )
    except ValueError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1

    click_audio = render_click_track(n_samples=n_samples, sr=sr, analysis=analysis)
    save_audio(output_path, click_audio, sr)

    mode_desc = (
        f"extracted source click (channel: {analysis.channel_used})"
        if analysis.mode == "source_click"
        else "beat-tracked synthesized click"
    )
    accent_desc = (
        "source accents preserved"
        if analysis.has_source_accent
        else ("downbeat accent added" if args.accent else "unaccented")
    )
    print(
        f"Generated {output_path} | {mode_desc} | {analysis.bpm:.2f} BPM | "
        f"{len(analysis.beat_times)} beats | {accent_desc}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
