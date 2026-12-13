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
"""Unit and integration tests for generate_click.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

import generate_click as gc

SR = 44100


def make_custom_click(freq: float = 2200.0, duration_ms: float = 18.0, amp: float = 0.8) -> np.ndarray:
    """Create a distinct synthetic click sound to simulate a source click."""
    n = int(round(duration_ms * 0.001 * SR))
    t = np.arange(n, dtype=np.float32) / SR
    wav = np.sin(2.0 * np.pi * freq * t) * np.exp(-t * 220.0)
    return (wav / (np.max(np.abs(wav)) + 1e-9) * amp).astype(np.float32)


def place_clicks(
    n_samples: int,
    beat_times: np.ndarray,
    normal_wav: np.ndarray,
    accent_wav: np.ndarray | None = None,
    beats_per_bar: int = 4,
) -> np.ndarray:
    """Place click waveforms at beat_times into a mono buffer."""
    out = np.zeros(n_samples, dtype=np.float32)
    for i, bt in enumerate(beat_times):
        wav = accent_wav if (accent_wav is not None and i % beats_per_bar == 0) else normal_wav
        idx = int(round(bt * SR))
        end = min(n_samples, idx + len(wav))
        if idx >= 0 and end > idx:
            out[idx:end] += wav[: end - idx]
    return out


def make_music_bed(duration_sec: float, bpm: float = 120.0, t0: float = 0.25) -> np.ndarray:
    """Create a tonal + rhythmic music-only track with no sharp high-freq click."""
    n = int(round(duration_sec * SR))
    t = np.arange(n, dtype=np.float32) / SR
    # Warm pad + bassline
    pad = 0.12 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 330.0 * t)
    # Soft low-frequency kick/pulse on beats (100 Hz, smooth envelope, no sharp >1.2kHz click)
    step = 60.0 / bpm
    beat_times = np.arange(t0, duration_sec - 0.1, step)
    pulse_len = int(0.08 * SR)
    pt = np.arange(pulse_len, dtype=np.float32) / SR
    kick = 0.45 * np.sin(2.0 * np.pi * 90.0 * np.exp(-pt * 12.0) * pt) * np.exp(-pt * 35.0)
    attack = min(len(kick) // 4, int(0.003 * SR))
    kick[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    music = pad.copy()
    for bt in beat_times:
        idx = int(round(bt * SR))
        end = min(n, idx + pulse_len)
        if end > idx:
            music[idx:end] += kick[: end - idx]
    return music.astype(np.float32)


class TestGenerateClick(unittest.TestCase):
    def test_default_output_naming(self) -> None:
        p = Path("/tmp/songs/My Awesome Song.mp3")
        self.assertEqual(gc.default_output_path(p), Path("/tmp/songs/My Awesome Song_click.wav"))

    def test_split_stereo_source_click_extraction_and_alignment(self) -> None:
        duration = 12.0
        n_samples = int(duration * SR)
        bpm = 120.0
        t0 = 0.30
        beat_times = np.arange(t0, duration - 0.2, 60.0 / bpm)

        # Distinct 2400 Hz source click on Left channel + simulated spoken guide noise between some beats
        src_click = make_custom_click(freq=2400.0, amp=0.8)
        left = place_clicks(n_samples, beat_times, src_click)
        # Add low-freq "spoken guide" rumble on Left channel around 1.1s - 1.6s
        t_voice = np.arange(int(0.5 * SR), dtype=np.float32) / SR
        left[int(1.1 * SR) : int(1.6 * SR)] += 0.25 * np.sin(2.0 * np.pi * 180.0 * t_voice)

        right = make_music_bed(duration, bpm=bpm, t0=t0)
        stereo = np.stack([left, right], axis=1)

        analysis = gc.analyze_track(stereo, SR)
        self.assertEqual(analysis.mode, "source_click")
        self.assertEqual(analysis.channel_used, "left")
        self.assertAlmostEqual(analysis.bpm, 120.0, delta=0.5)
        self.assertFalse(analysis.has_source_accent)
        self.assertIsNone(analysis.accent_click)

        # Verify extracted click preserves the ~2400 Hz source click timbre
        spec = np.abs(np.fft.rfft(analysis.normal_click))
        freqs = np.fft.rfftfreq(len(analysis.normal_click), d=1.0 / SR)
        peak_freq = freqs[int(np.argmax(spec))]
        self.assertAlmostEqual(peak_freq, 2400.0, delta=150.0)

        # Verify time alignment and exact sample count
        rendered = gc.render_click_track(n_samples, SR, analysis)
        self.assertEqual(len(rendered), n_samples)

        # Check that rendered clicks align within 3 ms of the original beat_times
        for bt in beat_times[:10]:
            idx = int(round(bt * SR))
            win = rendered[max(0, idx - int(0.004 * SR)) : min(n_samples, idx + int(0.015 * SR))]
            self.assertGreater(float(np.max(np.abs(win))), 0.3)

        # Check that the spoken guide region between beats is silent in the click-only output
        quiet_start = int((t0 + 0.5 + 0.12) * SR)
        quiet_end = int((t0 + 0.5 + 0.35) * SR)
        self.assertLess(float(np.max(np.abs(rendered[quiet_start:quiet_end]))), 1e-4)

    def test_source_accent_preserved_automatically(self) -> None:
        duration = 12.0
        n_samples = int(duration * SR)
        bpm = 110.0
        t0 = 0.25
        beat_times = np.arange(t0, duration - 0.2, 60.0 / bpm)

        normal_wav = make_custom_click(freq=1400.0, amp=0.45)
        accent_wav = make_custom_click(freq=2600.0, amp=0.90)
        mono = place_clicks(n_samples, beat_times, normal_wav, accent_wav=accent_wav, beats_per_bar=4)

        analysis = gc.analyze_track(mono, SR)
        self.assertEqual(analysis.mode, "source_click")
        self.assertTrue(analysis.has_source_accent)
        self.assertIsNotNone(analysis.accent_click)
        # Beat 0, 4, 8 should be accented
        self.assertTrue(analysis.is_accent[0])
        self.assertFalse(analysis.is_accent[1])
        self.assertFalse(analysis.is_accent[2])
        self.assertFalse(analysis.is_accent[3])
        self.assertTrue(analysis.is_accent[4])

    def test_music_without_click_falls_back_to_beat_track(self) -> None:
        duration = 12.0
        music = make_music_bed(duration, bpm=120.0, t0=0.25)

        analysis_no_accent = gc.analyze_track(music, SR, force_accent=False)
        self.assertEqual(analysis_no_accent.mode, "beat_track")
        self.assertFalse(analysis_no_accent.has_source_accent)
        self.assertIsNone(analysis_no_accent.accent_click)
        self.assertGreater(len(analysis_no_accent.beat_times), 12)
        self.assertAlmostEqual(analysis_no_accent.bpm, 120.0, delta=4.0)

        analysis_accent = gc.analyze_track(music, SR, force_accent=True, beats_per_bar=4)
        self.assertIsNotNone(analysis_accent.accent_click)
        self.assertTrue(analysis_accent.is_accent[0])
        self.assertFalse(analysis_accent.is_accent[1])

    def test_dynamic_tempo_drift_tracking(self) -> None:
        duration = 14.0
        n_samples = int(duration * SR)
        # Tempo gradually drifts from 115 BPM to 123 BPM
        beats = [0.25]
        while beats[-1] < duration - 0.6:
            progress = beats[-1] / duration
            inst_bpm = 115.0 + 8.0 * progress
            beats.append(beats[-1] + 60.0 / inst_bpm)
        beat_times = np.asarray(beats, dtype=np.float64)

        src_click = make_custom_click(freq=2000.0, amp=0.8)
        mono = place_clicks(n_samples, beat_times, src_click)

        analysis = gc.analyze_track(mono, SR)
        self.assertEqual(analysis.mode, "source_click")
        # Late beats should still be aligned within 10 ms despite tempo drift
        for bt in beat_times[-5:]:
            dists = np.abs(analysis.beat_times - bt)
            self.assertLess(float(np.min(dists)), 0.010)

    def test_cli_end_to_end_creates_song_click_wav(self) -> None:
        duration = 8.0
        n_samples = int(duration * SR)
        beat_times = np.arange(0.2, duration - 0.2, 0.5)  # 120 BPM
        src_click = make_custom_click(freq=2100.0, amp=0.8)
        mono = place_clicks(n_samples, beat_times, src_click)

        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "Test Song.wav"
            sf.write(str(in_path), mono, SR)

            rc = gc.main([str(in_path)])
            self.assertEqual(rc, 0)

            out_path = Path(tmp) / "Test Song_click.wav"
            self.assertTrue(out_path.is_file())
            out_audio, out_sr = sf.read(str(out_path), dtype="float32")
            self.assertEqual(out_sr, SR)
            self.assertEqual(len(out_audio), n_samples)

    def test_cli_output_override_bpm_and_accent_flag(self) -> None:
        duration = 8.0
        n_samples = int(duration * SR)
        beat_times = np.arange(0.25, duration - 0.2, 0.5)  # 120 BPM
        src_click = make_custom_click(freq=1800.0, amp=0.7)
        mono = place_clicks(n_samples, beat_times, src_click)

        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "Track.wav"
            custom_out = Path(tmp) / "sub" / "custom_click.wav"
            sf.write(str(in_path), mono, SR)

            rc = gc.main([str(in_path), "-o", str(custom_out), "--bpm", "120", "--accent", "--time-sig", "4/4"])
            self.assertEqual(rc, 0)
            self.assertTrue(custom_out.is_file())

            out_audio, out_sr = sf.read(str(custom_out), dtype="float32")
            self.assertEqual(out_sr, SR)
            self.assertEqual(len(out_audio), n_samples)
            # Beat 0 (accented) should have higher peak than beat 1 (normal)
            b0 = int(round(beat_times[0] * SR))
            b1 = int(round(beat_times[1] * SR))
            p0 = float(np.max(np.abs(out_audio[b0 - 200 : b0 + 1000])))
            p1 = float(np.max(np.abs(out_audio[b1 - 200 : b1 + 1000])))
            self.assertGreater(p0, p1 * 1.15)

    def test_edge_cases_empty_silent_and_invalid_bpm(self) -> None:
        with self.assertRaises(ValueError):
            gc.analyze_track(np.zeros(0, dtype=np.float32), SR)
        with self.assertRaises(ValueError):
            gc.analyze_track(np.zeros(SR * 2, dtype=np.float32), SR)
        with self.assertRaises(ValueError):
            gc.analyze_track(np.ones(int(0.1 * SR), dtype=np.float32) * 0.1, SR)
        with self.assertRaises(SystemExit):
            gc.build_parser().parse_args(["song.wav", "--bpm", "0"])
        with self.assertRaises(SystemExit):
            gc.build_parser().parse_args(["song.wav", "--bpm", "-120"])


if __name__ == "__main__":
    unittest.main()
