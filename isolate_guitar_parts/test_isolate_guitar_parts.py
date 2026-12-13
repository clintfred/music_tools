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
"""End-to-end and unit tests for isolate_guitar_parts.py."""

import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import soundfile as sf

import isolate_guitar_parts as igp

SCRIPT = Path(__file__).resolve().parent / "isolate_guitar_parts.py"
SR = 44100


def make_click_track(duration_sec: float, click_times: list[float]) -> np.ndarray:
    """Create sharp high-frequency click transients."""
    n = int(duration_sec * SR)
    out = np.zeros(n, dtype=np.float32)
    t_burst = np.arange(int(0.01 * SR)) / SR
    burst = np.sin(2 * np.pi * 2500.0 * t_burst) * np.exp(-t_burst * 400.0) * 0.8
    for ct in click_times:
        idx = int(ct * SR)
        if idx + len(burst) < n:
            out[idx : idx + len(burst)] += burst.astype(np.float32)
    return out


def make_tone(duration_sec: float, freq: float, start_sec: float, end_sec: float, amp: float = 0.25) -> np.ndarray:
    """Create a smooth tone burst in a time range."""
    n = int(duration_sec * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n, dtype=np.float32)
    s = int(start_sec * SR)
    e = int(end_sec * SR)
    seg = np.sin(2 * np.pi * freq * t[s:e]) * amp
    fade = min(400, len(seg) // 4)
    if fade > 0:
        seg[:fade] *= np.linspace(0, 1, fade)
        seg[-fade:] *= np.linspace(1, 0, fade)
    sig[s:e] = seg.astype(np.float32)
    return sig


def test_leave_one_out_medians() -> None:
    """Verify single-pass rank median matches explicit per-slice np.median for n=2..7."""
    rng = np.random.default_rng(42)
    for n in (2, 3, 4, 5, 6, 7):
        arr = rng.normal(size=(n, 32, 40)).astype(np.float32)
        arr[:, 0, 0] = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0][:n], dtype=np.float32)
        got = igp.leave_one_out_medians(arr)
        for i in range(n):
            expected = np.median(np.delete(arr, i, axis=0), axis=0)
            assert np.allclose(got[i], expected, atol=1e-6), f"Median mismatch for n={n}, i={i}"


def test_end_to_end_cli() -> None:
    """Verify alignment, masking, gating, labels, compressed exports, and .aup/.lof output."""
    with tempfile.TemporaryDirectory() as tmp:
        in_dir = Path(tmp) / "raw"
        in_dir.mkdir()

        duration = 10.0
        clicks = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        click_sig = make_click_track(duration, clicks)
        shared_chord = make_tone(duration, 220.0, 2.0, 9.5, amp=0.015) + make_tone(duration, 330.0, 2.0, 9.5, amp=0.01)

        eg1_r = (
            shared_chord
            + make_tone(duration, 880.0, 2.5, 3.5, amp=0.45)
            + make_tone(duration, 880.0, 4.2, 4.5, amp=0.35)
            + make_tone(duration, 880.0, 4.7, 5.0, amp=0.35)
            + make_tone(duration, 880.0, 6.0, 7.2, amp=0.50)
            + make_tone(duration, 880.0, 8.2, 8.28, amp=0.30)  # 80 ms < 0.25s -> discarded
        )
        eg1 = np.stack([click_sig + 0.3 * eg1_r, eg1_r], axis=0)
        sf.write(in_dir / "EG1.wav", eg1.T, SR, subtype="PCM_24")

        shift2 = 500
        eg2_r = shared_chord + make_tone(duration, 1175.0, 5.0, 6.5, amp=0.45)
        eg2_full = np.stack([click_sig + 0.3 * eg2_r, eg2_r], axis=0)
        sf.write(in_dir / "EG2.wav", eg2_full[:, shift2:].T, SR, subtype="PCM_24")

        shift10 = 350
        eg10_r = shared_chord + make_tone(duration, 1480.0, 7.5, 9.0, amp=0.45)
        eg10_full = np.stack([click_sig + 0.3 * eg10_r, eg10_r], axis=0)
        sf.write(in_dir / "EG10.wav", np.pad(eg10_full, ((0, 0), (shift10, 0))).T, SR, subtype="PCM_24")

        # Files that must be skipped by discovery
        sf.write(in_dir / "EG1_unique.wav", eg1.T, SR, subtype="PCM_24")
        sf.write(in_dir / "EG1_aligned.wav", eg1.T, SR, subtype="PCM_24")
        sf.write(in_dir / "shared_backing.wav", eg1.T, SR, subtype="PCM_24")
        (in_dir / "EG1_labels.txt").write_text("0.0\t1.0\tignore\n", encoding="utf-8")

        song_labels_path = Path(tmp) / "song-labels.txt"
        song_labels_path.write_text(
            "1.000000\t1.000000\tCountIn\n"
            "2.500000\t2.500000\tIntro\n"
            "5.000000\t5.000000\tChorus\n",
            encoding="utf-8",
        )

        out_dir = Path(tmp) / "out"
        cmd = [
            "uv",
            "run",
            str(SCRIPT),
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--align-window-sec",
            "4.0",
            "--click-channel",
            "left",
            "--trim-click-sec",
            "2.0",
            "--mute-click-channel",
            "--merge-gap-sec",
            "0.50",
            "--song-labels",
            str(song_labels_path),
            "--export-compressed",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(res.stdout)
        if res.stderr:
            print("STDERR:", res.stderr)

        assert "EG2.wav: shifted +500 samples" in res.stdout
        assert "EG10.wav: shifted -350 samples" in res.stdout

        eg1_labels = (out_dir / "EG1_unique_labels.txt").read_text(encoding="utf-8").strip().splitlines()
        assert len(eg1_labels) == 3, f"Expected 3 merged/filtered regions for EG1, got {len(eg1_labels)}: {eg1_labels}"

        backing_wav = out_dir / "shared_backing.wav"
        assert backing_wav.exists()

        for stem in ("EG1", "EG2", "EG10"):
            aligned_wav = out_dir / f"{stem}_aligned.wav"
            unique_wav = out_dir / f"{stem}_unique.wav"
            mp3_file = out_dir / f"{stem}_unique.mp3"
            m4a_file = out_dir / f"{stem}_unique.m4a"
            assert aligned_wav.exists()
            assert unique_wav.exists()
            assert mp3_file.exists() and mp3_file.stat().st_size > 1000
            assert m4a_file.exists() and m4a_file.stat().st_size > 1000

            data_al, sr_al = sf.read(aligned_wav, always_2d=True)
            assert sr_al == SR
            assert np.max(np.abs(data_al[:, 0])) == 0.0

            data_un, sr_un = sf.read(unique_wav, always_2d=True)
            assert sr_un == SR
            assert data_un.shape == data_al.shape
            peak_db = 20 * np.log10(np.max(np.abs(data_un)) + 1e-12)
            assert abs(peak_db - (-1.0)) < 0.05

        aup_path = out_dir / "raw.aup"
        data_dir = out_dir / "raw_data"
        lof_path = out_dir / "raw.lof"
        assert aup_path.exists()
        assert data_dir.is_dir()
        assert lof_path.exists()

        tree = ET.parse(aup_path)
        root = tree.getroot()
        ns = {"a": "http://audacity.sourceforge.net/xml/"}
        assert root.attrib["projname"] == "raw_data"
        assert root.attrib["audacityversion"] == "2.4.2"
        assert root.attrib["rate"] == "44100.0"
        assert float(root.attrib["zoom"]) == 86.1328125  # 10 s song: capped at old default

        child_summary = []
        for elem in root:
            tag = elem.tag.split("}")[-1]
            if tag in ("wavetrack", "labeltrack"):
                child_summary.append((tag, elem.attrib["name"], elem.attrib.get("channel"), elem.attrib.get("mute")))

        expected_summary = [
            ("labeltrack", "Song Sections", None, None),
            ("wavetrack", "EG1 Unique", "0", "0"),
            ("wavetrack", "EG1 Unique", "1", "0"),
            ("labeltrack", "EG1 Labels", None, None),
            ("wavetrack", "EG2 Unique", "0", "0"),
            ("wavetrack", "EG2 Unique", "1", "0"),
            ("labeltrack", "EG2 Labels", None, None),
            ("wavetrack", "EG10 Unique", "0", "0"),
            ("wavetrack", "EG10 Unique", "1", "0"),
            ("labeltrack", "EG10 Labels", None, None),
            ("wavetrack", "Shared Backing", "0", "1"),
            ("wavetrack", "Shared Backing", "1", "1"),
            ("wavetrack", "EG1 Aligned", "0", "1"),
            ("wavetrack", "EG1 Aligned", "1", "1"),
            ("wavetrack", "EG2 Aligned", "0", "1"),
            ("wavetrack", "EG2 Aligned", "1", "1"),
            ("wavetrack", "EG10 Aligned", "0", "1"),
            ("wavetrack", "EG10 Aligned", "1", "1"),
        ]
        assert child_summary == expected_summary, f"Mismatch:\n{child_summary}\nvs\n{expected_summary}"

        song_lt = root.find("./a:labeltrack[@name='Song Sections']", ns)
        assert song_lt is not None
        song_labels = song_lt.findall("a:label", ns)
        assert len(song_labels) == 2
        assert abs(float(song_labels[0].attrib["t"]) - 0.5) < 1e-6 and song_labels[0].attrib["title"] == "Intro"
        assert abs(float(song_labels[1].attrib["t"]) - 3.0) < 1e-6 and song_labels[1].attrib["title"] == "Chorus"

        # Default --merge-gap-sec (5.0) collapses all 3 EG1 parts into 1 region + --no-coherent-cancel works
        out_default = Path(tmp) / "out_default"
        subprocess.run(
            [
                "uv",
                "run",
                str(SCRIPT),
                "--input",
                str(in_dir),
                "--output",
                str(out_default),
                "--align-window-sec",
                "4.0",
                "--click-channel",
                "left",
                "--trim-click-sec",
                "2.0",
                "--no-coherent-cancel",
                "--project-name",
                "custom_song",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert (out_default / "custom_song.aup").exists()
        assert (out_default / "custom_song_data").is_dir()
        assert (out_default / "custom_song.lof").exists()
        eg1_default_labels = (out_default / "EG1_unique_labels.txt").read_text(encoding="utf-8").strip().splitlines()
        assert len(eg1_default_labels) == 1, f"Expected 5.0s merge gap to collapse EG1 into 1 region, got {eg1_default_labels}"

        lof_lines = lof_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lof_lines) == 7
        assert "EG1_unique.wav" in lof_lines[0]
        assert "EG2_unique.wav" in lof_lines[1]
        assert "EG10_unique.wav" in lof_lines[2]
        assert "shared_backing.wav" in lof_lines[3]
        assert "EG1_aligned.wav" in lof_lines[4]
        assert "EG2_aligned.wav" in lof_lines[5]
        assert "EG10_aligned.wav" in lof_lines[6]

        # Mono input + align-window-sec 0 + mix warning + graceful missing ffmpeg warning
        mono_dir = Path(tmp) / "mono"
        mono_dir.mkdir()
        sf.write(mono_dir / "take1.wav", (click_sig + shared_chord).astype(np.float32), SR)
        sf.write(mono_dir / "take2.wav", (click_sig + make_tone(duration, 660.0, 2.0, 5.0)).astype(np.float32), SR)

        env_no_ffmpeg = os.environ.copy()
        env_no_ffmpeg["PATH"] = str(Path(subprocess.check_output(["which", "uv"], text=True).strip()).parent)
        mix_res = subprocess.run(
            [
                "uv",
                "run",
                str(SCRIPT),
                "--input",
                str(mono_dir),
                "--align-window-sec",
                "0",
                "--mute-click-channel",
                "--export-compressed",
            ],
            capture_output=True,
            text=True,
            env=env_no_ffmpeg,
            check=True,
        )
        assert "Warning: --mute-click-channel was set, but --click-channel is 'mix'" in mix_res.stderr
        assert "Warning: --export-compressed requested, but 'ffmpeg' was not found" in mix_res.stderr
        assert (mono_dir / "output_unique" / "mono.aup").exists()


def test_zoom_fits_song_length() -> None:
    """Default .aup zoom should fit the whole song (~1000 px), never exceeding the old default."""
    with tempfile.TemporaryDirectory() as tmp:
        in_dir = Path(tmp) / "long"
        in_dir.mkdir()
        duration = 40.0
        chord = make_tone(duration, 220.0, 1.0, 39.0, amp=0.02)
        a = chord + make_tone(duration, 880.0, 5.0, 12.0, amp=0.4)
        b = chord + make_tone(duration, 1175.0, 20.0, 30.0, amp=0.4)
        sf.write(in_dir / "A.wav", np.stack([a, a]).T, SR, subtype="PCM_24")
        sf.write(in_dir / "B.wav", np.stack([b, b]).T, SR, subtype="PCM_24")
        out_dir = Path(tmp) / "out"
        subprocess.run(
            ["uv", "run", str(SCRIPT), "--input", str(in_dir), "--output", str(out_dir),
             "--click-channel", "mix"],
            capture_output=True, text=True, check=True,
        )
        zoom = float(ET.parse(out_dir / "long.aup").getroot().attrib["zoom"])
        assert abs(zoom - 1000.0 / duration) < 0.01, zoom  # 25 px/s -> 40 s fits in 1000 px


if __name__ == "__main__":
    test_leave_one_out_medians()
    test_end_to_end_cli()
    test_zoom_fits_song_length()
    print("ALL TESTS PASSED!")
