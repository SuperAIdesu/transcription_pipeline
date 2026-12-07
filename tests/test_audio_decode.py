from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from tests.helpers import write_tone
from transcription_pipeline.audio import canonicalize, probe_duration


def test_canonicalize_clips_start_and_duration(tmp_path: Path) -> None:
    source = write_tone(tmp_path / "tone.wav", duration=3.0, sample_rate=44100)
    target = canonicalize(source, tmp_path / "clip.wav", start=0.5, duration=1.25)
    assert abs(probe_duration(target) - 1.25) < 0.02


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
@pytest.mark.parametrize(
    ("suffix", "codec_args"),
    [
        (".mp3", []),
        (".m4a", ["-c:a", "aac"]),
    ],
)
def test_canonicalize_without_ffmpeg_subprocess(
    tmp_path: Path,
    suffix: str,
    codec_args: list[str],
) -> None:
    source = write_tone(tmp_path / "tone.wav", duration=1.0)
    encoded = tmp_path / f"tone{suffix}"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
            *codec_args,
            str(encoded),
        ],
        check=True,
    )

    assert abs(probe_duration(encoded) - 1.0) < 0.05
    target = canonicalize(encoded, tmp_path / f"decoded{suffix}.wav")
    assert target.exists()
    assert abs(probe_duration(target) - 1.0) < 0.05
