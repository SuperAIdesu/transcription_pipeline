from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.helpers import write_tone
from transcription_pipeline.audio import (
    canonicalize,
    find_low_energy_split,
    probe_duration,
    read_span,
    source_sha256,
    write_span,
)


def test_canonicalize_and_read_span(tmp_path: Path) -> None:
    source = write_tone(
        tmp_path / "source.wav",
        duration=2.0,
        sample_rate=44100,
        channels=2,
    )
    target = canonicalize(source, tmp_path / "canonical.wav")
    assert target.exists()
    assert abs(probe_duration(target) - 2.0) < 0.01
    data = read_span(target, 0.5, 1.5)
    assert data.dtype == np.float32
    assert abs(len(data) - 16000) <= 1


def test_write_span(tmp_path: Path) -> None:
    source = write_tone(tmp_path / "source.wav", duration=2.0)
    target = tmp_path / "chunk.wav"
    write_span(source, target, 0.25, 0.75)
    assert target.exists()
    assert abs(probe_duration(target) - 0.5) < 0.01


def test_source_sha256_is_stable(tmp_path: Path) -> None:
    source = write_tone(tmp_path / "source.wav", duration=1.0)
    assert source_sha256(source) == source_sha256(source)


def test_find_low_energy_split_prefers_silence(tmp_path: Path) -> None:
    sample_rate = 16000
    time = np.arange(sample_rate * 10, dtype=np.float32) / sample_rate
    audio = (0.2 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    audio[int(4.9 * sample_rate) : int(5.1 * sample_rate)] = 0.0
    source = tmp_path / "silence.wav"
    import soundfile as sf

    sf.write(str(source), audio, sample_rate, subtype="PCM_16")
    split = find_low_energy_split(
        source,
        start=0.0,
        end=10.0,
        target=5.0,
        min_chunk_s=0.5,
        search_s=1.0,
    )
    assert 4.5 <= split <= 5.5
