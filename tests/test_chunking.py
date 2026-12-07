from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from tests.helpers import write_tone
from transcription_pipeline.chunking import build_chunks
from transcription_pipeline.models import SpeakerTurn, SpeechRegion


def test_build_chunks_respects_speakers_and_max_duration(tmp_path: Path) -> None:
    source = write_tone(tmp_path / "audio.wav", duration=20.0)
    chunks = build_chunks(
        speech_regions=(SpeechRegion(0.0, 7.0), SpeechRegion(8.0, 20.0)),
        speaker_turns=(
            SpeakerTurn(0.0, 3.0, "SPEAKER_00"),
            SpeakerTurn(3.0, 7.0, "SPEAKER_01"),
            SpeakerTurn(8.0, 14.0, "SPEAKER_00"),
            SpeakerTurn(14.0, 20.0, "SPEAKER_01"),
        ),
        audio_path=source,
        duration=20.0,
        chunks_dir=tmp_path / "chunks",
        max_chunk_s=4.0,
        min_chunk_s=0.2,
        pad_s=0.1,
        merge_chunk_gap_s=0.2,
    )

    assert chunks
    assert chunks[0].start == 0.0
    assert chunks[-1].end == 20.0
    assert all(chunk.duration <= 4.01 for chunk in chunks)
    assert all(chunk.audio_path.exists() for chunk in chunks)
    assert {chunk.speaker for chunk in chunks} <= {"SPEAKER_00", "SPEAKER_01"}

    for previous, current in itertools.pairwise(chunks):
        assert current.start >= previous.end - 1e-6


def test_build_chunks_merges_same_speaker_across_small_gap(tmp_path: Path) -> None:
    source = write_tone(tmp_path / "audio.wav", duration=4.0)
    chunks = build_chunks(
        speech_regions=(SpeechRegion(0.0, 2.0), SpeechRegion(2.1, 4.0)),
        speaker_turns=(SpeakerTurn(0.0, 4.0, "SPEAKER_00"),),
        audio_path=source,
        duration=4.0,
        chunks_dir=tmp_path / "chunks",
        max_chunk_s=10.0,
        min_chunk_s=0.2,
        pad_s=0.0,
        merge_chunk_gap_s=0.2,
    )

    assert len(chunks) == 1
    assert chunks[0].start == pytest.approx(0.0)
    assert chunks[0].end == pytest.approx(4.0)
