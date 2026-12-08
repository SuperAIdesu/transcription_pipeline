from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from tests.helpers import write_tone
from transcription_pipeline.chunking import build_chunks
from transcription_pipeline.models import SpeakerTurn


def _build(
    tmp_path: Path,
    turns: tuple[SpeakerTurn, ...],
    *,
    duration: float,
    max_chunk_s: float = 30.0,
    min_turn_s: float = 0.4,
    min_chunk_s: float = 0.8,
    pad_s: float = 0.0,
    merge_chunk_gap_s: float = 0.8,
):
    source = write_tone(tmp_path / "audio.wav", duration=duration)
    return build_chunks(
        speaker_turns=turns,
        audio_path=source,
        duration=duration,
        chunks_dir=tmp_path / "chunks",
        max_chunk_s=max_chunk_s,
        min_turn_s=min_turn_s,
        min_chunk_s=min_chunk_s,
        pad_s=pad_s,
        merge_chunk_gap_s=merge_chunk_gap_s,
    )


def test_build_chunks_respects_speakers_and_max_duration(tmp_path: Path) -> None:
    chunks = _build(
        tmp_path,
        turns=(
            SpeakerTurn(0.0, 3.0, "SPEAKER_00"),
            SpeakerTurn(3.0, 7.0, "SPEAKER_01"),
            SpeakerTurn(8.0, 14.0, "SPEAKER_00"),
            SpeakerTurn(14.0, 20.0, "SPEAKER_01"),
        ),
        duration=20.0,
        max_chunk_s=4.0,
        min_turn_s=0.4,
        min_chunk_s=0.2,
        pad_s=0.1,
        merge_chunk_gap_s=0.2,
    )

    assert chunks
    assert chunks[0].start == 0.0
    assert chunks[-1].end == 20.0
    assert all(chunk.duration <= 4.01 for chunk in chunks)
    assert all(chunk.duration >= 0.2 for chunk in chunks)
    assert all(chunk.audio_path.exists() for chunk in chunks)
    assert {chunk.speaker for chunk in chunks} <= {"SPEAKER_00", "SPEAKER_01"}

    for previous, current in itertools.pairwise(chunks):
        assert current.start >= previous.end - 1e-6


def test_build_chunks_merges_same_speaker_across_small_gap(tmp_path: Path) -> None:
    chunks = _build(
        tmp_path,
        turns=(SpeakerTurn(0.0, 4.0, "SPEAKER_00"),),
        duration=4.0,
        max_chunk_s=10.0,
        min_chunk_s=0.2,
        pad_s=0.0,
        merge_chunk_gap_s=0.2,
    )

    assert len(chunks) == 1
    assert chunks[0].start == pytest.approx(0.0)
    assert chunks[0].end == pytest.approx(4.0)


def test_build_chunks_does_not_create_unlabeled_gap_chunks(tmp_path: Path) -> None:
    """Padding must never turn inter-turn silence into its own ASR chunk."""
    chunks = _build(
        tmp_path,
        turns=(
            SpeakerTurn(0.0, 2.0, "SPEAKER_00"),
            SpeakerTurn(2.3, 4.0, "SPEAKER_00"),
        ),
        duration=10.0,
        min_turn_s=0.4,
        min_chunk_s=0.3,
        pad_s=0.15,
        merge_chunk_gap_s=0.25,
    )

    assert len(chunks) == 1
    assert chunks[0].speaker == "SPEAKER_00"
    assert all(chunk.duration >= 0.3 for chunk in chunks)


def test_build_chunks_joins_same_speaker_across_sentence_pause(
    tmp_path: Path,
) -> None:
    chunks = _build(
        tmp_path,
        turns=(
            SpeakerTurn(0.0, 2.0, "SPEAKER_00"),
            SpeakerTurn(2.6, 5.0, "SPEAKER_00"),
        ),
        duration=6.0,
    )

    assert len(chunks) == 1
    assert chunks[0].speaker == "SPEAKER_00"
    assert chunks[0].start == 0.0
    assert chunks[0].end == 5.0


def test_build_chunks_absorbs_short_turn_between_same_speaker(
    tmp_path: Path,
) -> None:
    chunks = _build(
        tmp_path,
        turns=(
            SpeakerTurn(0.0, 5.0, "SPEAKER_00"),
            SpeakerTurn(5.1, 5.3, "SPEAKER_01"),
            SpeakerTurn(5.4, 10.0, "SPEAKER_00"),
        ),
        duration=10.0,
    )

    assert len(chunks) == 1
    assert chunks[0].speaker == "SPEAKER_00"
    assert chunks[0].start == 0.0
    assert chunks[0].end == 10.0


def test_build_chunks_absorbs_short_turn_into_nearest_neighbour(
    tmp_path: Path,
) -> None:
    chunks = _build(
        tmp_path,
        turns=(
            SpeakerTurn(0.0, 2.0, "SPEAKER_00"),
            SpeakerTurn(5.0, 5.2, "SPEAKER_01"),
            SpeakerTurn(5.3, 8.0, "SPEAKER_02"),
        ),
        duration=10.0,
        min_turn_s=0.4,
        min_chunk_s=0.8,
    )

    assert [chunk.speaker for chunk in chunks] == ["SPEAKER_00", "SPEAKER_02"]
    assert chunks[0].end == 2.0
    assert chunks[1].start == 5.0


def test_build_chunks_splits_on_speaker_change(tmp_path: Path) -> None:
    chunks = _build(
        tmp_path,
        turns=(
            SpeakerTurn(0.0, 5.0, "SPEAKER_00"),
            SpeakerTurn(5.0, 10.0, "SPEAKER_01"),
        ),
        duration=10.0,
    )

    assert [chunk.speaker for chunk in chunks] == ["SPEAKER_00", "SPEAKER_01"]
    assert chunks[0].start == 0.0
    assert chunks[0].end == 5.0
    assert chunks[1].start == 5.0
    assert chunks[1].end == 10.0


def test_build_chunks_folds_short_run_into_neighbour(tmp_path: Path) -> None:
    chunks = _build(
        tmp_path,
        turns=(
            SpeakerTurn(0.0, 2.0, "SPEAKER_00"),
            SpeakerTurn(2.0, 2.5, "SPEAKER_01"),
            SpeakerTurn(2.5, 6.0, "SPEAKER_02"),
        ),
        duration=6.0,
        min_turn_s=0.0,
        min_chunk_s=0.8,
    )

    assert [chunk.speaker for chunk in chunks] == ["SPEAKER_00", "SPEAKER_02"]
    assert all(chunk.duration >= 0.8 for chunk in chunks)
    assert chunks[0].end == 2.5


def test_build_chunks_pads_only_into_silence(tmp_path: Path) -> None:
    chunks = _build(
        tmp_path,
        turns=(
            SpeakerTurn(2.0, 5.0, "SPEAKER_00"),
            SpeakerTurn(6.0, 8.0, "SPEAKER_01"),
        ),
        duration=10.0,
        pad_s=0.5,
        merge_chunk_gap_s=0.0,
    )

    assert chunks[0].start == 1.5
    assert chunks[0].end == 5.5
    assert chunks[1].start == 5.5
    assert chunks[1].end == 8.5


def test_build_chunks_padding_never_overlaps_chunks(tmp_path: Path) -> None:
    chunks = _build(
        tmp_path,
        turns=(
            SpeakerTurn(0.0, 5.0, "SPEAKER_00"),
            SpeakerTurn(5.3, 8.0, "SPEAKER_01"),
        ),
        duration=10.0,
        pad_s=0.5,
        merge_chunk_gap_s=0.0,
    )

    assert chunks[0].end == 5.3
    assert chunks[1].start == 5.3
    for previous, current in itertools.pairwise(chunks):
        assert current.start >= previous.end - 1e-6


def test_build_chunks_does_not_bridge_long_silence_for_short_speech(
    tmp_path: Path,
) -> None:
    chunks = _build(
        tmp_path,
        turns=(
            SpeakerTurn(0.0, 2.0, "SPEAKER_00"),
            SpeakerTurn(5.0, 5.5, "SPEAKER_01"),
            SpeakerTurn(8.0, 10.0, "SPEAKER_02"),
        ),
        duration=10.0,
        min_turn_s=0.0,
        min_chunk_s=0.8,
    )

    assert len(chunks) == 3
    assert chunks[1].speaker == "SPEAKER_01"
    assert chunks[1].duration == pytest.approx(0.5)


def test_build_chunks_keeps_isolated_short_speech(tmp_path: Path) -> None:
    chunks = _build(
        tmp_path,
        turns=(SpeakerTurn(0.0, 0.3, "SPEAKER_00"),),
        duration=1.0,
        min_turn_s=0.4,
        min_chunk_s=0.8,
    )

    assert len(chunks) == 1
    assert chunks[0].duration == pytest.approx(0.3)
