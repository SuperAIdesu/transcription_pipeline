from __future__ import annotations

from transcription_pipeline.models import SpeakerTurn, SpeechRegion
from transcription_pipeline.regions import (
    derive_speech_regions,
    merge_intervals,
    speech_coverage,
)


def test_merge_intervals_joins_small_gaps() -> None:
    regions = (
        SpeechRegion(0.0, 1.0),
        SpeechRegion(1.1, 2.0),
        SpeechRegion(2.5, 3.0),
    )
    assert merge_intervals(regions, max_gap=0.2) == (
        SpeechRegion(0.0, 2.0),
        SpeechRegion(2.5, 3.0),
    )


def test_merge_intervals_handles_overlap() -> None:
    regions = (
        SpeechRegion(0.0, 2.0),
        SpeechRegion(1.0, 3.0),
        SpeechRegion(2.5, 4.0),
    )
    assert merge_intervals(regions) == (SpeechRegion(0.0, 4.0),)


def test_derive_speech_regions_merges_close_turns() -> None:
    turns = (
        SpeakerTurn(0.0, 1.0, "SPEAKER_00"),
        SpeakerTurn(1.05, 1.15, "SPEAKER_01"),
        SpeakerTurn(2.0, 3.0, "SPEAKER_00"),
    )
    regions = derive_speech_regions(
        turns,
        merge_gap_s=0.1,
        min_speech_s=0.2,
        duration=4.0,
    )
    assert regions == (
        SpeechRegion(0.0, 1.15),
        SpeechRegion(2.0, 3.0),
    )


def test_derive_speech_regions_drops_isolated_short_turns() -> None:
    turns = (
        SpeakerTurn(0.0, 1.0, "SPEAKER_00"),
        SpeakerTurn(1.5, 1.6, "SPEAKER_01"),
        SpeakerTurn(2.0, 3.0, "SPEAKER_00"),
    )
    regions = derive_speech_regions(
        turns,
        merge_gap_s=0.0,
        min_speech_s=0.2,
        duration=4.0,
    )
    assert regions == (
        SpeechRegion(0.0, 1.0),
        SpeechRegion(2.0, 3.0),
    )


def test_speech_coverage() -> None:
    regions = (SpeechRegion(0.0, 2.0), SpeechRegion(3.0, 4.0))
    assert speech_coverage(regions, duration=5.0) == 0.6
