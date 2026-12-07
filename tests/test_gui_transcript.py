from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_pipeline.gui.transcript import (
    TranscriptError,
    artifact_path,
    available_artifacts,
    collect_speakers,
    filter_utterances,
    format_clock,
    format_duration,
    load_run,
    manifest_summary,
    normalize_utterances,
    speaker_badge_class,
)


def _write_run(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    transcript = {
        "schema_version": 1,
        "source": {"path": "/data/inputs/meeting.mp3", "duration": 125.4},
        "speakers": ["SPEAKER_00", "SPEAKER_01"],
        "utterances": [
            {
                "id": "u1",
                "speaker": "SPEAKER_00",
                "start": 0.0,
                "end": 4.5,
                "text": "Hello world",
                "language": "English",
                "words": [
                    {"text": "Hello", "start": 0.1, "end": 0.4},
                    {"text": "world", "start": 0.5, "end": 0.9},
                ],
            },
            {
                "id": "u2",
                "speaker": "SPEAKER_01",
                "start": 5.0,
                "end": 9.0,
                "text": "Goodbye now",
                "language": "English",
                "words": [],
            },
        ],
    }
    manifest = {
        "job_id": "abc",
        "source": {"path": "/data/inputs/meeting.mp3", "duration": 125.4},
        "speakers": ["SPEAKER_00", "SPEAKER_01"],
        "utterance_count": 2,
        "chunk_count": 3,
    }
    (root / "transcript.json").write_text(json.dumps(transcript), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "transcript.txt").write_text("text", encoding="utf-8")
    (root / "diarization.json").write_text("{}", encoding="utf-8")


def test_load_run_and_summary(tmp_path: Path) -> None:
    _write_run(tmp_path)
    loaded = load_run(tmp_path)
    assert loaded.manifest["chunk_count"] == 3
    assert loaded.speakers == ["SPEAKER_00", "SPEAKER_01"]
    assert len(loaded.utterances) == 2
    assert "transcript.json" in loaded.artifacts

    summary = manifest_summary(loaded)
    assert summary["duration"] == 125.4
    assert summary["speakers"] == 2
    assert summary["utterances"] == 2
    assert summary["chunks"] == 3
    assert summary["languages"] == ["English"]
    assert summary["source"] == "/data/inputs/meeting.mp3"


def test_load_run_requires_transcript(tmp_path: Path) -> None:
    with pytest.raises(TranscriptError, match="transcript.json"):
        load_run(tmp_path)


def test_normalize_and_filter_utterances() -> None:
    rows = normalize_utterances(
        {
            "utterances": [
                {
                    "speaker": "A",
                    "start": "1.0",
                    "end": "2.0",
                    "text": "alpha beta",
                    "words": [{"text": "alpha", "start": 1.1, "end": 1.4}],
                },
                {
                    "speaker": "B",
                    "start": 3,
                    "end": 4,
                    "text": "gamma",
                },
            ]
        }
    )
    assert rows[0]["duration"] == 1.0
    assert filter_utterances(rows, query="alpha") == [rows[0]]
    assert filter_utterances(rows, query="GAMMA") == [rows[1]]
    assert filter_utterances(rows, speaker="B") == [rows[1]]
    assert filter_utterances(rows, speaker="All speakers") == rows


def test_collect_speakers_falls_back_to_utterances() -> None:
    transcript = {
        "utterances": [
            {"speaker": "X", "start": 0, "end": 1},
            {"speaker": "Y", "start": 1, "end": 2},
        ]
    }
    assert collect_speakers(transcript) == ["X", "Y"]


def test_time_formatting() -> None:
    assert format_clock(0) == "00:00"
    assert format_clock(65) == "01:05"
    assert format_clock(3665) == "01:01:05"
    assert format_duration(0) == "0s"
    assert format_duration(65) == "1m 05s"
    assert format_duration(3665) == "1h 01m"
    assert format_duration(None) == "0s"


def test_speaker_badge_is_stable() -> None:
    speakers = ["B", "A"]
    assert speaker_badge_class("A", speakers) == speaker_badge_class(
        "A", list(reversed(speakers))
    )
    assert speaker_badge_class("A", speakers) != speaker_badge_class("B", speakers)


def test_artifacts_are_safe(tmp_path: Path) -> None:
    _write_run(tmp_path)
    names = [name for name, _, _ in available_artifacts(tmp_path)]
    assert "transcript.json" in names
    assert "transcript.txt" in names
    assert artifact_path(tmp_path, "transcript.json") is not None
    assert artifact_path(tmp_path, "../secret.txt") is None
    assert artifact_path(tmp_path, "missing.txt") is None
